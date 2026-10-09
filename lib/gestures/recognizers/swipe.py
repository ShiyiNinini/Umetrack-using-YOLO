"""Experimental per-hand swipe FSM. Defaults are hypotheses, not fitted thresholds."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import numpy as np
from ..coordinates import camera_to_user
from ..schema import GestureProposal


@dataclass(frozen=True)
class SwipeConfig:
    motion_mode: str = "median5"
    right_axis_camera: tuple = (1.0, 0.0, 0.0)
    up_axis_camera: tuple = (0.0, -1.0, 0.0)
    smoothing_tau_s: float = 0.05
    velocity_window_s: float = 0.10
    stable_speed_mm_s: float = 100.0
    stable_duration_s: float = 0.15
    start_speed_mm_s: float = 180.0
    start_hold_s: float = 0.04
    min_displacement_mm: float = 70.0
    min_average_speed_mm_s: float = 150.0
    min_duration_s: float = 0.12
    max_duration_s: float = 0.8
    max_vertical_ratio: float = 0.55
    max_depth_ratio: float = 0.75
    min_direction_consistency: float = 0.8
    reversal_tolerance_mm: float = 20.0
    cooldown_s: float = 0.4
    max_gap_s: float = 0.25
    max_step_mm: float = 150.0
    # Applied by the swipe engine (lib/gestures/registry.py), not the recognizer; 0 disables.
    dropout_bridge_s: float = 0.0       # tracking dropouts this short keep the swipe state
    return_suppression_s: float = 0.0   # ignore an opposite swipe this soon after a swipe

    def __post_init__(self):
        if self.motion_mode not in ("palm20", "median5"):
            raise ValueError("motion_mode must be palm20 or median5")
        camera_to_user(np.zeros(3), self.right_axis_camera, self.up_axis_camera)
        for key, value in asdict(self).items():
            if key.endswith('_camera') or key == 'motion_mode':
                continue
            if key in ('dropout_bridge_s', 'return_suppression_s'):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'{key} must be zero or positive and finite')
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
        if self.min_duration_s >= self.max_duration_s:
            raise ValueError('min duration must be below max duration')
        if self.stable_speed_mm_s >= self.start_speed_mm_s:
            raise ValueError('stable speed must be below start speed')
        if self.min_direction_consistency > 1:
            raise ValueError('consistency must be <= 1')
        if self.start_hold_s >= self.max_duration_s or self.velocity_window_s >= self.max_duration_s:
            raise ValueError('start hold and velocity window must be below max duration')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text())) if path else cls()


MOTION_IDS = (5, 20, 8, 17, 11)


def motion_delta(current, reference, mode):
    """Reduce corresponding-point displacements, never subtract median positions."""
    displacements = current-reference
    return displacements[1] if mode == 'palm20' else np.median(displacements, axis=0)


def motion_quality(current, reference):
    displacements = current-reference
    median = np.median(displacements, axis=0)
    residual = np.linalg.norm(displacements-median, axis=1)
    a, b = reference[2]-reference[3], current[2]-current[3]
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    angle = None if scale <= 1e-9 else float(np.degrees(np.arccos(np.clip(np.dot(a,b)/scale,-1,1))))
    return {'point_displacements_mm': displacements.tolist(),
            'median_displacement_mm': median.tolist(),
            'displacement_residual_median_mm': float(np.median(residual)),
            'displacement_residual_max_mm': float(np.max(residual)),
            'palm_axis_change_deg': angle}


class SwipeRecognizer:
    def __init__(self, config=None):
        self.config = config or SwipeConfig()
        self.reset()

    def reset(self):
        self.state = 'WAIT_STABLE'
        self.reason = 'reset'
        self.history = deque(maxlen=512)
        self.stable_since = None
        self.pending_since = None
        self.direction = 0
        self.last_time = None
        self.last_raw = None
        self.smooth = None
        self.identity = None
        self.cooldown_until = None
        self.metrics = {}

    def _wait(self, reason):
        self.state = 'WAIT_STABLE'
        self.stable_since = None
        self.pending_since = None
        self.reason = reason

    def update(self, f):
        c = self.config
        if not f.valid:
            self.reset()
            return None
        if f.coordinate_frame != 'left_camera':
            raise ValueError('SwipeRecognizer expects left_camera input; mapping is applied once internally')
        t = float(f.timestamp_s)
        p = np.array([camera_to_user(f.landmarks_world_mm[i], c.right_axis_camera, c.up_axis_camera)
                      for i in MOTION_IDS])
        if not math.isfinite(t) or not np.isfinite(p).all():
            self.reset()
            return None
        identity = (f.hand_id, f.handedness, f.segment_id)
        if self.last_time is not None:
            dt = t-self.last_time
            if (identity != self.identity or dt <= 0 or dt > c.max_gap_s
                    or np.linalg.norm(motion_delta(p, self.last_raw, c.motion_mode)) > c.max_step_mm):
                self.reset()
                self.reason = 'discontinuity'
        if self.last_time is None:
            self.smooth = p.copy()
            self.last_raw, self.last_time, self.identity = p, t, identity
            self.history.append((t, p.copy()))
            return None
        dt = t-self.last_time
        self.smooth += (1-math.exp(-dt/c.smoothing_tau_s))*(p-self.smooth)
        self.last_raw, self.last_time, self.identity = p, t, identity
        self.history.append((t, self.smooth.copy()))
        # Keep one sample preceding the velocity window boundary.
        while len(self.history) > 2 and self.history[1][0] <= t-c.velocity_window_s:
            self.history.popleft()
        old_t, old_p = self.history[0]
        velocity = motion_delta(self.smooth, old_p, c.motion_mode)/(t-old_t)
        speed = float(np.linalg.norm(velocity))
        vx = float(velocity[0])
        self.metrics = {'motion_mode': c.motion_mode, 'vx_mm_s': vx, 'speed_mm_s': speed,
                        'window_quality': motion_quality(self.smooth, old_p), 'blocked_by': []}
        if self.state == 'COOLDOWN':
            self.metrics['blocked_by'] = ['cooldown']
            if t >= self.cooldown_until:
                self._wait('cooldown_finished')
            return None
        if self.state == 'WAIT_STABLE':
            self.metrics['blocked_by'] = ['awaiting_stability']
            if speed <= c.stable_speed_mm_s:
                if self.stable_since is None:
                    self.stable_since = t
                if t-self.stable_since >= c.stable_duration_s:
                    self.state, self.reason = 'READY', 'stable'
            else:
                self.stable_since = None
            return None
        if self.state == 'READY':
            horizontal = abs(vx) >= c.start_speed_mm_s and abs(vx) >= max(abs(velocity[1]), abs(velocity[2]))
            sign = 1 if vx > 0 else -1
            if not horizontal:
                self.metrics['blocked_by'] = ['start_speed_or_direction']
                self.pending_since = None
                return None
            if self.pending_since is None or sign != self.direction:
                self.pending_since, self.direction = t, sign
                self.origin_t, self.origin = old_t, old_p.copy()
            if t-self.pending_since < c.start_hold_s:
                self.metrics['blocked_by'] = ['start_hold']
                return None
            self.state, self.reason = 'MOVING', 'start_confirmed'
            delta = motion_delta(self.smooth, self.origin, c.motion_mode)
            self.previous_motion = delta.copy()
            self.path_x = abs(float(delta[0]))
            self.max_y = abs(float(delta[1]))
            self.max_z = abs(float(delta[2]))
            self.peak_progress = max(0., self.direction*float(delta[0]))
        else:
            current_delta = motion_delta(self.smooth, self.origin, c.motion_mode)
            self.path_x += abs(float(current_delta[0]-self.previous_motion[0]))
            self.previous_motion = current_delta.copy()
        delta = motion_delta(self.smooth, self.origin, c.motion_mode)
        duration = t-self.origin_t
        progress = self.direction*float(delta[0])
        self.max_y = max(self.max_y, abs(float(delta[1])))
        self.max_z = max(self.max_z, abs(float(delta[2])))
        self.peak_progress = max(self.peak_progress, progress)
        consistency = abs(float(delta[0]))/max(self.path_x, 1e-9)
        self.metrics.update(dx_mm=float(delta[0]), duration_s=duration, consistency=consistency,
                            max_y_mm=self.max_y, max_z_mm=self.max_z)
        self.metrics['candidate_quality'] = motion_quality(self.smooth, self.origin)
        checks = {'min_duration': duration >= c.min_duration_s,
                  'min_displacement': progress >= c.min_displacement_mm,
                  'average_speed': progress/duration >= c.min_average_speed_mm_s,
                  'vertical_excursion': self.max_y <= c.max_vertical_ratio*progress,
                  'depth_excursion': self.max_z <= c.max_depth_ratio*progress,
                  'direction_consistency': consistency >= c.min_direction_consistency}
        self.metrics['blocked_by'] = [key for key, ok in checks.items() if not ok]
        if duration > c.max_duration_s:
            self.metrics['blocked_by'].append('timeout')
            self._wait('timeout')
        elif self.peak_progress-progress > c.reversal_tolerance_mm:
            self.metrics['blocked_by'].append('reversal')
            self._wait('reversal')
        elif all(checks.values()):
            self.state, self.reason = 'COOLDOWN', 'completed'
            self.cooldown_until = t+c.cooldown_s
            return GestureProposal('swipe_right' if self.direction > 0 else 'swipe_left',
                                   'dynamic', 'completed', started_at_s=self.origin_t)
        return None
