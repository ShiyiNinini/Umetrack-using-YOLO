"""Experimental horizontal wrist swing; thresholds require labelled headset trials."""
from collections import deque
from dataclasses import dataclass, asdict
import math
import numpy as np
from meta_gesture.core.coordinates import camera_to_user
from meta_gesture.core.schema import GestureProposal

@dataclass(frozen=True)
class WristSwingConfig:
    coordinate_frame: str = 'quest_tracking'
    right_axis_camera: tuple = (1.,0.,0.)
    up_axis_camera: tuple = (0.,1.,0.)
    smoothing_tau_s: float = .04
    velocity_window_s: float = .10
    stable_duration_s: float = .20
    stable_angular_speed_deg_s: float = 20.
    stable_wrist_speed_mm_s: float = 100.
    start_speed_deg_s: float = 60.
    start_hold_s: float = .04
    min_angle_deg: float = 20.
    min_average_speed_deg_s: float = 50.
    min_duration_s: float = .12
    max_duration_s: float = .9
    max_wrist_excursion_mm: float = 50.
    max_axis_vertical_component: float = .5
    max_normal_vertical_component: float = .5
    min_axis_depth_component: float = .35
    min_direction_consistency: float = .8
    reversal_tolerance_deg: float = 8.
    cooldown_s: float = .45
    max_gap_s: float = .25
    max_step_deg: float = 25.
    max_wrist_step_mm: float = 150.

    def __post_init__(self):
        if not isinstance(self.coordinate_frame,str) or not self.coordinate_frame:
            raise ValueError('coordinate_frame must be a nonempty string')
        camera_to_user(np.zeros(3),self.right_axis_camera,self.up_axis_camera)
        for key,value in asdict(self).items():
            if key.endswith('_camera') or key=='coordinate_frame':continue
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
                raise ValueError(f'{key} must be positive and finite')
        if self.stable_angular_speed_deg_s>=self.start_speed_deg_s:raise ValueError('stable speed must be below start speed')
        if self.min_duration_s>=self.max_duration_s:raise ValueError('invalid duration range')
        if max(self.start_hold_s,self.velocity_window_s)>=self.max_duration_s:raise ValueError('invalid time windows')
        for name in ('max_axis_vertical_component','max_normal_vertical_component','min_axis_depth_component','min_direction_consistency'):
            if getattr(self,name)>1:raise ValueError(f'{name} must be <=1')


def measure_hand(features,config):
    points=features.landmarks_world_mm
    wrist=camera_to_user(points[5],config.right_axis_camera,config.up_axis_camera)
    # Use proximal joints, avoiding finger curl at the fingertips.
    direction=camera_to_user(np.mean(points[[8,11,14,17]],axis=0)-points[5],config.right_axis_camera,config.up_axis_camera)
    across=camera_to_user(points[8]-points[17],config.right_axis_camera,config.up_axis_camera)
    normal=np.cross(direction,across)
    if np.linalg.norm(direction)<1e-9 or np.linalg.norm(normal)<1e-9:return None,'degenerate_palm'
    direction/=np.linalg.norm(direction);normal/=np.linalg.norm(normal)
    if abs(direction[1])>config.max_axis_vertical_component:return None,'fingers_not_horizontal'
    if abs(normal[1])>config.max_normal_vertical_component:return None,'palm_not_vertical'
    if abs(direction[2])<config.min_axis_depth_component:return None,'hand_points_sideways'
    # Increasing horizontal lean means finger bases move toward user right.
    # abs(depth) makes the calibrated depth sign immaterial; sideways poses are gated.
    angle=math.degrees(math.atan2(direction[0],abs(direction[2])))
    return (angle,wrist,math.copysign(1,direction[2])),None


class WristSwingRecognizer:
    def __init__(self,config=None):
        self.config=config or WristSwingConfig();self.reset()

    def reset(self):
        self.state='WAIT_STABLE';self.reason='reset';self.metrics={}
        self.history=deque();self.last_time=None;self.last_raw=None
        self.identity=None;self.stable_since=None;self.pending_since=None
        self.direction=0;self.cooldown_until=0

    def _wait(self,reason):
        self.state='WAIT_STABLE';self.reason=reason
        self.stable_since=None;self.pending_since=None

    def measure_hand(self,features):
        return measure_hand(features,self.config)

    def update(self,f):
        c=self.config
        if not f.valid:self.reset();return None
        if f.coordinate_frame!=c.coordinate_frame:raise ValueError(f'WristSwingRecognizer expects {c.coordinate_frame}')
        measured,reason=self.measure_hand(f)
        if measured is None:
            self.reset();self.reason=reason;self.metrics={'blocked_by':[reason]};return None
        angle,wrist,hemisphere=measured;t=f.timestamp_s
        identity=(f.hand_id,f.handedness,f.segment_id,hemisphere)
        if self.last_time is not None:
            dt=t-self.last_time
            if identity!=self.identity or dt<=0 or dt>c.max_gap_s or abs(angle-self.last_raw[0])>c.max_step_deg or np.linalg.norm(wrist-self.last_raw[1])>c.max_wrist_step_mm:
                self.reset();self.reason='discontinuity'
        if self.last_time is None:
            self.smooth_angle=angle;self.smooth_wrist=wrist.copy()
            self.last_time=t;self.last_raw=(angle,wrist);self.identity=identity
            self.history.append((t,angle,wrist.copy()));return None
        dt=t-self.last_time;alpha=1-math.exp(-dt/c.smoothing_tau_s)
        self.smooth_angle+=alpha*(angle-self.smooth_angle)
        self.smooth_wrist+=alpha*(wrist-self.smooth_wrist)
        self.last_time=t;self.last_raw=(angle,wrist);self.identity=identity
        self.history.append((t,self.smooth_angle,self.smooth_wrist.copy()))
        while len(self.history)>2 and self.history[1][0]<=t-c.velocity_window_s:self.history.popleft()
        old_t,old_angle,old_wrist=self.history[0]
        velocity=(self.smooth_angle-old_angle)/(t-old_t)
        wrist_speed=np.linalg.norm(self.smooth_wrist-old_wrist)/(t-old_t)
        self.metrics={'angle_deg':angle,'angular_speed_deg_s':float(velocity),'wrist_speed_mm_s':float(wrist_speed),'blocked_by':[]}
        if self.state=='COOLDOWN':
            self.metrics['blocked_by']=['cooldown']
            if t>=self.cooldown_until:self._wait('cooldown_finished')
            return None
        if self.state=='WAIT_STABLE':
            self.metrics['blocked_by']=['awaiting_stability']
            if abs(velocity)<=c.stable_angular_speed_deg_s and wrist_speed<=c.stable_wrist_speed_mm_s:
                if self.stable_since is None:self.stable_since=t
                if t-self.stable_since>=c.stable_duration_s:self.state='READY';self.reason='stable'
            else:self.stable_since=None
            return None
        if self.state=='READY':
            sign=1 if velocity>0 else -1
            if abs(velocity)<c.start_speed_deg_s:
                self.pending_since=None;self.metrics['blocked_by']=['start_angular_speed'];return None
            if self.pending_since is None or sign!=self.direction:
                self.pending_since=t;self.direction=sign
                self.origin_t=old_t;self.origin_angle=old_angle;self.origin_wrist=old_wrist.copy()
                self.max_wrist_excursion=0
            self.max_wrist_excursion=max(self.max_wrist_excursion,float(np.linalg.norm(wrist-self.origin_wrist)))
            if self.max_wrist_excursion>c.max_wrist_excursion_mm:
                self._wait('wrist_translation');self.metrics['blocked_by']=['wrist_translation'];return None
            if t-self.pending_since<c.start_hold_s:self.metrics['blocked_by']=['start_hold'];return None
            self.state='MOVING';self.reason='start_confirmed'
            self.previous_delta=self.smooth_angle-self.origin_angle
            self.path=abs(self.previous_delta);self.peak=max(0,self.direction*self.previous_delta)
        else:
            delta=self.smooth_angle-self.origin_angle
            self.path+=abs(delta-self.previous_delta);self.previous_delta=delta
        delta=self.smooth_angle-self.origin_angle;duration=t-self.origin_t
        progress=self.direction*delta;self.peak=max(self.peak,progress)
        self.max_wrist_excursion=max(self.max_wrist_excursion,float(np.linalg.norm(wrist-self.origin_wrist)))
        self.metrics.update(delta_angle_deg=delta,duration_s=duration,wrist_excursion_mm=self.max_wrist_excursion)
        checks={'min_duration':duration>=c.min_duration_s,'min_angle':progress>=c.min_angle_deg,
                'average_angular_speed':progress/duration>=c.min_average_speed_deg_s,
                'direction_consistency':abs(delta)/max(self.path,1e-9)>=c.min_direction_consistency}
        self.metrics['blocked_by']=[key for key,ok in checks.items() if not ok]
        if self.max_wrist_excursion>c.max_wrist_excursion_mm:
            self._wait('wrist_translation');self.metrics['blocked_by'].append('wrist_translation')
        elif duration>c.max_duration_s:self._wait('timeout');self.metrics['blocked_by'].append('timeout')
        elif self.peak-progress>c.reversal_tolerance_deg:self._wait('reversal');self.metrics['blocked_by'].append('reversal')
        elif all(checks.values()):
            self.state='COOLDOWN';self.reason='completed';self.cooldown_until=t+c.cooldown_s
            return GestureProposal('swipe_right' if self.direction>0 else 'swipe_left','dynamic','completed',started_at_s=self.origin_t)
        return None
