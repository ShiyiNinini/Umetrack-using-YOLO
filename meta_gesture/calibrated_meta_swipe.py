"""Natural-hand yaw reference, acquired after half a second of stable pose.
With live head context, yaw is relative to headset horizontal heading. Tracking reset/reconnect discards the calibration;
shape changes reset motion only, never silently recalibrate at a held endpoint.
Existing Meta swipe shape, vertical, motion and neutral-start limits retained.
"""
from collections import deque
import math
import numpy as np
from meta_gesture.wrist_swing import WristSwingRecognizer,WristSwingConfig
from meta_gesture.team_rules.recognizers.finger_geometry import all_finger_features


def wrap_degrees(angle):return (angle+180.)%360.-180.

class _CalibratedCore(WristSwingRecognizer):
    def __init__(self,owner):
        self.owner=owner
        super().__init__(WristSwingConfig(max_step_deg=75.,max_normal_vertical_component=.75,max_wrist_excursion_mm=80.))
    def measure_hand(self,features):return self.owner.measure_for_core(features)
    def update(self,features):
        previous_state=self.state;previous_reason=self.reason
        result=super().update(features)
        if previous_reason=='await_outward_side' and self.reason=='reversal':
            # A rejected inward return must not consume the next outward motion.
            self.state='READY';self.reason='retry_outward_after_return'
            self.pending_since=None
        # Check the motion's origin, not its advancing angle. Otherwise an
        # outward swing loses READY at the boundary before start confirmation.
        outside_origin=(self.pending_since is not None and abs(self.origin_angle)>30.)
        outside_rest=(self.state=='READY' and self.pending_since is None
                      and abs(self.smooth_angle)>30.
                      and (previous_state!='READY' or abs(self.metrics.get('angular_speed_deg_s',0.))<=self.config.stable_angular_speed_deg_s))
        if outside_origin or outside_rest:
            self._wait('return_to_calibrated_neutral');self.metrics['blocked_by']=['return_to_calibrated_neutral']
            return None
        outward_limit=20. if self.owner.has_completed_swipe else 10.
        if result is not None and self.direction*self.metrics['angle_deg']<outward_limit:
            # Returning from an offset rest toward the center is not a new
            # opposite swipe. Complete only after reaching that outward side.
            self.state='MOVING';self.reason='await_outward_side'
            self.metrics['blocked_by']=['outward_side']
            return None
        return result

class CalibratedMetaWristSwingRecognizer:
    calibration_hold_s=0.5
    calibration_yaw_spread_deg=8.0
    calibration_wrist_spread_mm=30.0
    def __init__(self, return_hold_s=.20):
        if not math.isfinite(return_hold_s) or return_hold_s <= 0:
            raise ValueError("return_hold_s must be positive and finite")
        self.return_hold_s=float(return_hold_s)
        self.core=_CalibratedCore(self)
        self.reset()
    def reset(self):
        self.reference_yaw_deg=None
        self.calibration_samples=deque()
        self.core.reset()
        self.state='CALIBRATING';self.reason='hold_natural_neutral';self.metrics={'blocked_by':['calibration']}
        self.last_head_sample=None
        self.awaiting_neutral=False
        self.neutral_since=None
        self.neutral_previous=None
        self.return_origin_angle=0.
        self.return_peak_angle=0.
        self.return_ready_after=0.
        self.has_completed_swipe=False
    def raw_measure(self,features):
        p=features.landmarks_world_mm
        try:g=all_finger_features(p)
        except (ValueError,TypeError,OverflowError):return None,'invalid_finger_geometry'
        if any(x['curl']>.22 or x['extension_ratio']<.85 for x in g.values()):return None,'swipe_fingers_not_extended'
        d=p[[8,11,14,17]].mean(axis=0)-p[5];n=np.cross(d,p[8]-p[17])
        if np.linalg.norm(d)<1e-9 or np.linalg.norm(n)<1e-9:return None,'degenerate_palm'
        d=d/np.linalg.norm(d);n=n/np.linalg.norm(n)
        if abs(d[1])>.5:return None,'fingers_not_horizontal'
        if abs(n[1])>.75:return None,'palm_not_vertical'
        yaw=math.degrees(math.atan2(d[0],d[2]))
        context=getattr(self,'head_context',None)
        if context is not None:
            if not context.get('valid',False):return None,'head_pose_unavailable'
            yaw=wrap_degrees(yaw-context['yaw_deg'])
        return (yaw,p[5].copy()),None
    def measure_for_core(self,features):
        measured,reason=self.raw_measure(features)
        if measured is None:return None,reason
        yaw,wrist=measured;angle=wrap_degrees(yaw-self.reference_yaw_deg)
        if abs(angle)>110:return None,'hand_points_backwards_relative_to_neutral'
        return (angle,wrist,-1.),None
    def update(self,features):
        if features.coordinate_frame!='quest_tracking':raise ValueError('Expected quest_tracking')
        if not features.valid:self.reset();return None
        context=getattr(self,'head_context',None)
        if context is not None:
            if not context.get('valid',False):
                self.core.reset();self.calibration_samples.clear();self.last_head_sample=None
                self.neutral_since=None;self.neutral_previous=None
                self.state='WAIT_HEAD';self.reason='head_pose_unavailable';self.metrics={'blocked_by':[self.reason]};return None
            current=(features.timestamp_s,context['yaw_deg'])
            previous=self.last_head_sample;self.last_head_sample=current
            if previous is not None and current[0]>previous[0]:
                head_speed=abs(wrap_degrees(current[1]-previous[1]))/(current[0]-previous[0])
                if head_speed>45.:
                    self.core.reset();self.calibration_samples.clear()
                    self.neutral_since=None;self.neutral_previous=None
                    self.state='WAIT_STABLE';self.reason='head_turning';self.metrics={'blocked_by':[self.reason],'head_speed_deg_s':head_speed};return None
        if self.reference_yaw_deg is None:
            measured,reason=self.raw_measure(features)
            if measured is None:
                self.calibration_samples.clear();self.reason=reason
                self.metrics={'blocked_by':[reason],'calibration_elapsed_s':0.};return None
            yaw,wrist=measured;t=features.timestamp_s
            # Startup can first see a stable sideways hand used for pointing.
            # Do not silently declare that endpoint the user's forward neutral.
            if context is not None and abs(yaw)>20.:
                self.calibration_samples.clear();self.state='CALIBRATING'
                self.reason='point_hand_forward_for_calibration'
                self.metrics={'blocked_by':[self.reason],'head_relative_yaw_deg':yaw,'calibration_elapsed_s':0.}
                return None
            samples=self.calibration_samples
            if samples and (t<=samples[-1][0] or t-samples[-1][0]>.25):samples.clear()
            samples.append((t,yaw,wrist))
            while len(samples)>1 and samples[1][0]<=t-self.calibration_hold_s:samples.popleft()
            angles=np.array([wrap_degrees(x[1]-samples[0][1]) for x in samples])
            spread=float(np.ptp(angles));travel=max(float(np.linalg.norm(x[2]-samples[0][2])) for x in samples)
            if spread>self.calibration_yaw_spread_deg or travel>self.calibration_wrist_spread_mm:
                samples.clear();samples.append((t,yaw,wrist));self.reason='keep_neutral_still'
            else:self.reason='hold_natural_neutral'
            elapsed=t-samples[0][0]
            self.metrics={'blocked_by':['calibration'],'calibration_elapsed_s':elapsed,'yaw_spread_deg':spread,'wrist_spread_mm':travel}
            if elapsed+1e-12>=self.calibration_hold_s:
                self.reference_yaw_deg=wrap_degrees(samples[0][1]+float(np.mean(angles)))
                samples.clear();self.core.reset();self.reason='neutral_calibrated';self.state='WAIT_STABLE'
                self.metrics={'blocked_by':['awaiting_stability'],'reference_yaw_deg':self.reference_yaw_deg}
            return None
        if self.awaiting_neutral:
            # Keep the same smoothed stability measurement as normal recognition.
            # Any event produced by the core during the return is discarded.
            self.core.update(features)
            measured,reason=self.raw_measure(features)
            angle=None;returned=False;stable=False
            if measured is None:
                self.neutral_since=None
            else:
                yaw,wrist=measured;t=features.timestamp_s
                angle=wrap_degrees(yaw-self.reference_yaw_deg)
                origin=self.return_origin_angle
                if abs(angle-origin)>abs(self.return_peak_angle-origin):
                    self.return_peak_angle=angle
                excursion=abs(self.return_peak_angle-origin)
                recovery=excursion-abs(angle-origin)
                # A broad natural resting band alone would unlock at a small
                # held endpoint. Require actual recovery from the outward peak.
                returned=(abs(angle)<=45. and (abs(angle)<=30. or recovery>=excursion*.6)
                          and recovery>=min(10.,excursion*.4))
                metrics=self.core.metrics
                stable=('angular_speed_deg_s' in metrics
                        and abs(metrics['angular_speed_deg_s'])<=20.
                        and metrics['wrist_speed_mm_s']<=100.)
                if returned and stable:
                    if self.neutral_since is None:self.neutral_since=t
                    if t-self.neutral_since>=self.return_hold_s and t>=self.return_ready_after:
                        self.awaiting_neutral=False
                        # We just verified the stable hold; do not require a
                        # second hold that would swallow the next quick swing.
                        if abs(angle)>30.:
                            self.reference_yaw_deg=wrap_degrees(self.reference_yaw_deg+angle)
                            self.core.smooth_angle-=angle
                            if "angle_deg" in self.core.metrics:self.core.metrics["angle_deg"]-=angle
                            self.core.history=deque((ht,ha-angle,hw) for ht,ha,hw in self.core.history)
                            if self.core.last_raw is not None:self.core.last_raw=(self.core.last_raw[0]-angle,self.core.last_raw[1])
                        self.core._wait('returned_to_neutral')
                        self.core.state='READY'
                        self.neutral_since=None;self.neutral_previous=None
                else:self.neutral_since=None
            self.state='WAIT_NEUTRAL' if self.awaiting_neutral else 'READY'
            self.reason='return_to_neutral_and_hold' if self.awaiting_neutral else 'returned_to_neutral'
            self.metrics=dict(self.core.metrics,blocked_by=[self.reason] if self.awaiting_neutral else [],
                              reference_yaw_deg=self.reference_yaw_deg,
                              return_origin_deg=self.return_origin_angle,return_peak_deg=self.return_peak_angle,
                              returned=returned,stable=stable)
            return None
        result=self.core.update(features)
        if result is not None and result.phase=='completed':
            self.has_completed_swipe=True
            self.awaiting_neutral=True;self.neutral_since=None;self.neutral_previous=None
            self.return_origin_angle=self.core.origin_angle
            self.return_peak_angle=self.core.metrics['angle_deg']
            self.return_ready_after=features.timestamp_s+self.core.config.cooldown_s
        self.state=self.core.state;self.reason=self.core.reason
        self.metrics=dict(self.core.metrics,reference_yaw_deg=self.reference_yaw_deg)
        if context is not None:self.metrics.update(head_yaw_deg=context.get("yaw_deg"),head_relative=True)
        return result
