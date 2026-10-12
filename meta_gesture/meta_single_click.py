"""Conservative Meta pinch/release candidate; team V1 kept unchanged.
Thresholds are provisional and require labelled positive/negative live tests.
"""
from collections import deque
from meta_gesture.team_rules.recognizers.single_click import SingleClickRecognizer
from meta_gesture.core.schema import GestureProposal

class MetaSingleClickRecognizer(SingleClickRecognizer):
    open_confirm_s=0.12
    close_confirm_s=0.04
    deep_close_threshold=0.22

    def __init__(self):
        super().__init__(open_threshold=0.38,cooldown_s=0.25,max_palm_speed_mm_s=300.0)

    def reset(self):
        super().reset()
        self._open_since=None
        self._closed_since=None
        self._confirmed=False
        self._closed_samples=0
        self.reason='await_open'
        self._tap_history=deque(maxlen=24)

    def _disarm(self,reason):
        self._state='disarmed'
        self._clear_pinch()
        self._open_since=self._closed_since=None
        self._confirmed=False
        self._closed_samples=0
        self.reason=reason

    def _fast_tap_confirmed(self):
        # A short real tap can have only one closed sample at 30 Hz. Require
        # measured approach AND rebound samples, not an isolated contact jump.
        points=list(self._tap_history)
        if len(points)<5:return False
        starts=[i for i,(_,d) in enumerate(points[:-1]) if d>=self.open_threshold]
        if not starts:return False
        points=points[starts[-1]:]
        if len(points)<5 or not .06<=points[-1][0]-points[0][0]<=.45:return False
        distances=[d for _,d in points]
        valley=min(range(len(distances)),key=distances.__getitem__)
        if distances[valley]>self.close_threshold:return False
        before=distances[:valley];after=distances[valley+1:]
        if not any(self.close_threshold<d<self.open_threshold for d in before):return False
        if not any(self.close_threshold<d<self.open_threshold for d in after):return False
        if any(b-a>.05 for a,b in zip(distances[:valley],distances[1:valley+1])):return False
        if any(a-b>.05 for a,b in zip(distances[valley:],distances[valley+1:])):return False
        return True

    def update(self,features):
        now=features.timestamp_s
        distance=self.pinch_distance(features)
        if self._tap_history and (now<=self._tap_history[-1][0] or now-self._tap_history[-1][0]>.25):
            self._tap_history.clear()
        self._tap_history.append((now,distance))
        is_open=distance>=self.open_threshold
        is_closed=distance<=self.close_threshold
        # Fast approach/opening alone must not cancel preparation. Gate motion
        # when closing or while a pinch is in progress.
        if self._palm_too_fast(features) and (is_closed or self._state=='pinched'):
            self._disarm('palm_too_fast');self._tap_history.clear()
            return None
        if self._state=='cooldown':
            # Count the open release during cooldown, instead of throwing it
            # away and requiring a second open-confirm interval afterwards.
            if is_open:
                if self._open_since is None:self._open_since=now
                if now-self._open_since>=self.open_confirm_s:
                    self._state='ready';self.reason='ready'
            else:
                self._disarm('await_open_after_click')
            return None
        if self._state=='disarmed':
            if is_open:
                if self._open_since is None:self._open_since=now
                if now-self._open_since>=self.open_confirm_s:
                    self._state='ready';self.reason='ready'
            else:self._open_since=None
            return None
        if self._state=='ready':
            if not is_closed:return None
            self._state='pinched';self._pinch_started_at=now
            self._closed_since=now;self._min_distance=distance
            self._confirmed=False;self._closed_samples=1;self.reason='confirming_close'
            return self._candidate()
        held=now-self._pinch_started_at
        self._min_distance=min(self._min_distance,distance)
        if held>self.max_pinch_s:
            self._disarm('pinch_too_long');return None
        if is_closed:
            if self._closed_since is None:self._closed_since=now;self._closed_samples=0
            self._closed_samples+=1
            if now-self._closed_since>=self.close_confirm_s and self._min_distance<=self.deep_close_threshold:
                self._confirmed=True;self.reason='confirmed_close'
        elif not self._confirmed:
            # A release at 30 Hz can follow two closed samples before a third
            # closed callback reaches 40 ms. Count that observed continuous
            # close interval, but never accept a single-frame contact.
            if (is_open and self._closed_since is not None and self._closed_samples>=2
                    and now-self._closed_since>=self.close_confirm_s
                    and self._min_distance<=self.deep_close_threshold):
                self._confirmed=True
            else:self._closed_since=None;self._closed_samples=0
        if is_open:
            started=self._pinch_started_at;score=self._score();confirmed=self._confirmed or self._fast_tap_confirmed()
            self._disarm('released_without_confirmation')
            if not confirmed:
                # An unconfirmed blip is not a completed gesture. The hand was
                # already armed, so allow a genuine close immediately after it.
                self._state='ready'
                return None
            if self._last_click_at is not None and now-self._last_click_at<self.cooldown_s:
                self._state='ready';self.reason='click_rate_limit';return None
            self._state='cooldown';self._last_click_at=now;self._open_since=now;self.reason='completed'
            return GestureProposal(gesture='single_click',kind='dynamic',phase='completed',score=score,started_at_s=started)
        return self._candidate()
