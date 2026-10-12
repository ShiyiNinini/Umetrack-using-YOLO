"""Quest thumbs candidate: up-only entry/retention direction adaptation.
Original shape gates and down paths remain unchanged. Unit Y is tracking-space
up; this is not inferred physical gravity. Thresholds require live validation.
"""
import numpy as np
from meta_gesture.team_rules.recognizers.thumbs import ThumbsRecognizer
from meta_gesture.team_rules.thumb_math import classify_thumb_pose
from meta_gesture.core.schema import GestureProposal

class MetaThumbsRecognizer(ThumbsRecognizer):
    up_entry_cosine=0.60
    up_release_cosine=0.50

    def __init__(self):
        super().__init__(up_world=(0,1,0),coordinate_frame='quest_tracking')

    def reset(self):
        super().reset()
        self.last_decision=None

    def update(self,features):
        if features.coordinate_frame!=self.coordinate_frame:
            raise ValueError('Thumb coordinate frame mismatch')
        if not features.valid or not np.isfinite(features.timestamp_s):
            self.reset();return None
        try:
            d=classify_thumb_pose(features.landmarks_world_mm,self.up_world,self.config,
                retaining=self._candidate if self._active else None)
        except (ValueError,TypeError,OverflowError):
            self.reset();return None
        if all(d['gates'].values()):
            limit=self.up_release_cosine if self._active and self._candidate=='thumbs_up' else self.up_entry_cosine
            if d['direction_cosine']>=limit:
                d.update(raw_label='thumbs_up',reason='shape_and_direction',direction_path='meta_up_retained' if limit==self.up_release_cosine else 'meta_up_entry')
        self.last_decision=d
        label=d['raw_label']
        if label=='other':
            super().reset();return None
        if label!=self._candidate:
            self._candidate=label;self._started_at=features.timestamp_s;self._active=False
        self._active=features.timestamp_s-self._started_at+1e-12>=self.config.hold_seconds
        return GestureProposal(gesture=label,kind='static',phase='active' if self._active else 'candidate',score=1.0,started_at_s=self._started_at)
