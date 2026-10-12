"""Quest number rules: distinguish tucked thumb using signed palm-side projection.

Unlike distance to Palm (20), this stays negative when a straight thumb lies
across the palm. Provisional 0.20 palm-width lateral margin; retain team finger
thresholds and temporal hold/release. Right hand only, matching current bridge.
"""
import numpy as np
from meta_gesture.team_rules.recognizers.number import (NumberRecognizer, classify_number,
    FINGERS, AMBIGUOUS, THUMB_IN_TEMPLATES, THUMB_OUT_THREE)

class MetaNumberRecognizer(NumberRecognizer):
    def classify_landmarks(self, landmarks):
        result=classify_number(landmarks,self.config)
        p=np.asarray(landmarks,dtype=float)
        side=p[8]-p[17]
        width2=float(np.dot(side,side))
        if width2<1e-12:raise ValueError('collapsed palm')
        lateral=float(np.dot(p[0]-p[8],side)/width2)
        out=result['thumb_out'] and lateral>=0.20
        result.update(thumb_out=bool(out),thumb_lateral_palm_widths=lateral,gesture=None)
        if any(v==AMBIGUOUS for v in result['finger_states'].values()):return result
        pattern=tuple(result['finger_states'][k] for k in FINGERS)
        if out:
            if self.config.allow_thumb_three and pattern==THUMB_OUT_THREE:
                result.update(gesture='number_3',reason='thumb_index_middle')
            else:result['reason']='thumb_out_no_match'
        elif pattern in THUMB_IN_TEMPLATES:
            result.update(gesture=THUMB_IN_TEMPLATES[pattern],reason='pattern_match')
        else:result['reason']='no_template'
        return result
