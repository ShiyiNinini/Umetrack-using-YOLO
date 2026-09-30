"""Copy this interface for a gesture; no recognition algorithm is supplied."""
from __future__ import annotations

from ..schema import GestureProposal, HandFeatures


class RecognizerTemplate:
    def update(self, features: HandFeatures) -> GestureProposal | None:
        # Read features and maintain bounded temporal state here.
        # Static: return GestureProposal("number_1", "static", "active").
        # Dynamic: return GestureProposal("single_click", "dynamic", "completed").
        # Return None when unmatched. Confirm/release/rearm inside your recognizer.
        return None

    def reset(self) -> None:
        # Clear all motion history, pending actions and held-pose state here.
        pass
