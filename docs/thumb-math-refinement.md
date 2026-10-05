# Real-time thumb math refinement

The registered ThumbsRecognizer now uses lib/gestures/thumb_math.py. No changes to the shared update/reset contract, registry, schema, tracking adapter or 250 ms engine gap timeout.

- Normalize coordinates by palm width ||p8-p17|| after subtracting wrist p5.
- Keep existing four-finger curl/extension and thumb/palm and thumb/index-tip separation gates.
- Replace the hard thumb-angle gate with minimum thumb-tip distance to index segments 8-9, 9-10, 10-1 >=0.35 palm widths. Segment distance uses clamped projection. The joint angle remains diagnostic. This provisional threshold measures skeleton clearance, not skin contact.
- Direction entry uses ThumbConfig.min_direction_cosine (default 0.70). Only after confirmation, retention uses min(0.60, entry). Shape failure and invalid tracking still release immediately. A direction reversal must confirm again.
- Camera -Y remains up; normalization does not correct camera tilt or missing tracking.

The old offline classify_features/GesturePipeline, feature schema and model training vectors remain unchanged for compatibility. ThumbConfig.min_thumb_angle_deg still applies to that offline baseline, but not to the refined real-time recognizer. Use classify_thumb_pose for stateless refined entry diagnostics; retaining is supplied only by an active recognizer.

Only thumb_math.py (new), recognizers/thumbs.py, test_thumbs_recognizer.py and this document change. Test fixtures move the thumb away from the index skeleton; additional tests cover bent thumbs, normalization, index contact and direction hysteresis.

Saved left-hand experiment: up 379 -> 428 active frames, down 133 -> 156 at the same 250 ms timeout. These are not accuracy scores. Right hands and negative poses still need physical validation. Timing-related resets are intentionally unchanged.

Old external comparison scripts now load the refined repository recognizer as their baseline; their historical baseline captions should not be used for comparisons after integration. Run the normal --gestures entry point for the integrated recognizer.


## Hand-relative thumbs-down direction

An additional thumbs-down path uses the average of unit MCP-to-PIP vectors (8->9, 11->12, 14->15, 17->18). Project this reference and thumb vector 6->0 into native camera XY. Choose the perpendicular to the reference that has positive camera Y (down). The signed angle is -atan2(thumb dot down-side, thumb dot reference), in degrees. It must be between -90 and -5 inclusive, with 3D direction cosine q <= -0.40. All existing shape gates still apply. Zero degrees is excluded to avoid a thumb merely alongside the knuckles.

This path supplements the old vertical-down path; it does not change thumbs up, timing, registry or schemas. It has no extra retention hysteresis. It is disabled for non-native up vectors, nearly vertical knuckle references, cancelling reference bones and severe depth foreshortening. The ordinary 3D path remains available in these cases. The reference comes from the hand, not a measured forearm axis or gravity.

Diagnostics expose relative_down_angle_deg (None if unavailable) and relative_down_match (direction alone, not full gesture acceptance).

Replay with the same 250 ms engine timeout: new down recording active frames 11->65; old down 156->268; fist 0->0; saved up remains exactly identical at 428 active frames. Positive and negative frames lack precise manual annotations; these counts do not establish general accuracy. Validate on right hands, sideways thumbs and rotated fists before treating thresholds as final.


## Inward-wrist 3D fallback trial

Down direction now also passes at q <= -min(config.min_direction_cosine, 0.55), independently of the projected knuckle reference. All shape gates still apply. Default tolerance is about 56.6 degrees from camera down. Up rules, shared interface and 250 ms engine timeout are unchanged. No additional fallback retention band is introduced.

Diagnostic direction_path names the accepting path (up_3d, down_3d_strict, down_3d_retained, down_knuckle_relative, down_3d_fallback), or None if rejected. down_fallback_match only describes its direction condition. These provisional thresholds still require testing with rotated fists, sideways and depth-pointing thumbs on both hands.
