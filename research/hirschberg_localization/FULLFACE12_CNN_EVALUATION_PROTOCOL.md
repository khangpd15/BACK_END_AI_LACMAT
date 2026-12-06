# Fullface12 reference evaluation v1 — frozen before CNN evaluation

12 owner-confirmed new people stay evaluation-only for this round. No new training subjects, no reassignment of the historical train/val/test. This cohort has already been used for annotation and detector review, so it is an exploratory reference evaluation, not an untouched external clinical test. Disease labels remain unknown.

Retained model: eye_crop_192_v1/best.pt, SHA-256 cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941. CPU inference, architecture, argmax decoding, letterbox192 and horizontal canonicalization unchanged.

Frozen crop sources: the original two FaceMesh contour proposals per image in reference_sources_12fullface_pedseye_v1/new_fullface_manifest.jsonl, generated before human center review, with contour padding20%. Do not use human bbox, center, radius or bilateral ROI to construct an input crop. No threshold or padding search.

Two prespecified research input adapters share the same independent detector:

- detector_bilateral_half: union of the two proposals yields a bilateral eye ROI; split it at its midpoint and apply existing half-crop/canonical flip. This keeps a bilateral-input control, rather than feeding whole-face halves to a model trained on eye crops.
- detector_per_eye: use each original proposal directly, assign left/right from verified orientation and apply the same canonical flip.

For historical bilateral/periocular images, half-crop remains the current default. Full-face inputs require independent face detection; detection failure is INCONCLUSIVE, not fallback to full-face halves. These are source-aware research contracts, not a change to the production/training default. New fullface12 is not mixed into the historical training scale snapshot.

Evaluate all 12 images/24 eyes under both policies; errors over iris radius, source pixels, and visibility/in-crop coverage reported separately. Peak errors include failed visibility predictions rather than filtering to easy eyes. Pair differences and bootstrap resample by 12 subjects, not 24 independent eyes. Bootstrap is exploratory, not a basis for model/policy promotion. GT scale is an evaluation reference, not an inference scale estimate or clinical conversion.

No architecture/loss/checkpoint changes, retraining, clinical labels, clinical sensitivity/specificity, or historical test use. Further tuning after seeing results requires a new protocol and cannot claim this cohort is untouched.
