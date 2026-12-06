# Binocular capture guard — research only

Use normalized corneal-reflex minus pupil vectors in one camera coordinate frame, undoing mirror and mapping anatomical OD/OS. Do not compare nasal-axis signs directly: their horizontal signs are opposite between eyes.

v_OD=(reflex-pupil)/predicted_iris_radius; v_OS analogous. C=(v_OD+v_OS)/2 is common component. D=v_OD-v_OS is relative difference. Same-half-plane means dot(v_OD,v_OS)>0; this is purely a mathematical flag, not a calibrated clinical cutoff or proof of oblique fixation. Same-direction vectors can have different magnitudes and substantial D. Iris normalization/point detection errors can affect both.

Page records fixation as unknown/confirmed/offaxis. Missing geometry, unconfirmed fixation, or same-half-plane flag returns INCONCLUSIVE under a conservative unvalidated research policy. Classifier raw output retained separately in experimental_classifier_proposal for traceability; no disease score shown as the guarded conclusion. Opposite-direction vectors do not independently prove strabismus. No gaze-estimation model, automatic head-pose correction, vector recentering, or clinical conversion is introduced.

Existing CNN/classifier parameters, feature names, original geometry code, labels and old reports unchanged. No retraining or threshold optimization. New result JSON includes binocular_comparison and guard version. Old results remain untouched.

References: https://engage.aapos.org/glossary/strabismus-measurements describes comparing corneal reflections between eyes; it does NOT validate this numerical guard. Clinical validation on controlled fixation and difficult cases remains needed. Tests cover common shift cancellation, mirror invariance, same-direction unequal magnitudes, missing data and abstention.
