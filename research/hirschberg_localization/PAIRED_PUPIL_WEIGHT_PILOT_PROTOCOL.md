# Paired pupil weighting pilot, fixed before training

Exploratory development experiment; validation has been viewed repeatedly.
No clinical accuracy claim, no automatic promotion, no test or fullface12 use.

134 frozen training images / 268 eye crops and 23 validation subjects from
resolution_finetune_pilot_seed31415_v1. Keep architecture, original 192 input,
Gaussian sigma2.5, bilateral half crop, argmax decoder, visibility CE coefficient
0.1, Adam fresh lr0.0001, seed31415, CPU4 deterministic, batch8, 280 updates.
Start from retained eye_crop_192_v1/best.pt. Reproduce the prior uniform index
plan exactly; reuse verified historical input192 step280 as matched control.

Only intervention: spatial CE pupil weight2 when BOTH human GT points are
visible. All other target weights1. Hidden targets remain masked. Divide by
the sum of visible weights to preserve the loss scale. Coincident GT centers
remain coincident; never manufacture displacement. No target/annotation edit.
This is a shared-network intervention, not independent pupil-only fine-tuning.

Before updates, evaluate retained and historical control on TRAIN only and
report paired pupil/reflex/vector errors by source and GT zero-vector subgroup.
Diagnostic does not select examples, coefficients or sampling. Use every train
eye, including unpaired and zero-vector examples.

Save steps70/140/210/280; evaluate ONLY final280 on validation. Primary contrast
is weighted280 minus historical matched192280 normalized vector error on the
same 29 scale-valid paired eyes. Bootstrap all23 subject clusters with valid-eye
error sums/counts, 10000 draws seed31415. Secondary: retained baseline contrast,
42 paired pupil/reflex errors and vector MSE decomposition, visibility, 84 paired
versus4 unpaired visible centers. No coefficient/seed/epoch search or early stop.
No overwrite of checkpoints, classifier, images, labels or previous reports.
