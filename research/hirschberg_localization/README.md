# Reviewed Hirschberg pupil/reflex localizer

This is a new module inside the existing workspace. Existing datasets, annotations,
Hirschberg geometry and checkpoints are unchanged. The CNN predicts four centers
from the stored bilateral image and a three-state visibility head. This baseline
does not yet implement clinical classification, automatic acceptance, or a validated
eye-crop detector. Keep the existing Hirschberg inference separate.

## Review real images first

```powershell
.\.venv312\Scripts\python.exe -B scripts/hirschberg_review_tool.py
```

203 accepted source images are available. Legacy coordinates are unverified proposals,
not gold labels. Select a point, click its center, choose visibility; identify the
main-source reflex independently. Pupil means pupil center, not iris center.
Mouse wheel shows magnification around pointer. Optional horizontal iris endpoints
give half their distance as the radius in stored source pixels. Clear a selected
endpoint if unreliable; missing scale remains null.

Enter verified subject ID, annotator and split; verify mirrored/unmirrored orientation
and anatomical OD/OS. Keep all images/sessions of one person in the same split.
Do not invent IDs from filenames or appearance. No automatic patient grouping exists.
Metadata for the new iPhone capture protocol is not backfilled onto legacy images.
The tool currently reviews existing accepted sources only; ingesting new captures
and their session/device metadata is a later step.

Accept appends a timestamped revision to `processed/hirschberg_localization_reviews.jsonl`.
Reject also appends a revision; newest decision wins. Imported proposals are preserved
separately. Closing/skipping does not save. No original image or legacy CSV is written.

Review 20–30 images to settle conventions, then aim for 100–200 QC images from
30–50 verified people. The minimum gate of 20 reviewed images only permits a pilot;
it does not demonstrate clinical accuracy. All train/val/test partitions must exist.

## Check and train

```powershell
.\.venv312\Scripts\python.exe -B scripts/hirschberg_localizer.py check --reviews processed/hirschberg_localization_split_verified_v1.jsonl
.\.venv312\Scripts\python.exe -B scripts/hirschberg_localizer.py train --reviews processed/hirschberg_localization_split_verified_v1.jsonl --output research/hirschberg_localization/runs/pilot_next --epochs 40 --device cuda
.\.venv312\Scripts\python.exe -B scripts/hirschberg_localizer.py evaluate --reviews processed/hirschberg_localization_split_verified_v1.jsonl --checkpoint research/hirschberg_localization/runs/pilot_v2/best.pt --device cuda > reports/localizer_pilot_v2_test.json
.\.venv312\Scripts\python.exe -B scripts/hirschberg_localizer.py infer --checkpoint research/hirschberg_localization/runs/pilot_v2/best.pt --image harschberg_data_detect/esotropia_harschberg/esotropia_013.jpg
```

Training requires torch (not torchvision/timm for this module); no package is installed
automatically. The pilot runtime is pinned in this module's requirements.txt.
Check readiness before installing.
Output directory must not exist: old checkpoints cannot be overwritten. Validation
selects the checkpoint; test images never enter the optimizer or selection loop.
Review snapshot and seed/config are saved. Test subjects/image hashes are checked
against train/validation identities stored in the checkpoint.

Aspect-preserving resize with padding stores the exact inverse transform. Visible
centers supervise spatial Gaussian heatmap cross-entropy; occluded/not_visible centers are masked. V2 adds
normalized image-position channels to distinguish four targets in bilateral images. Visibility
has independent categorical supervision. No augmentation flips anatomical sides.
Report source pixel error on all visible targets even when the visibility head fails;
iris-radius normalized error is available only for images with reviewed scale.
This is a localization pilot, not an independently validated screening model.
Inference outputs proposals with HUMAN_REVIEW or INCONCLUSIVE, never a clinical class.

## Subject mapping confirmed on 2026-10-05

The owner explicitly confirmed that the 156 accepted images belong to 156 different
people. This is an owner statement, not independent verification from acquisition
records. The original review log and the user-edited mapping remain unchanged.
The corrected mapping and verified split are separate files. With seed 42:
110 train (34 eso / 32 exo / 44 normal), 23 validation (7 / 7 / 9),
23 test (7 / 7 / 9). No subject ID or exact image hash crosses the partitions.

The completed 40-epoch pilot is `runs/pilot_v2/best.pt`, selected at epoch 32 with
4.826 px validation error. Test error: mean 5.070 px, median 3.499 px across 90 visible
targets from 23 images. `runs/pilot_v2/REPORT.md` documents failure cases and visibility
limitations. `pilot_v1` is a rejected background-collapse baseline, not the usable checkpoint.
No clinical classifier has been trained. `pilot_next` in the example train command must
be a new directory; it is not run automatically. PyTorch 2.7.1+cu128 is installed in `.venv312`.

## CNN + geometry development experiments

The geometry adapter in `geometry.py` uses the pupil-to-primary-reflex vector in stored
source pixels. It keeps iris-radius normalization null when scale is missing. It does
not use older limbus/diameter features or convert measurements to clinical units.

Two per-eye experiments completed using 109 train images, 23 validation images; one
training image (`normal_115.jpg`) was excluded because its mirrored flag conflicts
with the annotated anatomical sides. Its original image/annotation remains unchanged.
Both eyes share a two-target CNN and inverse crop/flip/letterbox transforms. Crops
are deterministic bilateral halves, not ground-truth-centered boxes and not a learned
detector for full-face images. The candidate requires an already bilateral eye image.

Selected development candidate: `runs/eye_crop_192_v1/best.pt`, epoch 34.
Validation vector error: 4.028 px versus 6.995 px for the original bilateral v2.
This is validation optimization, not a new test result; test was not evaluated again.
See `runs/cnn_geometry_optimization_v1/REPORT.md` for the comparison and limitations.

```powershell
.\.venv312\Scripts\python.exe -B scripts/hirschberg_iris_scale_tool.py
.\.venv312\Scripts\python.exe -B scripts/benchmark_hirschberg_geometry.py --checkpoint research/hirschberg_localization/runs/eye_crop_192_v1/best.pt --split val --device cuda --output reports/eye_crop_192_geometry_val_with_scale.json
```

The scale tool initially offers 30 images (all 23 validation and 7 train); existing
centers are read-only. Select image-left/image-right iris boundaries for each anatomical
eye and explicitly mark the scale valid only when measurable. Four endpoints are
optional: unmeasurable eyes keep radius null. Scale-only revisions append to
`processed/hirschberg_iris_scale_reviews.jsonl`, never the original center log.
After this batch, `--limit 0` offers all remaining train/validation images. A new output
path is required when rerunning the benchmark. All inference remains HUMAN_REVIEW or
INCONCLUSIVE; visibility rejection, classifier and a fresh external test remain pending.

## Geometry classifier pilot after scale batch 2

60 scale images have been reviewed. Fully measurable feature rows: 28 train and
12 validation people. `runs/geometry_classifier_pilot_v1/cnn_geometry.joblib` is a
new StandardScaler + balanced LogisticRegression research classifier, trained on
CNN-derived radius-normalized pupil/reflex geometry. Scaler fits train only.
No test rows or hyperparameter search were used. This supersedes earlier status
notes saying no geometry classifier had been trained.

Development validation: 7/12 correct (58.3%), macro F1 0.447; 0/4 Exo recognized.
The separate human-center diagnostic reached 11/12; that is not the CNN pipeline score.
Both use manually reviewed scale, and validation was already used for CNN selection.
This pilot is not ready to replace the existing model. CNN checkpoints remain unchanged.
Read `runs/geometry_classifier_pilot_v1/REPORT.md` and `evaluation.json` for failure details.

Classifier inference accepts the eye-localizer JSON measurement, verifies its CNN
checkpoint hash and requires bilateral reviewed iris-normalized geometry. Missing
scale/targets produces INCONCLUSIVE; class proposals always require HUMAN_REVIEW.
The current CUDA driver failed to initialize during batch 2, so feature export and
inference were verified on CPU. No packages were installed in this batch.

```powershell
.\.venv312\Scripts\python.exe -B scripts/hirschberg_geometry_classifier.py infer --model research/hirschberg_localization/runs/geometry_classifier_pilot_v1/cnn_geometry.joblib --measurement research/hirschberg_localization/runs/geometry_classifier_pilot_v1/inference_measurement_example.json
```
