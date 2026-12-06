# Reflex and iris quality checks v2

This is an unvalidated research QC layer for the local real-image page. It does not claim clinical performance and does not train or replace a model.

## Current behavior

- Reflex bright-spot proposals are found only inside the existing visible-eye polygon, predicted iris disc, and a disc of radius `0.4 * iris_radius` around the pupil point. The CNN point must also pass the ROI check. A pupil-to-reflex vector greater than `0.4 * iris_radius` is marked `Invalid Landmark / Low Confidence` and bypasses the classifier.
- A second, review-only glint proposal applies grayscale threshold 230, a 3-pixel morphological opening, and connected-component bounds of 3–10 pixels in each dimension. Centroids are intensity-weighted within each connected spot. Candidates are ranked by local contrast and then distance to iris center; none replaces the CNN landmark automatically. The UI shows numbered candidate crops and coordinates.
- On full-face captures, the page records MediaPipe iris center and four boundary landmarks. It calculates the vertical-to-horizontal bounding-box ratio from four iris landmarks; values outside 0.85–1.0 cause abstention. When both iris diameters exist, a relative bilateral radius difference above 15% also causes abstention.

## Limits

- The visible-eye mask comes from FaceMesh contour points, and the iris disc comes from predicted geometry. Neither is an iris segmentation mask. The pupil is not segmented into a pixel mask either.
- MediaPipe returns iris landmarks, not an iris pixel segmentation. The project currently has no manually labelled visible-iris masks, so a segmentation network cannot yet be trained/evaluated on this dataset.
- CLAHE plus RANSAC ellipse fitting was not activated. It is a separate unvalidated detector path; the present labels do not provide enough visible boundary points to verify ellipse fits, especially with ptosis.
- The four-point bounding-box ratio is only a coarse proxy for ellipse eccentricity; it is not a fitted ellipse. Threshold 230 and 3–10 pixel component bounds depend on exposure and image resolution. The axis-ratio and bilateral-radius rules are also unvalidated and can abstain on off-axis/perspective captures. All cutoffs are research safeguards, not diagnostic thresholds.
- Human review is required to identify the primary light source when several reflections exist. Brightness and distance alone cannot prove which glint came from the intended flash.

No source image, human annotation, trained checkpoint, or classifier was changed. No training was run.
