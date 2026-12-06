# Frozen paper-inspired pupil refinement pilot

Source: Karaaslan et al2023, Photodiagnosis and Photodynamic Therapy44,103805,
DOI10.1016/j.pdpdt.2023.103805, supplied local PDF. Read pp2-8 and figures8-13.
This is a hybrid adaptation, not exact reproduction or a new clinical algorithm.

Paper details used: HSV lower[30,0,0]/upper[179,255,100], largest external contour,
minEnclosingCircle; central trim20% each horizontal edge/24% each vertical edge;
nearest-reflex extremal boundary correction using equal opposing diameters,
inspired by Eq9-12. A general rhombus does not have equal diagonals; implement
this as an explicit circular-shape assumption, not a valid general theorem.

Differences: old datasets are periocular crops, with prior FaceMesh0/16 on the
priority crop benchmark. Use retained CNN pupil as coarse seed, not FaceMesh
iris or human GT. Fixed64x64 input-pixel square window mapped to canonical
source crop (before paper trim). Keep reflex/visibility/crop/CNN weights unchanged.
No human labels, bboxes, iris scale or diagnostic classes enter refinement.
Reflex200/250 threshold and nearest-iris-axis selection not adopted: acquisition
and multiple reflections vary; current reflex is stronger than pupil.

Fixed engineering gates beyond paper: seed window entirely inside crop,
reject largest contour touching trimmed ROI border; area>=4 input pixels squared,
circularity>=0.5, input-space bbox aspect[0.5,2], finite/ordered valid correction,
corrected extrema inside ROI, proposed pupil shift<=8 inputpixels. Require both
CNN points visible/in crop. Reject -> original CNN pupil. No threshold search,
no GT-guided contour choice, no switching gates after results. Preserve zeros.
These gates are not calibrated quality acceptance; outputs remain human review.

Primary: retained192 + corrected proposal versus retained192 original argmax.
Secondary uncorrected min-circle to isolate correction. No training/model update.
Evaluate fixed23 development validation,42 GT-paired eyes/29 scale-valid eyes,
keep failed proposals through CNN fallback. No test/fullface12 evaluation.
Report paired pupil/reflex/vector errors,84 paired/4 unpaired centers, source
subgroups, accepted/rejected counts and per-eye deltas. No successes-only accuracy.

Bootstrap10000 seed31415 using all23 subject clusters and normalized-eye
delta sums/counts. No improvement if delta>=0 or95% CI contains0; negative delta
with upperCI<0 is exploratory gain only, no promotion. Repeatedly viewed
validation, not independent. No degree/prism conversion/diagnosis or classifier
change. Paper's88 patients/90-91% correctly detected eyes are not comparable
to this localization benchmark and are not our expected accuracy.
Freeze protocol/script/PDF/model/data/scales hash before predictions; verify
protected sources/annotations/checkpoints/reports before/after. Run meaningful
phantom tests for geometry/coordinates/rejection. Source images not edited.
