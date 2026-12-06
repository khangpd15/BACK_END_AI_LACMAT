# Frozen local quadratic decoder pilot v1

Primary: retained eye_crop_192_v1/best.pt, argmax versus one fixed quadratic_subpixel decoder. Same frozen23 validation images, 88 visible centers, 42 visible paired eyes, 29 iris-scaled paired eyes. No train, fullface12 or historical test evaluation, classifier inference or parameter search. Validation is repeatedly viewed; results exploratory, no automatic promotion.

Decode integer maximum on each raw logit map. For each axis fit the three log-probability values (equivalently raw logits, additive normalization cancels): offset=0.5*(left-right)/(left-2*center+right). Require finite values and concave curvature < -1e-6; otherwise offset0. Clamp offset to [-0.5,0.5]. Border peaks fall back to integer argmax for both axes. No smoothing, global softargmax, threshold sweep, GT-guided peak selection or offset/resize convention changes. Invert same actual letterbox sx/sy and same canonical eye transform.

Visibility logits and inference status/in-crop rules unchanged. Reference errors include all visible GT points/pairs without filtering prediction visibility. Ground-truth iris radii only evaluation denominators; never generate decoder proposals. True zero vectors remain zero reference, angular error undefined there; do not force predicted vector zero.

Secondary diagnostic: run both decoders on the completed matched fine-tune192 and256 final checkpoints; decompose argmax P/R and vector MSE on the same42 eyes. Verify independent argmax reproduces retained and final-pilot means to1e-8. Compare subpixel-argmax with cluster bootstrap23 people, 10.000 replicates seed31415, per-cluster sum/count for valid-scale vector errors.

Analytic phantom tests check exact subpixel recovery for quadratic Gaussian logit peaks, safe border/flat fallback and bounded offsets. These only validate code, not that real CNN heatmaps are parabolic or optically calibrated. Do not overwrite runtime decoder, source images, annotation, checkpoint or classifier. Freeze protocol/code/input hashes before forward passes, save new audit artifacts.
