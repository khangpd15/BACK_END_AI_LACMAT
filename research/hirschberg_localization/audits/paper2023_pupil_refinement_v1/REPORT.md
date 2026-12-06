# Paper2023 pupil refinement — fixed pilot

| Mode | Pupil paired px | Reflex px | Vector px | Vector/iris | Paired centers | Unpaired centers |
|---|---|---|---|---|---|---|
| original | 3.676274 | 2.205184 | 4.027541 | 0.153111 | 2.940729 | 18.480153 |
| uncorrected | 3.676274 | 2.205184 | 4.027541 | 0.153111 | 2.940729 | 18.480153 |
| corrected | 3.676274 | 2.205184 | 4.027541 | 0.153111 | 2.940729 | 18.480153 |

{
  "subjects": 23,
  "normalized_eyes": 29,
  "mean_delta": 0.0,
  "bootstrap95": [
    0.0,
    0.0
  ],
  "raw_vector_improved_eyes": 0,
  "zero_denominator_resamples": 0
}

Decision: no_improvement_point_estimate_worse_or_equal. No promotion. Primary corrected vs original. CI contains0 => no demonstrated gain; positive point estimate => no improvement. Not proof image-processing ideas useless.

Hybrid adaptation of pp5-7, not exact replication: CNN seed ROI replaces FaceMesh iris; fixed gates reject uncertain contours; reflex/visibility/CNN weights unchanged. No human GT or iris radius enters refinement. Scale is evaluation only. Not degree/prism calibration.

All42 paired eyes kept including fallbacks. No successes-only accuracy.46 proposal attempts per mode, diagnostics with rejection reasons in proposal_diagnostics.json. Source subgroup results in completion.json.

Paper uses88 strabismic patients and detection-success assessment, not comparable classifier accuracy or our pixel/normalized-error metric. Repeatedly viewed development validation, no clinical claim, no test/fullface12.

Source: supplied Karaaslan2023 PDF, DOI10.1016/j.pdpdt.2023.103805. Paper/protocol/model/code/data hashes in config.json; protected-before/after includes previous snapshots/models/reports.
