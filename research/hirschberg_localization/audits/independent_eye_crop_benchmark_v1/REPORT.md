# Independent crop benchmark v1

Green: human reference; cyan: Haar; orange: FaceMesh. Original source pixels, no GT centers drawn.

| Policy | Proposals / eyes | Mean IoU* | Mean reference coverage* | Visible centers contained / eligible |
|---|---|---|---|---|
| half_crop | 16/16 | 0.212 | 1.000 | 16/16 |
| haar_eye | 10/16 | 0.288 | 0.773 | 9/16 |
| mediapipe_contour | 0/16 | N/A | N/A | 0/16 |

*Overlap means are conditional on available proposals; failures remain in coverage denominator. Center containment counts failed proposals as failures.

## Failure counts

{
  "half_crop": {
    "detected": 16
  },
  "haar_eye": {
    "not_detected": 6,
    "detected": 10
  },
  "mediapipe_contour": {
    "not_detected": 16
  }
}

## Limits

Error-selected pilot; not representative coverage or clinical performance.
Human bbox reference not fully anatomy-verified; jan OS has visual concern.
No CNN accuracy evaluated; policies not tuned or promoted.

No training, no default crop change, no test use. Do not replace half-crop on these results alone. Detector failure and missing eye context must be resolved before a full consistent crop experiment.

Protected files unchanged: 1020. Details: per_eye.json, proposals.json, summary.json, overlays/.
