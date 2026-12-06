# Fullface12 CNN reference evaluation

Frozen retained CNN; 12 new people reserved evaluation-only. No training or default crop change.

| Input adapter | Point error / iris radius | Vector error / iris radius | Visible pairs |
|---|---|---|---|
| detector_bilateral_half | 0.2045 | 0.3740 | 20/24 |
| detector_per_eye | 0.1029 | 0.1665 | 24/24 |

Both adapters use original FaceMesh proposals, never human bbox/ROI or GT centers. Bilateral control first forms an independent periocular ROI; raw full-face halves violate the original CNN input context and are not used.

{
  "metric": "mean per-subject vector_error_over_iris_radius",
  "direction": "per_eye minus bilateral_half; negative favors per_eye",
  "subjects": 12,
  "mean_delta": -0.20742804592141417,
  "bootstrap_95_interval": [
    -0.49758762152667807,
    0.03019971324999269
  ],
  "per_subject": [
    {
      "subject_id": "fullface12_buu",
      "delta": 0.02124268933729792
    },
    {
      "subject_id": "fullface12_duy",
      "delta": -1.2711018673241483
    },
    {
      "subject_id": "fullface12_han",
      "delta": -1.1162948466131002
    },
    {
      "subject_id": "fullface12_jacn",
      "delta": 0.016417659608343016
    },
    {
      "subject_id": "fullface12_khang",
      "delta": 0.003058980446136117
    },
    {
      "subject_id": "fullface12_ngan",
      "delta": 0.0543414051196741
    },
    {
      "subject_id": "fullface12_ngoc",
      "delta": 0.07302505129640213
    },
    {
      "subject_id": "fullface12_phuong",
      "delta": 0.021974154171326615
    },
    {
      "subject_id": "fullface12_quy",
      "delta": -0.01607931770206905
    },
    {
      "subject_id": "fullface12_thong",
      "delta": 0.0607522361899894
    },
    {
      "subject_id": "fullface12_thy",
      "delta": 0.08858863635973423
    },
    {
      "subject_id": "fullface12_truc",
      "delta": -0.42506133194655604
    }
  ]
}

Exploratory 12-subject reference, already used for annotation/detector review; not an untouched external clinical test. No policy promotion or tuning based on this comparison. Errors include peaks with failed visibility/in-crop predictions. Ground-truth iris radius is only an evaluation reference, not an inference scale.

1104 protected files unchanged. Historical train/val/test, checkpoint and classifier unchanged.
