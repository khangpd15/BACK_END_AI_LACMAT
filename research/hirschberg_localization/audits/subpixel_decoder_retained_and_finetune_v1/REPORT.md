# Subpixel decoder pilot + attribution

| Model / decode | Center px | Pupil paired px | Reflex paired px | Vector px | Vector / iris |
|---|---|---|---|---|---|
| retained192_argmax | 3.6471 | 3.6763 | 2.2052 | 4.0275 | 0.1531 |
| retained192_quadratic_subpixel | 3.5656 | 3.6208 | 2.1094 | 3.8963 | 0.1534 |
| finetune192_argmax | 3.3369 | 3.9937 | 1.8812 | 4.2387 | 0.1588 |
| finetune192_quadratic_subpixel | 3.3060 | 3.9677 | 1.8210 | 4.3000 | 0.1659 |
| finetune256_argmax | 4.0237 | 4.3389 | 2.2512 | 5.1111 | 0.1852 |
| finetune256_quadratic_subpixel | 3.9670 | 4.2923 | 2.1845 | 5.0208 | 0.1848 |

Primary: retained192 quadratic_subpixel minus argmax. Same23 validation subjects, 42 paired eyes, 29 normalized eyes. No train/threshold search/fullface12/test use.

{
  "mean_delta_norm": 0.0003209383513531834,
  "bootstrap95": [
    -0.008573877358850733,
    0.009216818724452881
  ],
  "subjects": 23,
  "normalized_eyes": 29,
  "vector_px_improved_eyes": 23
}

## MSE decomposition

{
  "retained192_argmax": {
    "pupil_mse": 18.88193394275104,
    "reflex_mse": 7.824925947282219,
    "error_dot": 0.9675789806669366,
    "vector_mse": 24.77170192869939
  },
  "finetune192_argmax": {
    "pupil_mse": 30.21707165472397,
    "reflex_mse": 5.719377523437508,
    "error_dot": 2.2419060774325055,
    "vector_mse": 31.45263702329647
  },
  "finetune256_argmax": {
    "pupil_mse": 32.12762758587552,
    "reflex_mse": 8.294157471020917,
    "error_dot": 0.5511409919911697,
    "vector_mse": 39.3195030729141
  }
}

MSE_vector=MSE_pupil+MSE_reflex-2*error_dot. Larger center errors or reduced common-mode cancellation can increase vector error. Decomposition is descriptive, not proof of a physical cause.

Parabola phantom recovery does not prove CNN heatmaps are quadratic or optics calibrated. Repeatedly viewed validation, one retained checkpoint; no promotion. Runtime decoder and classifier remain bound to original argmax. Do not feed experimental coordinates to the frozen classifier.

Argmax reproduced all3 historical/final reports to1e-8. 1142 protected files unchanged. Details: points.json, paired_eyes.json and retained_decoder_deltas.json.
