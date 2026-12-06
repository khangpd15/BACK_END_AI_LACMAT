# TRAIN-only diagnosis: frozen HSV/min-circle pupil failure

Phase1 ran all268 training eyes with labels unavailable; the inference-only diagnostics and mask PNGs were frozen before phase2 opened train GT. GT did not set crops, CNN seeds, ROIs, masks or contour selection.

## Per-branch coverage

| Mode | Accepted | Rejected | Contours | Contours rejected by gate |
|---|---:|---:|---:|---:|
| uncorrected | 10 | 258 | 228 | 218 |
| corrected | 10 | 258 | 228 | 218 |

Primary TRAIN-only finding: the corrected branch accepted 10/268 eyes (3.7%). The dominant frozen failure was contour touching the ROI edge (120/268; 44.8%), followed by shape/area rejection (96/268; 35.8%). Across visible GT-paired raw contours, center error was median 4.61 px (n=227); for gate-rejected visible contours, median was 5.06 px (n=217). These error summaries are descriptive and were not used for manual cause labels or threshold decisions.

Frozen primary corrected branch rejection reasons: {"contour_touches_ROI_border": 120, "no_contour": 17, "shape_or_area_gate": 96, "seed_window_outside_crop": 21, "shift_exceeds8inputpx": 2, "accepted": 10, "cnn_not_visible_or_out_of_crop": 2}

## Source, eye, image type, class and pupil visibility

{
  "uncorrected": {
    "by_source": {
      "harschberg_data_detect": {
        "eyes": 132,
        "accepted": 0,
        "rejected": 132,
        "contour_exists": 100,
        "reasons": {
          "contour_touches_ROI_border": 67,
          "no_contour": 16,
          "shape_or_area_gate": 32,
          "seed_window_outside_crop": 16,
          "shift_exceeds8inputpx": 1
        }
      },
      "dataset_by_pedseye_manifest": {
        "eyes": 86,
        "accepted": 8,
        "rejected": 78,
        "contour_exists": 86,
        "reasons": {
          "contour_touches_ROI_border": 35,
          "accepted": 8,
          "shape_or_area_gate": 43
        }
      },
      "processed": {
        "eyes": 50,
        "accepted": 2,
        "rejected": 48,
        "contour_exists": 42,
        "reasons": {
          "shape_or_area_gate": 21,
          "contour_touches_ROI_border": 18,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1,
          "accepted": 2
        }
      }
    },
    "by_eye": {
      "od": {
        "eyes": 134,
        "accepted": 4,
        "rejected": 130,
        "contour_exists": 110,
        "reasons": {
          "contour_touches_ROI_border": 56,
          "no_contour": 9,
          "shape_or_area_gate": 49,
          "seed_window_outside_crop": 14,
          "accepted": 4,
          "cnn_not_visible_or_out_of_crop": 1,
          "shift_exceeds8inputpx": 1
        }
      },
      "os": {
        "eyes": 134,
        "accepted": 6,
        "rejected": 128,
        "contour_exists": 118,
        "reasons": {
          "contour_touches_ROI_border": 64,
          "no_contour": 8,
          "shape_or_area_gate": 47,
          "seed_window_outside_crop": 7,
          "shift_exceeds8inputpx": 1,
          "accepted": 6,
          "cnn_not_visible_or_out_of_crop": 1
        }
      }
    },
    "by_image_type": {
      "low_resolution_square": {
        "eyes": 132,
        "accepted": 0,
        "rejected": 132,
        "contour_exists": 100,
        "reasons": {
          "contour_touches_ROI_border": 67,
          "no_contour": 16,
          "shape_or_area_gate": 32,
          "seed_window_outside_crop": 16,
          "shift_exceeds8inputpx": 1
        }
      },
      "landscape_crop": {
        "eyes": 136,
        "accepted": 10,
        "rejected": 126,
        "contour_exists": 128,
        "reasons": {
          "contour_touches_ROI_border": 53,
          "accepted": 10,
          "shape_or_area_gate": 64,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1
        }
      }
    },
    "by_class": {
      "esotropia": {
        "eyes": 68,
        "accepted": 5,
        "rejected": 63,
        "contour_exists": 62,
        "reasons": {
          "contour_touches_ROI_border": 37,
          "no_contour": 5,
          "shape_or_area_gate": 20,
          "seed_window_outside_crop": 1,
          "accepted": 5
        }
      },
      "exotropia": {
        "eyes": 64,
        "accepted": 0,
        "rejected": 64,
        "contour_exists": 47,
        "reasons": {
          "shape_or_area_gate": 23,
          "contour_touches_ROI_border": 24,
          "seed_window_outside_crop": 12,
          "no_contour": 5
        }
      },
      "normal": {
        "eyes": 86,
        "accepted": 3,
        "rejected": 83,
        "contour_exists": 77,
        "reasons": {
          "seed_window_outside_crop": 3,
          "contour_touches_ROI_border": 41,
          "shape_or_area_gate": 32,
          "no_contour": 6,
          "shift_exceeds8inputpx": 1,
          "accepted": 3
        }
      },
      "cropped": {
        "eyes": 50,
        "accepted": 2,
        "rejected": 48,
        "contour_exists": 42,
        "reasons": {
          "shape_or_area_gate": 21,
          "contour_touches_ROI_border": 18,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1,
          "accepted": 2
        }
      }
    },
    "by_pupil_visibility": {
      "visible": {
        "eyes": 266,
        "accepted": 10,
        "rejected": 256,
        "contour_exists": 227,
        "reasons": {
          "contour_touches_ROI_border": 120,
          "no_contour": 17,
          "shape_or_area_gate": 96,
          "seed_window_outside_crop": 20,
          "accepted": 10,
          "cnn_not_visible_or_out_of_crop": 2,
          "shift_exceeds8inputpx": 1
        }
      },
      "not_visible": {
        "eyes": 2,
        "accepted": 0,
        "rejected": 2,
        "contour_exists": 1,
        "reasons": {
          "seed_window_outside_crop": 1,
          "shift_exceeds8inputpx": 1
        }
      }
    }
  },
  "corrected": {
    "by_source": {
      "harschberg_data_detect": {
        "eyes": 132,
        "accepted": 0,
        "rejected": 132,
        "contour_exists": 100,
        "reasons": {
          "contour_touches_ROI_border": 67,
          "no_contour": 16,
          "shape_or_area_gate": 32,
          "seed_window_outside_crop": 16,
          "shift_exceeds8inputpx": 1
        }
      },
      "dataset_by_pedseye_manifest": {
        "eyes": 86,
        "accepted": 8,
        "rejected": 78,
        "contour_exists": 86,
        "reasons": {
          "contour_touches_ROI_border": 35,
          "accepted": 8,
          "shape_or_area_gate": 43
        }
      },
      "processed": {
        "eyes": 50,
        "accepted": 2,
        "rejected": 48,
        "contour_exists": 42,
        "reasons": {
          "shape_or_area_gate": 21,
          "contour_touches_ROI_border": 18,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1,
          "accepted": 2
        }
      }
    },
    "by_eye": {
      "od": {
        "eyes": 134,
        "accepted": 4,
        "rejected": 130,
        "contour_exists": 110,
        "reasons": {
          "contour_touches_ROI_border": 56,
          "no_contour": 9,
          "shape_or_area_gate": 49,
          "seed_window_outside_crop": 14,
          "accepted": 4,
          "cnn_not_visible_or_out_of_crop": 1,
          "shift_exceeds8inputpx": 1
        }
      },
      "os": {
        "eyes": 134,
        "accepted": 6,
        "rejected": 128,
        "contour_exists": 118,
        "reasons": {
          "contour_touches_ROI_border": 64,
          "no_contour": 8,
          "shape_or_area_gate": 47,
          "seed_window_outside_crop": 7,
          "shift_exceeds8inputpx": 1,
          "accepted": 6,
          "cnn_not_visible_or_out_of_crop": 1
        }
      }
    },
    "by_image_type": {
      "low_resolution_square": {
        "eyes": 132,
        "accepted": 0,
        "rejected": 132,
        "contour_exists": 100,
        "reasons": {
          "contour_touches_ROI_border": 67,
          "no_contour": 16,
          "shape_or_area_gate": 32,
          "seed_window_outside_crop": 16,
          "shift_exceeds8inputpx": 1
        }
      },
      "landscape_crop": {
        "eyes": 136,
        "accepted": 10,
        "rejected": 126,
        "contour_exists": 128,
        "reasons": {
          "contour_touches_ROI_border": 53,
          "accepted": 10,
          "shape_or_area_gate": 64,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1
        }
      }
    },
    "by_class": {
      "esotropia": {
        "eyes": 68,
        "accepted": 5,
        "rejected": 63,
        "contour_exists": 62,
        "reasons": {
          "contour_touches_ROI_border": 37,
          "no_contour": 5,
          "shape_or_area_gate": 20,
          "seed_window_outside_crop": 1,
          "accepted": 5
        }
      },
      "exotropia": {
        "eyes": 64,
        "accepted": 0,
        "rejected": 64,
        "contour_exists": 47,
        "reasons": {
          "shape_or_area_gate": 23,
          "contour_touches_ROI_border": 24,
          "seed_window_outside_crop": 12,
          "no_contour": 5
        }
      },
      "normal": {
        "eyes": 86,
        "accepted": 3,
        "rejected": 83,
        "contour_exists": 77,
        "reasons": {
          "seed_window_outside_crop": 3,
          "contour_touches_ROI_border": 41,
          "shape_or_area_gate": 32,
          "no_contour": 6,
          "shift_exceeds8inputpx": 1,
          "accepted": 3
        }
      },
      "cropped": {
        "eyes": 50,
        "accepted": 2,
        "rejected": 48,
        "contour_exists": 42,
        "reasons": {
          "shape_or_area_gate": 21,
          "contour_touches_ROI_border": 18,
          "cnn_not_visible_or_out_of_crop": 2,
          "seed_window_outside_crop": 5,
          "shift_exceeds8inputpx": 1,
          "no_contour": 1,
          "accepted": 2
        }
      }
    },
    "by_pupil_visibility": {
      "visible": {
        "eyes": 266,
        "accepted": 10,
        "rejected": 256,
        "contour_exists": 227,
        "reasons": {
          "contour_touches_ROI_border": 120,
          "no_contour": 17,
          "shape_or_area_gate": 96,
          "seed_window_outside_crop": 20,
          "accepted": 10,
          "cnn_not_visible_or_out_of_crop": 2,
          "shift_exceeds8inputpx": 1
        }
      },
      "not_visible": {
        "eyes": 2,
        "accepted": 0,
        "rejected": 2,
        "contour_exists": 1,
        "reasons": {
          "seed_window_outside_crop": 1,
          "shift_exceeds8inputpx": 1
        }
      }
    }
  }
}

## Raw contour center errors

{
  "uncorrected": {
    "all_contour_center_error_px": {
      "count": 227,
      "mean": 6.855821757689019,
      "median": 4.6097722286464435,
      "p90": 15.947839979131981
    },
    "all_contour_center_error_over_iris": {
      "count": 105,
      "mean": 0.15901016322626066,
      "median": 0.09467193812378667,
      "p90": 0.39719957469245865
    },
    "rejected_contour_center_error_px": {
      "count": 217,
      "mean": 7.081938405981289,
      "median": 5.05940707988595,
      "p90": 16.194134740701646
    },
    "rejected_contour_center_error_over_iris": {
      "count": 96,
      "mean": 0.1704783646633498,
      "median": 0.1080937944049831,
      "p90": 0.4247192825257689
    }
  },
  "corrected": {
    "all_contour_center_error_px": {
      "count": 227,
      "mean": 6.855821757689019,
      "median": 4.6097722286464435,
      "p90": 15.947839979131981
    },
    "all_contour_center_error_over_iris": {
      "count": 105,
      "mean": 0.15901016322626066,
      "median": 0.09467193812378667,
      "p90": 0.39719957469245865
    },
    "rejected_contour_center_error_px": {
      "count": 217,
      "mean": 7.081938405981289,
      "median": 5.05940707988595,
      "p90": 16.194134740701646
    },
    "rejected_contour_center_error_over_iris": {
      "count": 96,
      "mean": 0.1704783646633498,
      "median": 0.1080937944049831,
      "p90": 0.4247192825257689
    }
  }
}

These are minEnclosingCircle centers on the selected HSV contour, including gated-out contours. Error is computed only after inference using finalized human pupil label; normalized error uses train-only valid iris endpoints. Fallbacks are not counted as HSV contour proposals.

## Manual cause sample

{
  "contour_touches_ROI_border": {
    "population": 120,
    "selected": 30,
    "method": "random30",
    "seed": 31415
  },
  "shape_or_area_gate": {
    "population": 96,
    "selected": 30,
    "method": "random30",
    "seed": 31415
  }
}
60 selected cause cases. cause_review panels exclude GT, source class, and CNN error. One cause label per eye; uncertain is used when the image evidence is insufficient. Cause labels are stored in cause_labels.json with notes, sample membership and seed.

Cause labels: ROI_too_tight, mask_merges_iris_or_lid_or_skin, pupil_dark_same_as_iris, reflex_breaks_contour, seed_offset_wrong, source_aspect_distortion, pupil_not_visible_or_occluded, capture_condition_different, other, uncertain. Labels below are a single-reviewer visual assessment of the blinded cause panels; percentages describe the fixed sample only.

| Nguyên nhân chính | Số mẫu | Tỷ lệ trong 60 mẫu |
|---|---:|---:|
| ROI_too_tight | 30 | 50.0% |
| uncertain | 11 | 18.3% |
| mask_merges_iris_or_lid_or_skin | 7 | 11.7% |
| reflex_breaks_contour | 7 | 11.7% |
| capture_condition_different | 3 | 5.0% |
| pupil_dark_same_as_iris | 2 | 3.3% |

## Ordered follow-up hypotheses (not applied)

1. **The frozen 64×64 seed window/trimmed ROI is too tight for many train crops.** Evidence: 120/268 selected contours touch the ROI edge; another 21/268 seed windows fall outside the crop; all 30 sampled border failures were visually labeled `ROI_too_tight`. Low-cost check: quantify pupil-to-ROI margin on TRAIN only and review source crop geometry, without changing any gate.
2. **The fixed HSV mask does not isolate a compact pupil consistently.** Evidence: 96/268 fail shape/area; among the 30 sampled shape failures, 7 show mask spread across iris/adjacent structures, 2 show pupil–iris contrast ambiguity, and 11 remain uncertain. Low-to-medium cost check: blinded per-image mask review stratified by source and capture appearance; do not tune thresholds on these results.
3. **Performance may depend on image/crop source domain.** Evidence: the square low-resolution group has 0/132 accepted versus 10/136 in landscape crops; source and image type are confounded, so this is descriptive only. Low-cost check: inspect source/crop provenance and resolution groups separately within TRAIN.
4. **Reflex highlights may fragment dark contours.** Evidence: 7/30 sampled shape failures were visually labeled `reflex_breaks_contour`. Medium-cost check: annotate reflex placement/overlap on a fixed TRAIN sample and assess whether fragmentation is reproducible.
5. **CNN seed coverage is independently limiting.** Evidence: 21 seed windows exceed crop bounds and 2 eyes fail the frozen visible/in-crop requirement. Low-cost check: tabulate seed-to-crop margins and visibility by source on TRAIN, without changing the seed rule.

No hypothesis was tested by changing the algorithm or gates.

## Limitations

Diagnosis is on TRAIN only and assigned by one reviewer. Sampling of failures is fixed; it does not estimate population-wide cause rates when a group exceeds30. Mask/contour evidence can suggest a cause but cannot prove causality. Contour GT errors are post-run descriptive, not used to tune frozen thresholds.

Protected hashes are checked as opaque bytes; held-out/fullface source image files are excluded from hash reads to honor the no-read split constraint. Exact protected inventory and exclusions are in config.json; 134 training images and all checkpoint/code/report artifacts are covered.

Protected SHA changes: 0. No train/test/validation/fullface data were modified. Gates were not changed.
