# Superseded diagnostic run

Do not use this directory as the final report. The original TRAIN-only inference results are byte-identical to `../train_paper_pupil_failure_diagnosis_v2`, but the first runner deserialized the whole TRAIN cache while selecting metadata. The v2 runner uses a metadata-only parser before any GT values are decoded and is the authoritative output. No validation, test, or fullface12 images were used.
