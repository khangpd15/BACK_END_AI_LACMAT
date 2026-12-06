# Hirschberg four-class clinical screening pilot protocol

**Protocol ID:** `HIRSCHBERG-CLIN-PILOT-4C-v1`  
**Status:** Draft for ophthalmologist/orthoptist and ethics review; not an approved clinical protocol.  
**Intended use:** Research pilot to evaluate whether a standardized frontal photograph contains a signal that can help prioritize a person for professional strabismus assessment. It does not diagnose, rule out, or treat strabismus.

## 1. Scope and target classes

The model target is exactly these four mutually exclusive, clinician-assigned classes:

| Label | Visit-level definition for this dataset |
|---|---|
| `esotropia` | A clinician confirms manifest inward ocular deviation on examination. Record which eye, direction, and whether it is constant/intermittent separately; do not derive this label from the photograph or AI output. |
| `exotropia` | A clinician confirms manifest outward ocular deviation on examination. Record which eye, direction, and whether it is constant/intermittent separately; do not derive this label from the photograph or AI output. |
| `pseudostrabismus` | The appearance suggests misalignment, but clinician examination finds no true manifest strabismus and attributes the appearance to facial/eyelid anatomy or another non-strabismic appearance. |
| `normal` | Clinician examination finds no manifest strabismus and no clinically apparent pseudostrabismus in the defined target population. |

`pseudostrabismus` is a clinical comparison class, not a synonym for normal and not a conclusion that can be assigned from facial appearance alone. If true esotropia/exotropia is present alongside pseudo-appearing anatomy, assign the confirmed true strabismus class and retain the anatomy as a separate covariate. If examination finds vertical, paralytic, restrictive, mixed, or other out-of-scope misalignment, or the clinician cannot distinguish the four classes, set `target_eligibility=out_of_scope_or_indeterminate` and leave `target_label` null. Do not force it into one of the four classes.

Image evaluability is a separate field from diagnosis. An image may be `not_evaluable` due to blur, occlusion, missing eye, failed fixation, absent/ambiguous reflex, or capture/protocol failure while its visit-level clinical label remains known. Exclude non-evaluable images from image-model supervised training; retain them for quality-gate and failure-rate analysis. Never map an unevaluable image to `normal`.

## 2. Intended-use statement and output

For this pilot, the intended use is **screening / referral support only**, not diagnosis. The user-facing result may show a percentage-style screening score together with one of these plain-language messages:

- `review_recommended`: “Ảnh có dấu hiệu cần được chuyên gia kiểm tra thêm. Bạn nên đến cơ sở y tế để thăm khám.”
- `no_signal_detected`: “Ảnh này chưa phát hiện dấu hiệu bất thường rõ ràng. Kết quả sàng lọc không loại trừ lác hoặc bệnh mắt; hãy đi khám nếu có triệu chứng hoặc lo ngại.”
- `inconclusive`: “Ảnh chưa đủ điều kiện để sàng lọc đáng tin cậy. Bạn nên chụp lại theo hướng dẫn hoặc đến cơ sở y tế để được kiểm tra.”

Do not say “you have strabismus,” give treatment advice, or present an autonomous diagnosis. A displayed percentage must be named according to what it actually measures. Until calibrated and validated on an appropriate, independent clinical cohort, call it a **model screening score** or **screening signal score**, not “probability of having strabismus” or “clinical risk.” Do not imply that, for example, 80% means an 80% chance of disease. Show the referral message and limitations alongside the score, not behind a tooltip. `no_signal_detected` is not a clean bill of health and does not rule out intermittent deviation or other ocular disease; it does not replace routine care. A positive or inconclusive result recommends professional assessment without asserting a diagnosis.

The research label task remains four-class (`esotropia`, `exotropia`, `pseudostrabismus`, `normal`). The user-facing screening policy is a separately specified mapping: positive if the locked model flags either true eso or exo; negative only for an evaluable image predicted as pseudo or normal; otherwise inconclusive. The exact score definition, calibration method, operating threshold, and UI wording must be frozen and clinically reviewed before prospective use. Keep four-class results visible in research reports so errors between pseudo and normal cannot be hidden by binary aggregation.

## 3. Clinical reference standard and blinding

The reference label belongs to a **participant-visit**, not an image filename. It must be entered by a qualified ophthalmologist/strabismus clinician, or by an orthoptist under the study's clinician-approved process, from an in-person clinical examination and recorded test results. Existing folder names, crowd labels, image appearance, geometry features, and model predictions are not clinical ground truth.

At the same visit, record when clinically performed:

- cover-uncover results for right and left eye at distance and near;
- alternate cover test findings and fixation target/distance;
- prism alternate cover test magnitude and direction, in prism diopters, if measured;
- ocular motility/primary-position notes relevant to whether the four-class scope applies;
- whether the deviation is manifest/intermittent and which eye is affected;
- clinician's final visit-level class, confidence (`certain`, `probable`, `indeterminate`), and reason.

Do not require a prism measurement when it is not clinically indicated or obtained; store `not_performed` rather than inventing a value. If the cover test and clinician impression conflict, mark adjudication required. A second qualified reviewer should independently review disagreements while blinded to AI output; save both original assessments and the adjudicated outcome. Do not use an AI-generated or Hirschberg-derived label to settle a clinical disagreement.

Clinical exam output should be documented before reviewers see AI predictions. Image localization labels (pupil/reflex centers, visibility, iris scale, crop corrections) remain a separate annotation stream and do not determine the clinical diagnosis.

## 4. Standardized image capture

Use one locked capture protocol version for the pilot. The following are proposed engineering controls and must be approved by the participating clinician before collection:

1. Seat/position the participant facing the camera, head upright and primary gaze straight to a small fixation target aligned with the camera lens. Record fixation success and any deviation from primary gaze.
2. Use the same camera model, selected lens, image mode, and flash/light position within a collection batch. Prefer a documented coaxial or near-coaxial light source to make the corneal reflex reproducible; record whether it fired and whether each reflex is visible. Do not assume a flash reflection is the corneal reflex without review.
3. Select one working distance within the project's stated 33–50 cm range before the pilot; keep it fixed for that protocol version and record the actual distance. A change of distance, camera, lens, flash geometry, or capture app creates a new protocol stratum/version.
4. Preserve the highest-resolution original image. Do not upscale and treat it as native resolution. Store original dimensions, orientation, crop/resize/flip transform, camera/lens, lighting, distance, and capture-protocol version. Never overwrite the original when making eye crops.
5. At the same visit, capture one prespecified primary image for the main analysis. If repeat images are taken, record sequence/reason and keep every image from one participant in the same data split.
6. Record image-evaluability separately: `evaluable`, `not_evaluable`, or `pending_review`, with one or more reason codes. Suggested codes: `blur`, `eye_occluded`, `eye_closed`, `face_or_eye_crop_missing`, `fixation_not_confirmed`, `reflex_not_visible`, `glare`, `head_pose`, `wrong_distance`, `wrong_capture_setup`, `other`.

Do not reject a clinically valid participant from the dataset just because the image is difficult. Preserve failures for quality and subgroup analysis; exclude only the affected image from supervised image classification when its evaluability review says so.

## 5. Identity, privacy, and data linkage

Use random pseudonymous `participant_id`, `visit_id`, and `image_id`; no name, phone number, address, medical-record number, or face-identifying metadata in the manifest. Keep any re-identification key outside this research workspace under the institution's approved access controls. Record consent/authorization and permitted research use before image inclusion. Withdrawn records must be handled under the approved retention/deletion procedure.

The image record references the visit-level clinical assessment using `visit_id`. Multiple images, visits, crops, augmentations, and derived features from one participant must never cross train/validation/test. Split at participant level before generating any derivative data. Keep the final test set locked until the model/pipeline and decision policy are frozen.

## 6. Annotation and adjudication workflow

1. Assign pseudonymous IDs and verify consent, image hash, and source rights.
2. Clinician records visit-level exam/reference fields without viewing model output.
3. Separate trained image annotator (or clinician) records image-evaluability and localization annotations; they do not infer the clinical class from the image.
4. A second reviewer adjudicates ambiguous class/evaluability disagreements; retain both original votes and final decision.
5. A dataset steward checks required fields, participant grouping, image hashes, and split isolation. Existing class-folder or filename labels remain `unverified_source_label` until independently confirmed.
6. Freeze a versioned manifest and its SHA256 before any model training or evaluation. Any correction creates a new manifest version and change log; never silently overwrite the old record.

The JSON Schema is the canonical nested record (`capture`, `image_evaluability`, `clinical_reference`). The CSV template is its one-image-per-row flattened entry form: columns prefixed `cover_uncover_distance_` and `cover_uncover_near_` map to the corresponding test records; `pact_` columns map to `prism_alternate_cover`; all `participant_id` rows share `split_group_id`. Keep visit-level clinical fields identical across all images linked to that visit. Do not assign a train/validation/test split before participant IDs are resolved.

## 7. Dataset split and evaluation plan

The participant is the indivisible unit. All visits and images from that participant remain in exactly one split. Use a development set for model selection, a separate calibration set for screening-threshold selection, and a locked test set for one final evaluation. If volume permits, reserve an external clinic/device cohort for generalization assessment. Do not select thresholds or models from the final test set.

Pre-register the intended population, inclusion/exclusion criteria, capture protocol, sample-size rationale, primary metric, threshold-selection rule, subgroup analyses, and handling of indeterminate cases before collection. Do not invent a fixed sample count as proof of adequacy; determine sample size from the desired confidence-interval precision for class-specific sensitivity and specificity, expected prevalence, and expected non-evaluable rate with a statistician/clinician.

Report at minimum:

- four-class confusion matrix and per-class recall/sensitivity;
- one-vs-rest specificity, PPV, NPV, and confidence intervals, with prevalence stated;
- primary binary screen: `esotropia|exotropia` versus `pseudostrabismus|normal`, reporting sensitivity and specificity with confidence intervals;
- pseudo-to-esotropia false-positive rate and eso/exo-to-pseudo false-negative rates separately;
- macro-F1 and balanced accuracy as secondary summaries;
- calibration only if probabilities are intended to be interpreted, with calibration data kept separate from test;
- evaluable coverage, inconclusive rate, capture-failure rate, and performance conditional on image quality;
- participant-level confidence intervals and subgroup results where sample sizes support interpretation (age range, camera/lens, capture condition, site, and other approved characteristics).

Report counts per participant as well as per image. Use a participant-cluster bootstrap or other prespecified clustered method for confidence intervals when participants contribute multiple visits/images. A frame-level random split or frame-level bootstrap is not acceptable.

The detailed pre-registration fields, internal/external split roles, prospective silent-mode workflow, endpoints, regulatory workstream, and current readiness gate are in [`clinical_validation_split_and_prospective_plan_v1.md`](clinical_validation_split_and_prospective_plan_v1.md). Do not activate recruitment or claim a locked test until that plan's required clinical/statistical approvals and thresholds are completed.

## 8. Current project status and stop conditions

This protocol defines data collection and annotation; it does not relabel the existing dataset, start training, change Hirschberg geometry, or make the current model diagnostic. Existing labels based only on folders/previous image review cannot be promoted to clinical labels without the reference-standard review described above. The experimental HSV refinement currently has 0/46 accepted proposals; prior localization metrics came from CNN fallback on repeatedly viewed development validation. Neither result is evidence of four-class clinical performance.

Do not train a four-class classifier until all training records have eligible, clinician-confirmed participant-visit labels and participant-level split assignments, label/consent provenance is documented, and class coverage is reviewed. Do not claim screening performance until the locked test evaluation is complete; do not claim clinical diagnostic use based on this pilot protocol alone. Obtain institutional ethics/privacy and local regulatory review before prospective clinical data collection or patient-facing use.

## 9. References and clinical interpretation

- AAO EyeWiki, *Cover Tests*: cover testing is described as the objective reference method for presence/type/magnitude of ocular misalignment; prism alternate cover test quantifies the deviation. <https://eyewiki.aao.org/Cover_Tests>
- AAPOS, *Strabismus Measurements*: light-reflex, cover, and prism methods are distinct clinical measurements; facial appearance can mimic crossing. <https://www.aapos.org/glossary/strabismus-measurements>
- AAPOS, *Pseudostrabismus*: apparent crossing can occur without true strabismus, and clinical examination is needed to distinguish them. <https://engage.aapos.org/glossary/pseudostrabismus>

This protocol is a research draft, not a substitute for clinician judgment, local ethics approval, or regulatory advice.
