# Four-class Hirschberg screening: split, preregistration, and prospective validation plan

**Protocol family:** `HIRSCHBERG-CLIN-PILOT-4C-v1`  
**Status:** Draft / not activated. Requires clinical, ethics, privacy, statistical, and jurisdiction-specific regulatory review before prospective collection or patient-facing use.  
**Target labels:** `esotropia`, `exotropia`, `pseudostrabismus`, `normal`. `inconclusive` is an output/evaluability state, not a fifth diagnosis.

## 1. Current data readiness audit

The existing verified localization manifest summary records 156 participants, with 110 train / 23 validation / 23 test participants and source-label counts for esotropia, exotropia, and normal. Those are localization-review/source labels, not evidence that an ophthalmologist independently confirmed the four-class clinical reference. There is no pseudostrabismus cohort in that summary. The clinical-pilot CSV created with this protocol is still an empty header template.

**Decision:** Do not create a clinical train/validation/calibration/test assignment from the current 156 rows. Do not relabel their existing split or inspect/use the existing test images for this study. The existing test remains untouched and is not promoted to an independent clinical test set. First obtain clinician-confirmed visit labels for all four classes, consent/provenance, and verified participant linkage in a separately versioned clinical manifest. A sample is not eligible for the four-class clinical evaluation solely because its folder or previous project label says `esotropia`, `exotropia`, or `normal`.

## 2. Intended population and estimand to freeze before recruitment

Before enrolling the first participant, the principal investigator and ophthalmologist must complete and sign these protocol fields:

| Field to lock | Required decision |
|---|---|
| Target population | Age range, care setting, inclusion/exclusion criteria, manifest/intermittent cases and applicable subgroups |
| Intended user and action | Screening/referral support only; output may show a percentage-style model screening score and referral wording, never an asserted diagnosis or treatment advice |
| Primary image | One prespecified image per participant at one index visit; rules for repeats and failed captures |
| Four-class reference | Clinician/orthoptist roles, examination process, disagreement/adjudication rule |
| Primary screen | True eso/exo vs pseudo/normal; define score meaning, calibration (if interpreted probabilistically), locked threshold, and `review_recommended`, `no_signal_detected`, and `inconclusive` wording/mapping |
| Numeric acceptance limits | Minimum clinically acceptable sensitivity, specificity, maximum inconclusive rate, and any subgroup safety floor, approved by clinicians/statistician before collection |
| Sample-size rationale | Expected prevalence, desired 95% CI width per class and for the binary endpoint, anticipated non-evaluable rate, and recruitment feasibility |
| Capture conditions | Capture protocol version, exact distance, camera/lens, light/flash geometry, fixation target, and repeat policy |
| Analysis lock | Metrics, confidence-interval method, missing/indeterminate handling, subgroup list, and one-time test unblinding procedure |

No numerical performance threshold is filled in by this engineering protocol: an arbitrary developer-selected sensitivity floor would not be a defensible clinical risk decision. Until these fields are signed, the document is a design draft and no test result can be declared a pass.

## 3. Participant-level split design

Split the **participant**, never the image, visit, or crop. All sessions, photographs, crops, augmentations, and derived features for one pseudonymous participant must have one group assignment.

For a new clinical cohort, use these independent roles:

1. **Development/train:** fit localization/classification models and choose features using development data only.
2. **Calibration:** choose the referral threshold and any probability calibration after the model is frozen. It is not a final performance set.
3. **Locked internal test:** new participants from the development site(s), with clinical labels adjudicated independently. No model/threshold/feature selection after unblinding.
4. **External test:** participants recruited at a separate clinic/site and using at least one device/camera configuration not used for development. Keep site/device cohort locked and do not pool it into tuning.

Where the cohort is too small to support a separate calibration set, do not borrow the locked test. Defer a confirmatory test or use a clinically/statistically reviewed development design and collect additional participants. Repeated cross-validation is development evidence, not an external test.

The assignment manifest template is [`clinical_pilot_split_assignment_template.csv`](clinical_pilot_split_assignment_template.csv). The dataset steward fills it only after clinical labels, participant IDs, sites/devices, and consent status are verified. Resolve duplicate identities and exact/near-duplicate images before splitting. Freeze the participant-to-split map and its SHA256; only then create preprocessing, crops, or augmentation. Never split augmentations independently. Validate a completed file with:

```powershell
.\.venv312\Scripts\python.exe scripts/verify_hirschberg_clinical_split.py <completed-assignment.csv>
```

The checker validates participant isolation, clinician-confirmed four-class labels, consent, duplicate image hashes, and strict external-site/device separation; it does not assign splits or calculate model performance. An empty template is expected to fail until reviewed clinical records are entered.

### Split-integrity checks before model work

- participant IDs are non-empty pseudonymous IDs and map consistently across all visits;
- intersection of participant IDs across any two split roles is exactly empty;
- each locked test/external participant has an eligible, clinician-confirmed four-class visit label and valid consent;
- test and external source/site/device provenance is held separately from development;
- no image SHA256 duplicate crosses a split; near duplicates are reviewed before release;
- all derivative crops/features inherit the participant's split;
- the test manifest, labels, and hashes are access-controlled and hidden from model developers until the one-time analysis.

`split_reason` should state whether an assignment is `development`, `calibration`, `internal_test`, or `external_site_device_test`; `split_group_id` must be the same pseudonymous participant key for every row from that person. Do not use class-prefixed IDs that reveal the diagnosis to image annotators/model developers.

## 4. Locked endpoints and statistical analysis

### Primary screening endpoint

At the participant's prespecified index visit, the reference-positive condition is clinician-confirmed `esotropia` or `exotropia`; reference-negative is `pseudostrabismus` or `normal`. Before recruitment, lock how each model state maps to referral. For a conservative screening analysis, count both `review_recommended` **and** `inconclusive` as referral-positive; only an evaluable `no_signal_detected` result is screen-negative. This avoids making a model appear sensitive by silently dropping difficult images, while the inconclusive burden is reported separately.

Primary report: participant-level sensitivity and specificity of the referral decision with two-sided 95% confidence intervals. Report exact binomial intervals for one primary image per participant; if multiple index records per participant are analyzed, use a prespecified participant-cluster method. Also report false-negative counts separately for esotropia and exotropia, and referral rate among pseudostrabismus and normal separately.

### Required secondary results

- Four-reference-class confusion matrix with a separate `inconclusive` prediction column; never merge pseudo into normal in this table.
- Per-class recall/sensitivity, one-vs-rest specificity, PPV/NPV with prevalence and confidence intervals; distinguish prospective prevalence cohort metrics from case-control-enriched metrics.
- Pseudostrabismus predicted as esotropia, and esotropia/exotropia predicted as pseudostrabismus, reported separately.
- Evaluable coverage, no-result/inconclusive rate, capture failure rate, and results among all enrolled participants as well as evaluable images.
- Results by the predeclared site/device/camera, age bands, fixation/visibility, and other clinically justified subgroups; suppress or qualify estimates with insufficient counts.
- Calibration metrics only if probabilities will be displayed or used. Fit calibration on the calibration cohort and assess it on locked cohorts.

Report numerators and denominators; do not report percentages without counts. Confidence intervals must respect the participant as sampling unit. No post-hoc subgroup, threshold, or exclusion changes after test unblinding.

## 5. Prospective silent-mode study

### Phase 0 — approvals and operational readiness

- Obtain the institution's research ethics/IRB approval and consent/authorization process before prospective research image collection.
- Have an ophthalmologist/orthoptist approve clinical reference testing, image-capture conditions, four-class definitions, safety workflow, and handling of incidental findings.
- Complete a privacy impact/data-protection review, data-retention and withdrawal procedure, role/access controls, and incident plan.
- Lock protocol version, intended-use statement, capture setup, model/preprocessing/checkpoint hashes, output policy, and statistical analysis plan. No live model updates during enrollment.
- Determine medical-device/software status for each target jurisdiction with qualified regulatory affairs counsel and the relevant authority before clinical use, promotion, or patient-facing output.

### Phase 1 — silent prospective evaluation

Recruit consecutive or otherwise prespecified eligible participants in the intended setting to reduce cherry-picking. Capture the prespecified image and conduct the clinical examination according to the study standard. Clinicians and reference-label reviewers remain blinded to AI output; the model runs in silent mode and its result is not shown to participant or clinician and does not affect care. The clinical reference is recorded and adjudicated before the data team joins it to model output.

Use a locked model build. Log only pseudonymous IDs, image hash, model/preprocessing version, quality state, output, timestamps needed for audit, and reason codes under the approved data policy. Include failed captures and inconclusive outputs in the coverage/safety report. Follow the clinical site’s existing standard-of-care pathway for all participants; study participation must not delay referral or treatment.

### Phase 2 — locked analysis

An independent statistician or analyst who did not tune the model runs the preregistered analysis once. Unblind the internal test, then external site/device test only after the internal result is finalized. Report the prespecified metrics, confidence intervals, cohort flow, excluded/not-evaluable counts with reasons, deviations, subgroup counts, and all model/version hashes. Any model or threshold change after unblinding creates a new model version and requires a new independent test cohort for confirmatory claims.

### Phase 3 — any future visible-use study

Only after silent-mode evidence and regulatory/ethics review should a separate protocol evaluate a clinician-visible workflow. Start with a clinician-facing aid and human review; do not transition directly to patient-facing diagnosis. Define escalation, override, missed-case review, complaint handling, and drift monitoring before that phase. This phase is not authorized by the current research protocol.

## 6. Regulatory determination workstream

The regulatory classification depends on the **exact intended use, intended user, output, market, and workflow**; this document does not determine classification or authorization.

For the United States, FDA's current Digital Health Policy Navigator says software intended to acquire/process/analyze a medical image may be a device and directs the user to the next device-policy step. A Hirschberg app that analyzes eye photographs and returns a condition-specific screening result should therefore receive a formal regulatory assessment; do not assume it qualifies for a non-device CDS exclusion. See [FDA Step 6](https://www.fda.gov/medical-devices/digital-health-center-excellence/step-6-software-function-intended-provide-clinical-decision-support) and the [FDA 2026 CDS final guidance listing](https://www.fda.gov/medical-devices/digital-health-center-excellence/guidances-digital-health-content).

For Vietnam, the framework includes [Decree 98/2021/NĐ-CP](https://vanban.chinhphu.vn/default.aspx?docid=204442&pageid=27160), amendments [Decree 07/2023/NĐ-CP](https://vanban.chinhphu.vn/?classid=1&docid=207543&orggroupid=2&pageid=27160) and [Decree 04/2025/NĐ-CP](https://vanban.chinhphu.vn/?docid=212437&pageid=27160), plus [Circular 24/2026/TT-BYT](https://vanban.chinhphu.vn/?classid=1&docid=218703&pageid=27160&typegroupid=6), effective July 1, 2026, which amends Circular 05/2022/TT-BYT. Ask qualified Vietnamese medical-device regulatory counsel/the competent authority to determine the current classification, software-specific obligations, clinical-evaluation requirements, and what may be done during research versus commercialization. These references identify the current rulemaking framework; they are not a classification or authorization decision for this software.

Regulatory/quality dossier checklist to prepare after intended use is frozen:

- product description, target population, intended user, workflow, claims, contraindications/limitations, and output meanings;
- software lifecycle/change control, architecture, data provenance, model card, artifact hashes, reproducibility, and cybersecurity/privacy controls;
- risk analysis covering false negatives (especially eso/exo), false reassurance, pseudo-to-eso referrals, poor image quality, subgroup/domain shift, and automation bias;
- analytical verification, clinical association rationale, clinical validation and real-world performance plan;
- human factors/usability and labeling, complaint/adverse-event handling, version rollback, monitoring, and post-market plan if applicable;
- written determination from the competent jurisdictional authority before any market-facing or clinical decision use.

## 7. Stop/go gates

| Gate | Go only when |
|---|---|
| Protocol activation | Intended population, inclusion criteria, numeric clinical acceptability limits, sample-size plan, capture settings, and analysis plan have dated approvals/signatures |
| Development data | Four-class visit labels are clinician-confirmed, consent/provenance is valid, participant identity is resolved, and split checks pass |
| Locked test | New eligible participants, locked labels/hashes, no model-team access, and independent analysis custodian are documented |
| Silent study | Ethics/privacy approval, clinician-approved reference workflow, model freeze, and non-interference with care are verified |
| Any visible/market use | Clinical evidence meets prospectively agreed criteria and jurisdiction-specific regulatory authorization/requirements are resolved |

**Current gate status: BLOCKED at protocol activation and clinical dataset readiness.** Required clinical numeric thresholds, sample-size rationale, target population, approvals, and new clinician-confirmed four-class cohort are not yet supplied. No split assignment, model training, patient-facing evaluation, or regulatory submission was performed in this task.

## 8. Current project snapshot (metadata only)

The existing verified localization summary records 110/23/23 participant groups for train/validation/test and has no pseudostrabismus count. Those source labels are not upgraded by this plan. The prior test data remain untouched; no test images were opened for this readiness check. The new assignment CSV is intentionally blank so no existing or future image is silently designated as clinical test data.

### References

- FDA, [Step 6: Is the Software Function Intended to Provide Clinical Decision Support?](https://www.fda.gov/medical-devices/digital-health-center-excellence/step-6-software-function-intended-provide-clinical-decision-support)
- FDA, [Guidances with Digital Health Content](https://www.fda.gov/medical-devices/digital-health-center-excellence/guidances-digital-health-content)
- IMDRF/FDA, [Software as a Medical Device: Clinical Evaluation](https://www.fda.gov/files/medical%20devices/published/Software-as-a-Medical-Device-%28SAMD%29--Clinical-Evaluation---Guidance-for-Industry-and-Food-and-Drug-Administration-Staff.pdf)
- Government of Vietnam, [Decree 98/2021/NĐ-CP](https://vanban.chinhphu.vn/default.aspx?docid=204442&pageid=27160), [Decree 07/2023/NĐ-CP](https://vanban.chinhphu.vn/?classid=1&docid=207543&orggroupid=2&pageid=27160), [Decree 04/2025/NĐ-CP](https://vanban.chinhphu.vn/?docid=212437&pageid=27160), and [Circular 24/2026/TT-BYT](https://vanban.chinhphu.vn/?classid=1&docid=218703&pageid=27160&typegroupid=6)
