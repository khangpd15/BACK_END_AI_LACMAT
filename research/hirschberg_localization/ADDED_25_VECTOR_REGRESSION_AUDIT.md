# ADDED-25 VECTOR REGRESSION AUDIT

Ngày 2026-10-05, Asia/Bangkok. FACT: xác minh code/data; OBSERVATION: kết quả đo/overlay; HYPOTHESIS: cơ chế chưa kiểm chứng. INSUFFICIENT EVIDENCE: thiếu dữ liệu/control. Không clinical accuracy hay disease inference.

## 1. Executive Summary

**FACT:** independently reproduced all three means on identical 23 validation images; there is no sample/radius substitution.

**OBSERVATION:** 94.90% of the total center-error reduction comes from two pupil targets with hidden reflexes. Those eyes do not enter vector evaluation. On the actual 42 paired eyes, pupil mean worsens 3.676274 → 3.890417 px, reflex improves 2.205184 → 1.913900 px, and paired-center mean improves only 2.940729 → 2.902159 px.

**OBSERVATION:** paired pupil MSE increases 18.881934 → 28.629380 px²; vector magnitude error increases and several new pupil predictions approach the marked reflex. Exact zero predicted vectors with nonzero GT rise 1 → 5 on validation and 3 → 20 on original training eyes. Reflex is not globally worse.

**FACT:** all 25 ROI copies match source pixels, offsets and coordinate round-trips. No differential coordinate/evaluation bug found.

**HYPOTHESIS:** added near-coincident targets, new framing and independent heatmap supervision could change the pupil prior. Run backend and update budget differ; **INSUFFICIENT EVIDENCE** to attribute the learned difference solely to the 25 images or to incorrect annotation.

**Decision:** retain `eye_crop_192_v1` and its bound classifier. Added-25 is a research candidate. Do not continue the identical configuration merely to search for a better validation number.

## 2. Experiment Reproduction

| Property | Previous | Added-25 |
|---|---|---|
| Architecture / input | tiny_unet_eye_v3 / 192 | same |
| Train images / crops | 109 / 218 | 134 / 268 |
| Validation | 23 | same 23 complete records |
| Epochs / seed / batch | 40 / 42 / 8 | 40 / 42 / 8 |
| Best checkpoint epoch | 34 | 35 |
| Training backend | CUDA | CPU |
| Audit inference | CPU, two threads | same |
| Optimizer | Adam lr=1e-3 | same |
| Loss | spatial heatmap CE + 0.1 visibility CE | same |
| Total optimizer updates | 1120 | 1360 (+21.43%) |
| Updates through selected epoch | 952 | 1190 |
| Excluded image | normal_115 crop conflict | same |
| Selection | raw validation vector mean | same |

Verified in [hirschberg_eye_localizer.py:17](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_eye_localizer.py:17), [hirschberg_eye_localizer.py:135](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_eye_localizer.py:135), [hirschberg_eye_localizer.py:154](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_eye_localizer.py:154) and [hirschberg_localizer.py:65](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_localizer.py:65). Gaussian sigma is 2.5 input pixels; both point channels have equal heatmap weight. No augmentation, explicit vector loss, LR schedule or deterministic CUDA settings are present.

Same seed does not isolate backend, shuffle length or minibatch/update differences. Historical configs do not record source-code hashes or RNG snapshots; exact training replay is not guaranteed. Checkpoint parameter shapes and current prediction paths were inspected.

old SHA256: `cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941`.

new SHA256: `1e0d728cf716a242e2ce3a40c57e1e565925d5dee5e335371468cf5f0c819936`.

Reproduce read-only diagnostics in a new output folder:

```powershell
.\.venv312\Scripts\python.exe scripts/audit_added25_vector_regression.py --output research/hirschberg_localization/audits/NEW_AUDIT_FOLDER
```

Final diagnostics are v2. v1 is preliminary; v2 corrects tuple-valued CSV serialization in the new audit script only. Neither audit changed model code or trained weights.

## 3. Previous vs Added-25 Metrics

| Metric | Coverage | Previous | Added-25 |
|---|---|---|---|
| All visible centers | 88 | 3.647066 | 2.925368 |
| All visible pupils | 44 | 5.080014 | 3.914663 |
| All visible reflexes | 44 | 2.214118 | 1.936074 |
| Vector error | 42 | 4.027541 | 4.390103 |
| Magnitude error | 42 | 2.847249 | 3.645665 |
| Vector / iris radius | 29 | 0.153111 | 0.194687 |

Raw vector P90 rises 7.675398 → 9.428090 px while median falls 3.289560 → 3.250801 px. Normalized P90 falls 0.525269 → 0.495119, while normalized mean and median increase. Regression is not uniform across every eye or statistic. These are development localization errors, not clinical accuracy.

## 4. Per-eye Error Analysis

Full [validation_per_eye.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/validation_per_eye.csv) has 46 eye rows, including four incomplete pairs. It contains image/subject/OD–OS, GT P/R, old/new P/R, signed and scalar point errors, old/new vectors, vector/magnitude/angular errors, radius, normalized errors, GT/predicted visibility, source dimensions and crop/letterbox transforms. Missing GT remains null.

[validation_per_point.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/validation_per_point.csv) covers 92 targets for each model. [all_development_per_eye.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/all_development_per_eye.csv) also contains original train and added train diagnostics.

| Subset | Points | Old mean center | New mean center |
|---|---|---|---|
| Paired geometry pool | 84 | 2.940729 | 2.902159 |
| Remaining visible points | 4 | 18.480153 | 3.412776 |

| Existing label | Paired eyes | Old vector | New vector | Old normalized | New normalized |
|---|---|---|---|---|---|
| normal | 16 | 4.601692 | 3.585136 | 0.167947 | 0.162878 |
| esotropia | 12 | 4.164900 | 6.497873 | 0.109796 | 0.259755 |
| exotropia | 14 | 3.253633 | 3.503405 | 0.165372 | 0.190026 |

22 eyes regress, 18 improve, 2 tie. Existing class/source labels are used descriptively; none are inferred for the 25 new images. Small class subsets are not independent clinical benchmarks.

## 5. Top Regression Samples

Ranking unit is image/eye; one subject can appear twice. Raw and normalized rankings differ.

| Rank | Subject / eye | Image | Old vector | New vector | Delta |
|---|---|---|---|---|---|
| 1 | esotropia_nolan_103 / OS | infantile-estropia-11-before.jpg | 5.346598 | 15.667162 | 10.320564 |
| 2 | esotropia_hudson_101 / OS | infantile-estropia-09-before.jpg | 5.894614 | 13.490561 | 7.595947 |
| 3 | esotropia_hudson_101 / OD | infantile-estropia-09-before.jpg | 3.253355 | 8.499205 | 5.245850 |
| 4 | esotropia_noah_19 / OS | esotropia_153.jpg | 0.971825 | 5.897269 | 4.925443 |
| 5 | esotropia_grace_22 / OS | esotropia_159.jpg | 4.669642 | 9.428090 | 4.758449 |
| 6 | exotropia_claire_51 / OD | exotropia_132.jpg | 1.089444 | 4.577141 | 3.487697 |
| 7 | exotropia_bennett_117 / OD | exotropia-08-before.jpg | 1.178381 | 4.316919 | 3.138538 |
| 8 | normal_amelia_150 / OS | normal_patient (33).jpg | 4.223299 | 7.038243 | 2.814944 |
| 9 | esotropia_nolan_103 / OD | infantile-estropia-11-before.jpg | 5.465196 | 7.930820 | 2.465624 |
| 10 | normal_ava_144 / OD | normal_patient (28).jpg | 0.000000 | 2.216981 | 2.216981 |

Top-10 regression sum=46.970036 px; total net change over 42 eyes=+15.227578 px. Improvements elsewhere offset the top regressions. [top10_regression.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/top10_regression.csv), [top10_regression_sheet.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/top10_regression_sheet.png), [top10_regression_focused.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/top10_regression_focused.png).

### 1. esotropia_nolan_103, OS

Image `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-11-before.jpg`. GT P=[631.923, 126.060] R=[649.800, 126.838]; OLD P=[628.854, 129.810] R=[651.146, 127.571]; NEW P=[648.917, 127.571] R=[651.146, 127.571].

Pupil error 4.845273 → 17.060748; reflex error 1.532705 → 1.532705 px. GT vector=[17.877, 0.778]; OLD=[22.292, -2.238]; NEW=[2.229, 0.000]. Radius=60.5625; normalized error 0.088282 → 0.258694.

Crop `{"bbox": [427, 0, 855, 235], "horizontal_flip": true, "crop_width": 428}`; letterbox `(sx,sy,left,top)=[0.4485981308411215, 0.44680851063829785, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +12.215 px; reflex changes +0.000 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_01.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_01.png).

### 2. esotropia_hudson_101, OS

Image `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-09-before.jpg`. GT P=[600.055, 146.291] R=[618.709, 136.954]; OLD P=[604.333, 143.238] R=[617.708, 136.524]; NEW P=[608.792, 138.762] R=[617.708, 138.762].

Pupil error 5.255888 → 11.533283; reflex error 1.089219 → 2.066362 px. GT vector=[18.654, -9.337]; OLD=[13.375, -6.714]; NEW=[8.917, 0.000]. Radius=unavailable; normalized error N/A → N/A.

Crop `{"bbox": [427, 0, 855, 235], "horizontal_flip": true, "crop_width": 428}`; letterbox `(sx,sy,left,top)=[0.4485981308411215, 0.44680851063829785, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +6.277 px; reflex changes +0.977 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_02.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_02.png).

### 3. esotropia_hudson_101, OD

Image `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-09-before.jpg`. GT P=[224.632, 128.394] R=[214.527, 119.834]; OLD P=[224.620, 128.585] R=[211.276, 119.717]; NEW P=[217.948, 121.934] R=[213.500, 119.717].

Pupil error 0.191296 → 9.295647; reflex error 3.253064 → 1.033645 px. GT vector=[-10.105, -8.560]; OLD=[-13.344, -8.868]; NEW=[-4.448, -2.217]. Radius=58.97900000000001; normalized error 0.055161 → 0.144106.

Crop `{"bbox": [0, 0, 427, 235], "horizontal_flip": false, "crop_width": 427}`; letterbox `(sx,sy,left,top)=[0.4496487119437939, 0.451063829787234, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +9.104 px; reflex changes -2.219 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_03.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_03.png).

### 4. esotropia_noah_19, OS

Image `harschberg_data_detect/esotropia_harschberg/esotropia_153.jpg`. GT P=[163.000, 111.000] R=[168.000, 107.000]; OLD P=[158.833, 110.833] R=[164.667, 107.333]; NEW P=[157.667, 108.500] R=[167.000, 108.500].

Pupil error 4.169999 → 5.890199; reflex error 3.349959 → 1.802776 px. GT vector=[5.000, -4.000]; OLD=[5.833, -3.500]; NEW=[9.333, 0.000]. Radius=13.16000000000001; normalized error 0.073847 → 0.448121.

Crop `{"bbox": [112, 0, 224, 224], "horizontal_flip": true, "crop_width": 112}`; letterbox `(sx,sy,left,top)=[0.8571428571428571, 0.8571428571428571, 48, 0]`; stored source size `[224, 224]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +1.720 px; reflex changes -1.547 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_04.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_04.png).

### 5. esotropia_grace_22, OS

Image `harschberg_data_detect/esotropia_harschberg/esotropia_159.jpg`. GT P=[177.000, 127.000] R=[176.000, 106.000]; OLD P=[177.500, 120.167] R=[176.333, 103.833]; NEW P=[178.667, 116.667] R=[176.333, 105.000].

Pupil error 6.851602 → 10.466879; reflex error 2.192158 → 1.054093 px. GT vector=[-1.000, -21.000]; OLD=[-1.167, -16.333]; NEW=[-2.333, -11.667]. Radius=19.042058712229625; normalized error 0.245228 → 0.495119.

Crop `{"bbox": [112, 0, 224, 224], "horizontal_flip": true, "crop_width": 112}`; letterbox `(sx,sy,left,top)=[0.8571428571428571, 0.8571428571428571, 48, 0]`; stored source size `[224, 224]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +3.615 px; reflex changes -1.138 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_05.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_05.png).

### 6. exotropia_claire_51, OD

Image `harschberg_data_detect/exotropia_harschberg/exotropia_132.jpg`. GT P=[36.960, 121.520] R=[41.440, 105.280]; OLD P=[35.000, 120.167] R=[39.667, 105.000]; NEW P=[36.167, 119.000] R=[40.833, 107.333].

Pupil error 2.381829 → 2.641927; reflex error 1.795303 → 2.141080 px. GT vector=[4.480, -16.240]; OLD=[4.667, -15.167]; NEW=[4.667, -11.667]. Radius=14.323854229920101; normalized error 0.076058 → 0.319547.

Crop `{"bbox": [0, 0, 112, 224], "horizontal_flip": false, "crop_width": 112}`; letterbox `(sx,sy,left,top)=[0.8571428571428571, 0.8571428571428571, 48, 0]`; stored source size `[224, 224]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +0.260 px; reflex changes +0.346 px. Relative error directions/cancellation change, which scalar center errors alone do not describe. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_06.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_06.png).

### 7. exotropia_bennett_117, OD

Image `dataset_by_pedseye_manifest/exotropia_patient_before/exotropia-08-before.jpg`. GT P=[210.641, 129.172] R=[207.532, 129.950]; OLD P=[209.052, 130.802] R=[206.828, 130.802]; NEW P=[206.828, 130.802] R=[206.828, 128.585].

Pupil error 2.276222 → 4.146631; reflex error 1.105057 → 1.535878 px. GT vector=[-3.109, 0.778]; OLD=[-2.224, 0.000]; NEW=[0.000, -2.217]. Radius=53.04740516274099; normalized error 0.022214 → 0.081379.

Crop `{"bbox": [0, 0, 427, 235], "horizontal_flip": false, "crop_width": 427}`; letterbox `(sx,sy,left,top)=[0.4496487119437939, 0.451063829787234, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +1.870 px; reflex changes +0.431 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_07.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_07.png).

### 8. normal_amelia_150, OS

Image `dataset_by_pedseye_manifest/normal_patient_minifest_after/normal_patient (33).jpg`. GT P=[687.109, 114.387] R=[680.114, 115.166]; OLD P=[691.271, 116.381] R=[680.125, 116.381]; NEW P=[682.354, 116.381] R=[682.354, 116.381].

Pupil error 4.614835 → 5.155995; reflex error 1.215002 → 2.548422 px. GT vector=[-6.995, 0.779]; OLD=[-11.146, 0.000]; NEW=[0.000, 0.000]. Radius=52.65194951993707; normalized error 0.080212 → 0.133675.

Crop `{"bbox": [427, 0, 855, 235], "horizontal_flip": true, "crop_width": 428}`; letterbox `(sx,sy,left,top)=[0.4485981308411215, 0.44680851063829785, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +0.541 px; reflex changes +1.333 px. Relative error directions/cancellation change, which scalar center errors alone do not describe. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_08.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_08.png).

### 9. esotropia_nolan_103, OD

Image `dataset_by_pedseye_manifest/esotropia_patient_before/infantile-estropia-11-before.jpg`. GT P=[203.645, 138.510] R=[193.541, 141.623]; OLD P=[202.380, 144.104] R=[193.484, 141.887]; NEW P=[195.708, 141.887] R=[193.484, 144.104].

Pupil error 5.734980 → 8.625161; reflex error 0.269801 → 2.481420 px. GT vector=[-10.104, 3.113]; OLD=[-8.896, -2.217]; NEW=[-2.224, 2.217]. Radius=65.70919025714745; normalized error 0.083172 → 0.120696.

Crop `{"bbox": [0, 0, 427, 235], "horizontal_flip": false, "crop_width": 427}`; letterbox `(sx,sy,left,top)=[0.4496487119437939, 0.451063829787234, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes +2.890 px; reflex changes +2.212 px. Pupil moves farther from its annotated GT and dominates this local regression. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_09.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_09.png).

### 10. normal_ava_144, OD

Image `dataset_by_pedseye_manifest/normal_patient_minifest_after/normal_patient (28).jpg`. GT P=[171.777, 129.950] R=[171.777, 129.950]; OLD P=[173.469, 130.802] R=[173.469, 130.802]; NEW P=[171.245, 130.802] R=[171.245, 128.585].

Pupil error 1.894130 → 1.004468; reflex error 1.894130 → 1.465172 px. GT vector=[0.000, 0.000]; OLD=[0.000, 0.000]; NEW=[0.000, -2.217]. Radius=64.13598517213251; normalized error 0.000000 → 0.034567.

Crop `{"bbox": [0, 0, 427, 235], "horizontal_flip": false, "crop_width": 427}`; letterbox `(sx,sy,left,top)=[0.4496487119437939, 0.451063829787234, 0, 43]`; stored source size `[855, 235]`. GT both visible, `unmirrored`; main reflex status `identified`. Notes: `none`. Both predictions visible.

**OBSERVATION:** pupil scalar error changes -0.890 px; reflex changes -0.429 px. GT centers coincide; OLD shared error cancels, NEW predictions separate despite smaller individual errors. This does not make the GT automatically wrong. **HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. [regression_focus_10.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/regression_focus_10.png).

## 6. Top Improvement Samples

| Rank | Subject / eye | Image | Old vector | New vector | Delta |
|---|---|---|---|---|---|
| 1 | normal_james_135 / OD | normal_patient (2).jpg | 7.253261 | 0.669958 | -6.583303 |
| 2 | exotropia_leo_ / OD | exotropia_038.jpg | 11.031116 | 6.186810 | -4.844305 |
| 3 | esotropia_grace_22 / OD | esotropia_159.jpg | 5.700877 | 0.897527 | -4.803350 |
| 4 | esotropia_lily_26 / OD | esotropia_169.jpg | 9.458976 | 5.068969 | -4.390007 |
| 5 | normal_james_135 / OS | normal_patient (2).jpg | 7.675398 | 4.533908 | -3.141490 |
| 6 | normal_amelia_150 / OD | normal_patient (33).jpg | 5.965100 | 3.072889 | -2.892211 |
| 7 | normal_ethan_151 / OS | normal_patient (4).jpg | 4.300437 | 1.569403 | -2.731034 |
| 8 | normal_ava_144 / OS | normal_patient (28).jpg | 5.883328 | 3.211833 | -2.671495 |
| 9 | esotropia_mia_12 / OD | esotropia_090.jpg | 3.790069 | 1.337145 | -2.452924 |
| 10 | normal_emily_142 / OD | normal_patient (26).jpg | 3.325764 | 1.100258 | -2.225506 |

[top10_improvement.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/top10_improvement.csv); [top10_improvement_sheet.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/top10_improvement_sheet.png). All coordinates, annotations and transforms are in the full table. New model improves real vector cases, not every eye regresses. Visualization-only focused crops must not become GT-dependent training crops.

## 7. Pupil Error Analysis

All 44 visible pupils improve in mean, 5.080014 → 3.914663 px. The paired 42-eye pool instead worsens 3.676274 → 3.890417 px; paired MSE rises 18.881934 → 28.629380 px². This separates population effects from pupil-tail behavior.

| Image / subject / eye | Old pupil | New pupil | GT reflex |
|---|---|---|---|
| normal_061.jpg / normal_natalie_75 / od | 27.451506 | 5.343079 | not_visible |
| normal_061.jpg / normal_natalie_75 / os | 41.665622 | 3.504543 | not_visible |

Those two pupil improvements total 60.269506 px, versus 63.509386 px reduction over all 88 points (94.90%). Two remaining unpaired reflexes in esotropia_brandon_108 are unchanged.

Largest paired pupil increases: nolan OS +12.215 px, hudson OD +9.104 px, hudson OS +6.277 px. Existing esotropia visible-pupil mean rises 4.341807 → 6.733667 px. Measurements are relative to stored GT, not proof that every optical center was independently annotated correctly.

## 8. Reflex Error Analysis

All-visible reflex mean improves 2.214118 → 1.936074; paired mean improves 2.205184 → 1.913900 px and paired MSE 7.824926 → 5.414907 px². P90 improves 3.515837 → 2.810275 px. There are individual regressions, but not global reflex deterioration.

Training/inference channel order is consistently `(pupil, reflex)` per eye, and vector subtraction is reflex minus pupil. No channel-index or OD/OS pairing bug found. Swapped-assignment-distance gains in the CSV are ambiguity diagnostics only; they are not applied or proof of actual head swapping. Do not first increase reflex loss weighting on the unsupported premise that the whole reflex head got worse.

## 9. Vector Error Analysis

With `eP=Ppred−Pgt`, `eR=Rpred−Rgt`, vector error is `eR−eP`:

`E|eR−eP|² = E|eP|² + E|eR|² − 2 E(eP·eR)`.

| Paired component, px² | Old | New |
|---|---|---|
| pupil_mse | 18.881934 | 28.629380 |
| reflex_mse | 7.824926 | 5.414907 |
| mean_error_dot_product | 0.967579 | 0.629018 |
| vector_mse | 24.771702 | 32.786251 |
| identity_residual | 0.000000 | -0.000000 |

Decomposition of change: pupil MSE +9.747446, reflex MSE −2.410019, dot-product/cancellation term +0.677122, net vector MSE +8.014549. Pupil tails dominate. A claim that covariance alone explains everything is not supported (centered covariance is distinct from the uncentered dot product).

Magnitude error rises 2.847249 → 3.645665 px. Exact zero predicted vectors with nonzero GT increase 1→5 on validation, 3→20 on original training eyes. This measures near-coincident predictions, not disease.

Angle is undefined for zero GT or prediction. Old coverage=40, new=36; direct means across those different sets are unfair. On common 36 eyes, direction error is 25.957890 → 25.279980 degrees. Pixel-vector direction is **not clinical deviation angle**, and near-zero vectors have unstable directions.

## 10. Iris-normalized Error Analysis

Same 29 accepted scale-reviewed eyes, image hashes and radii for both models. Radius is Euclidean endpoint diameter / 2 in the same stored source pixels. No automatic radius or imputation. Per-eye `vector_error/radius` is averaged; this is not division of a group mean by a mean radius.

Raw vector mean within this 29-eye pool: 3.794951 → 4.647643 px (+22.47%), versus +9.00% in the full 42-eye pool. Per-eye radius weights then yield +27.15% normalized mean. Coverage/weighting explain the percentage difference without a denominator bug.

| Subject / eye | Radius px | Normalized regression |
|---|---|---|
| esotropia_noah_19 / os | 13.160000 | 0.374274 |
| esotropia_grace_22 / os | 19.042059 | 0.249891 |
| exotropia_claire_51 / od | 14.323854 | 0.243489 |
| esotropia_nolan_103 / os | 60.562500 | 0.170412 |
| exotropia_claire_51 / os | 14.348463 | 0.123769 |
| normal_anthony_76 / od | 14.842641 | 0.111362 |
| esotropia_hudson_101 / od | 58.979000 | 0.088944 |
| normal_anthony_76 / os | 14.562692 | 0.077645 |
| esotropia_noah_19 / od | 17.089178 | 0.067073 |
| esotropia_lily_26 / os | 16.522373 | 0.061596 |

Noah OS, grace OS, claire OD contribute 71.96% of net normalized sum change; small radii amplify their raw regressions. Hudson OS lacks scale, so it is absent. [normalized_regressions.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/normalized_regressions.csv). All new images lack reviewed radius; no normalized new-source claim is made.

## 11. Coordinate Transformation Audit

1. Original image → human ROI: decoded RGB pixels copied, `(x0,y0)` subtracted from points. Added copies only; validation uses unchanged old stored images.
2. Stored bilateral image → half-eye crop: midpoint `width//2`, anatomical eye chosen with mirrored flag; canonical right-half flip `crop_width−1−x`.
3. Aspect-preserving letterbox, **not stretching**: factor=min(192/w,192/h), rounded resized dimensions, centered padding; separate actual sx/sy retained.
4. GT Gaussian targets use the same crop flip, scaling and padding.
5. Two-channel CNN heatmaps → spatial softmax → argmax → `(flat % 192, flat // 192)`.
6. Inverse padding/scale → inverse flip → half-crop origin. Output is in stored-image coordinates.
7. For an added original portrait, recover original coordinates by adding its source offset. Validation has no added-ROI offset.
8. Subtract same-coordinate centers; translations cancel. Radius, if available, belongs to the same pixel scale.

Code: [prepare_hirschberg_additional_training.py:14](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/prepare_hirschberg_additional_training.py:14), [prepare_hirschberg_additional_training.py:58](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/prepare_hirschberg_additional_training.py:58), [eye_crops.py:5](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/eye_crops.py:5), [eye_crops.py:18](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/eye_crops.py:18), [hirschberg_localizer.py:15](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_localizer.py:15), [hirschberg_localizer.py:27](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_localizer.py:27), [hirschberg_eye_localizer.py:40](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_eye_localizer.py:40), [geometry.py:6](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/geometry.py:6).

25/25 ROI copies are pixel exact; all source-offset residuals <1e-8 px; maximum complete development round-trip residual=8.04e-14 px. Odd-width/mirrored inverse tests pass. No x/y, width/height, sx/sy swap, doubled offset or canonical off-by-one found in the implemented contract.

Integer argmax quantization is a shared limitation and scales with 1/sx,1/sy. Algebraic round-trip does not independently calibrate optical subpixel centers against Pillow pixel-center resampling conventions: **INSUFFICIENT EVIDENCE** for a resampling-phase cause; test in a separate phantom experiment before changing offsets. Both models have identical validation decoding.

Inference expects already bilateral eye crops; it does not automatically consume an original portrait human ROI. Running a portrait JPG directly with --bilateral-crop-confirmed would violate the contract. The audit used correct stored crops; this interface limitation did not cause the regression.

## 12. Data Quality Audit

Structural checks: 25 distinct declared IDs and source SHA256s; no exact source-byte matches to 589 original images; 25 pixel-exact ROIs; points inside correct half-crops; 100 visible targets. Owner confirmed 25 people and three coincident OD pairs (an, cuong, tu). tu differs from esotropia_tu_06. No annotation edits were made. Byte hashes and owner IDs do not rule out perceptual duplicates or undisclosed cross-source identities; no biometric identity inference was attempted.

All records say frontal/unmirrored and primary reflex identified. Capture protocol, physical mirror state, primary light source and second-reviewer point reliability are not independently established. Coincident centers alone are not wrong. **INSUFFICIENT EVIDENCE** to call the 25 annotations wrong or infer disease labels.

| Group | Paired eyes | Median GT separation, heat px | Below 1 heat px | GT coincidence |
|---|---|---|---|---|
| old_train | 212 | 4.615856 | 18 | 2 |
| added_train | 50 | 1.981014 | 17 | 3 |
| validation | 42 | 4.194564 | 6 | 1 |

Near-coincident target frequency shifts: added 17/50=34% versus old train 18/212=8.49%; exact coincidence 3/50 versus 2/212. Added mean separation is 4.123968 heat pixels, so the whole batch does not collapse. These are geometry distributions, not disease distributions.

| Group | Median bilateral aspect | Aspect range | Mean source x sigma px |
|---|---|---|---|
| old_train | 1.000000 | 1.000–3.638 | 3.961977 |
| added_train | 2.715116 | 2.582–7.026 | 5.247396 |
| validation | 3.638298 | 1.000–3.638 | 4.299139 |

Seven source portraits became manually selected eye bands; 18 sources are screenshot eye crops. New median aspect 2.715 versus old 1.0; new range 2.582–7.026. These are framing/QC candidates, not a validated too-wide/too-tight cutoff. Fixed sigma=2.5 input pixels naturally corresponds to different source pixel scales. No new iris scale exists to quantify iris-relative framing. [added25_data_quality.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/added25_data_quality.csv) retains every ROI, pixel comparison, offset residual and geometric label statistic.

## 13. Evaluation Fairness Audit

Identical 23 records, half-crops, letterbox, orientation, decoding, coordinate units, GT masking and scale log. Per-eye vector errors and all published means reproduce within 1e-8 using the same CPU inference backend. No model-dependent exclusion or denominator substitution.

Benchmark centers are GT-visible points; vectors require both GT-visible centers. Predicted visibility/in-image does **not** filter benchmark vectors; it is reported separately. Inference geometry uses predicted visible + in-image gating. Those two semantics are shared by both models, not a differential evaluation bug. Visibility uses three-class argmax, no confidence threshold.

Both confusion matrices, true rows/predicted columns visible–occluded–not_visible: `[[88,0,0],[2,0,0],[2,0,0]]`. All 92 predictions are visible; four hidden GT targets are falsely visible in both. Shared QC weakness, not an explanation of the metric change.

Sources: [benchmark_hirschberg_geometry.py:14](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/benchmark_hirschberg_geometry.py:14), [geometry.py:44](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/geometry.py:44), [hirschberg_eye_localizer.py:103](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_eye_localizer.py:103).

No train/validation/test overlap by declared identity, stored-image hash or added source hash; same validation/test manifest rows. No test inference in this audit or the two per-eye experiments. Cross-source person independence is owner-supplied, not independently proven.

Historical qualification: [REPORT.md:9](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/runs/pilot_v2/REPORT.md:9) already documents evaluation of 23 test images for the earlier bilateral model. Therefore “never evaluated anywhere in this project” is incorrect; “not evaluated for these audited per-eye models” is correct. This audit did not consume historical test predictions.

Evaluation is fair for these checkpoints, but attribution solely to +25 data is confounded by CPU/CUDA, update counts, shuffling and selected epoch. Development validation reused for selection cannot be clinical accuracy.

## 14. Root Cause Analysis

**HIGH-confidence proximal explanation:** population mismatch plus pupil-tail/magnitude regression on actual paired eyes. Reflex improves on average; same-radius weighting exposes smaller-iris outliers.

**HYPOTHESIS:** independent heatmap supervision has no direct penalty on relative vector. Added framing and more near-coincident labels may change pupil/glint prior. Several outlier pupils approach the marked reflex; this coordinate observation does not reveal internal features or prove the cause. Backend/update confounds and one seed prevent causal attribution.

Training resubstitution (not independent generalization):

| Group | Old center | New center | Old vector at heat scale | New vector at heat scale |
|---|---|---|---|---|
| old_train | 3.076475 | 2.836481 | 2.854067 | 2.836001 |
| added_train | 15.019679 | 2.665913 | 6.407607 | 2.223029 |
| validation | 3.647066 | 2.925368 | 2.650588 | 2.864310 |

New model strongly fits added train images; original-train vector mean changes little. **INSUFFICIENT EVIDENCE** for added-source overfitting on unseen people: all 25 are train-only, with no same-source held-out group.

Pupil heatmap entropy 5.433412→5.090383 nats; reflex 5.143683→4.767909, peak probability rises. Sharper maps are observed, not calibrated accuracy. [heatmap_diagnostics.csv](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/heatmap_diagnostics.csv). The audit calculated centroid statistics but did not change inference decoder.

Only best.pt is saved: trainer overwrites its own best weights when validation improves, with no per-epoch weight archive. Nonbest-epoch pupil/reflex comparisons cannot be reconstructed; **INSUFFICIENT EVIDENCE**. Scalar history is available:

| Epoch | Old vector | New vector | Old center | New center |
|---|---|---|---|---|
| 1 | 8.033115 | 8.324037 | 31.944269 | 16.345514 |
| 9 | 5.923010 | 4.842939 | 4.486494 | 3.488760 |
| 13 | 5.538938 | 4.429856 | 3.755406 | 2.889041 |
| 20 | 4.989552 | 5.777964 | 3.842981 | 3.864564 |
| 28 | 5.011722 | 5.077966 | 3.850009 | 3.493911 |
| 30 | 5.052006 | 28.789525 | 3.841500 | 15.173892 |
| 34 | 4.027541 | 4.660669 | 3.647066 | 3.867336 |
| 35 | 4.874868 | 4.390103 | 3.980676 | 2.925368 |
| 40 | 4.659908 | 4.626994 | 3.862646 | 3.407369 |

Added-25 never beats old best 4.027541 in recorded history. Epoch-30 vector spike=28.789525, recovering next epoch: scalar instability observed, cause unproven. [training_history_comparison.png](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/training_history_comparison.png). No replay training was performed to invent missing checkpoints.

## 15. Confidence Level for Each Root Cause

| Claim | Status/confidence | Evidence or missing control |
|---|---|---|
| Center summary dominated by unpaired pupils | FACT / HIGH | 94.90% error-sum reduction |
| Paired pupil tail and magnitude worsen | OBSERVATION / HIGH | MSE identity, per-eye tables, overlays |
| Uniform reflex degradation | NOT SUPPORTED / HIGH | mean/MSE/P90 improve |
| More predicted zero vectors | OBSERVATION / HIGH | 1→5 validation, 3→20 original train |
| New labels caused this learned tendency | HYPOTHESIS / MEDIUM | target shift; no matched ablation |
| Framing caused regression | HYPOTHESIS / MEDIUM | aspect shift; no isolated ROI control |
| Annotations wrong | INSUFFICIENT EVIDENCE | owner-confirmed, no second-reviewer study |
| ROI/axis/flip bug | NOT FOUND / HIGH within contract | pixel exact, inverse/reproduction tests |
| Subpixel phase root cause | INSUFFICIENT EVIDENCE | shared code; phantom study missing |
| Changed iris or visibility filtering | NOT SUPPORTED / HIGH | same denominators/masks/confusion |
| Backend/update budget caused difference | HYPOTHESIS / LOW–MEDIUM | actual difference, effect not isolated |
| New-source overfitting on unseen people | INSUFFICIENT EVIDENCE | no added-source holdout |
| No undisclosed identity leakage | INSUFFICIENT EVIDENCE | IDs/hashes disjoint; no independent identity audit |

## 16. Recommended Next Experiments

Proposals only; none trained or deployed during this audit.

**SAFE**

- Keep old CNN/classifier binding. Use paired point errors, vector magnitude and zero-vector cases alongside all-center mean; diagnostics here do not change runtime.
- Blind second review of training-only near-coincident/ambiguous-primary-light examples, append any reviewer corrections separately; never force confirmed coincident centers apart.
- Record crop/capture/scale provenance for future subjects. Inspect ROI outliers against a written protocol; do not infer missing labels or mirror flags.

**EXPERIMENT**, new runs only:

| Order | Proposal | Controlled design |
|---|---|---|
| E0 | Matched backend/update budget old data vs +25 | Same CPU while CUDA unavailable, initialization, updates and prespecified seeds; save checkpoint/optimizer/RNG state at fixed steps. Separate data from extra-update effects. |
| E1 | Masked vector-aware auxiliary loss | Keep architecture/CE; differentiable point estimate; penalize `(Rhat−Phat)−(Rgt−Pgt)` only with both GT visible. Prespecify coefficient/units; preserve argmax evaluation for fair comparison. |
| E2 | Pair-distance balanced sampling / training hard examples | Mine original train only; compare lower added-source weight or geometry-balanced sampling. Keep all confirmed GT; never move ranked validation cases into train. |
| E3 | ROI/context normalization ablation | Consistent non-GT-derived context and source offsets; no inference cropping based on labeled pupil centers. |
| E4 | Pupil-specific supervision/augmentation | After E0/E1; focus pupil/glint distinction, maintain paired geometry, no independent target displacement without justification. |
| E5 | Visibility calibration/QC study | Four hidden validation points are insufficient; collect appropriate independent QC labels. Hidden centers stay null. |

E1 is the most relevant geometry-targeted proposal after E0: the observed failure is relative pupil placement/magnitude, not a uniform reflex-head failure. Input-space vector loss is not clinical-unit loss. New iris radii must not be invented. Softargmax temperature/centroid biases need explicit checking, not a silent decoder switch.

Judge paired pupil tails, vector magnitude, zero-vector failures, 42-eye raw and 29-eye normalized errors jointly. Development improvement needs independent generalization validation and a new compatible classifier evaluation before runtime replacement.

**DO NOT DO**

- Replace eye_crop_192_v1, bypass classifier checkpoint binding or feed Added-25 predictions to the current classifier.
- Extend the same run or try many seeds just to win reused validation; silently patch offsets, denominators, GT coincidence, head order or visibility filtering.
- Invent disease/scale labels, convert pixel direction to clinical angle, or treat training fit/development scores as screening accuracy.
- Mine validation outliers into train, tune on historical test predictions, delete checkpoints, overwrite old experiments or auto-correct annotation.

## 17. Safety / No-change Guarantee

Before/after SHA256: **701 protected files, 0 changes**. Scope includes both full experiment folders, current classifier folder, original/derived added images, source JSONLs/scales, audited pipeline code, 589 original dataset images and legacy protected files. [protected_before.json](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/research/hirschberg_localization/audits/added25_vector_regression_v2/protected_before.json) stores the manifest.

New diagnostic scripts/tests, audit folders and this report only. No retraining, installation, image/annotation edits, classifier invocation with new points, deletion or runtime changes. 23 targeted mathematical/coordinate tests pass. Classifier binding guard remains at [hirschberg_geometry_classifier.py:56](/D:/REMICARE_TRAIN_AI/HIRSCHBERG_METHOD/scripts/hirschberg_geometry_classifier.py:56). File integrity is not a clinical correctness certificate.

## 18. Final Recommendation

1. Center mean giảm chủ yếu do hai pupil ngoài tập vector. Trong tập paired, pupil tail và vector magnitude xấu hơn dù reflex tốt hơn.
2. Không: reflex không xấu đi về trung bình. Một số outlier reflex tồn tại, nhưng pupil là thành phần tăng lỗi chính.
3. Chưa thấy lỗi differential coordinate/evaluation. Shared quantization/QC/subpixel limitations chưa có bằng chứng để sửa runtime.
4. 25 ảnh không có lỗi structural offset/hash/eye-half. Có target/framing shift và thiếu independent annotation/capture/scale validation; chưa thể kết luận annotation sai.
5. Không nên tiếp tục nguyên cấu hình để săn validation. Giữ candidate để ablation có kiểm soát.
6. Tiếp theo E0 kiểm soát backend/update budget, rồi E1 vector-aware loss và E2 sampling ở run riêng; chưa triển khai code changes cho runtime.
7. Có: giữ eye_crop_192_v1 và classifier hiện tại; chỉ xét thay sau evidence geometry nhất quán và kiểm định độc lập phù hợp.
