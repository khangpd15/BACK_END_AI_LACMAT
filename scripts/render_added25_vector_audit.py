"""Render a new audit report from measured diagnostics; never touch existing runs."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha


def main():
    out = resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/added25_vector_regression_v2')
    report_path = resolve_workspace_path(ROOT/'research/hirschberg_localization/ADDED_25_VECTOR_REGRESSION_AUDIT.md')
    if report_path.exists():
        raise ValueError('Refusing to overwrite audit report')
    result = json.loads((out/'audit_results.json').read_text(encoding='utf-8'))
    def read(name):
        with (out/name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    rows = read('validation_per_eye.csv')
    allrows = read('all_development_per_eye.csv')
    paired = [r for r in rows if r['paired']=='True']
    reg, imp, normalized = read('top10_regression.csv'), read('top10_improvement.csv'), read('normalized_regressions.csv')
    def number(row, key):
        return float(row[key]) if row[key] else None
    def mean(values):
        return statistics.mean(values) if values else None
    def fmt(v):
        return 'N/A' if v is None else f'{v:.6f}'
    def xy(s):
        return '['+', '.join(f'{v:.3f}' for v in json.loads(s))+']'
    def link(path, line=None):
        path = Path(path)
        return '['+path.name+(f':{line}' if line else '')+'](/'+(resolve_workspace_path(ROOT/path)).as_posix()+(f':{line}' if line else '')+')'
    def artifact(name):
        return link(out.relative_to(ROOT)/name)
    def table(headers, data):
        return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+
                         ['| '+' | '.join(map(str,r))+' |' for r in data])+'\n\n'
    supplemental = {}
    for kind in ('pupil','reflex'):
        supplemental['paired_'+kind] = {n:mean([number(r,n+'_'+kind+'_error') for r in paired]) for n in ('old','new')}
    unpaired = [r for r in rows if r['paired']=='False']
    unpaired_pupil = [r for r in unpaired if r['old_pupil_error']]
    reduction = sum(number(r,'old_pupil_error')-number(r,'new_pupil_error') for r in unpaired_pupil)
    total_reduction = 88*(result['groups']['validation']['old']['center_error']['mean']-result['groups']['validation']['new']['center_error']['mean'])
    supplemental['unpaired_pupil_fraction_of_center_reduction'] = reduction/total_reduction
    common = [r for r in paired if r['old_angular_error_deg'] and r['new_angular_error_deg']]
    supplemental['common_angular'] = {'count':len(common), **{n:mean([number(r,n+'_angular_error_deg') for r in common]) for n in ('old','new')}}
    supplemental['scaled_pool_raw_mean'] = {n:mean([number(r,n+'_vector_error') for r in paired if r['iris_radius']]) for n in ('old','new')}
    supplemental['top3_normalized_net_change_fraction'] = sum(number(r,'normalized_regression') for r in normalized[:3])/result['normalized_sum_change']
    supplemental['framing'] = {}
    for group in ('old_train','added_train','validation'):
        subset = [r for r in allrows if r['group']==group]
        images = {r['image']:r for r in subset}
        ratios = [json.loads(r['source_size'])[0]/json.loads(r['source_size'])[1] for r in images.values()]
        supplemental['framing'][group] = {'images':len(images),'aspect_median':statistics.median(ratios),
            'aspect_min':min(ratios),'aspect_max':max(ratios),
            'mean_source_sigma_x_px':mean([2.5/json.loads(r['letterbox'])[0] for r in subset])}
    with (out/'supplemental_analysis.json').open('x', encoding='utf-8') as f:
        json.dump(supplemental,f,indent=2)
    sections = []
    def section(title, body):
        sections.append(f'## {len(sections)+1}. {title}\n\n'+body.strip()+'\n')
    section('Executive Summary', f'''
**FACT:** independently reproduced all three means on identical 23 validation images; there is no sample/radius substitution.

**OBSERVATION:** {100*reduction/total_reduction:.2f}% of the total center-error reduction comes from two pupil targets with hidden reflexes. Those eyes do not enter vector evaluation. On the actual 42 paired eyes, pupil mean worsens 3.676274 → 3.890417 px, reflex improves 2.205184 → 1.913900 px, and paired-center mean improves only 2.940729 → 2.902159 px.

**OBSERVATION:** paired pupil MSE increases 18.881934 → 28.629380 px²; vector magnitude error increases and several new pupil predictions approach the marked reflex. Exact zero predicted vectors with nonzero GT rise 1 → 5 on validation and 3 → 20 on original training eyes. Reflex is not globally worse.

**FACT:** all 25 ROI copies match source pixels, offsets and coordinate round-trips. No differential coordinate/evaluation bug found.

**HYPOTHESIS:** added near-coincident targets, new framing and independent heatmap supervision could change the pupil prior. Run backend and update budget differ; **INSUFFICIENT EVIDENCE** to attribute the learned difference solely to the 25 images or to incorrect annotation.

**Decision:** retain `eye_crop_192_v1` and its bound classifier. Added-25 is a research candidate. Do not continue the identical configuration merely to search for a better validation number.
''')
    body = table(['Property','Previous','Added-25'],[
        ['Architecture / input','tiny_unet_eye_v3 / 192','same'],['Train images / crops','109 / 218','134 / 268'],
        ['Validation','23','same 23 complete records'],['Epochs / seed / batch','40 / 42 / 8','40 / 42 / 8'],
        ['Best checkpoint epoch','34','35'],['Training backend','CUDA','CPU'],['Audit inference','CPU, two threads','same'],
        ['Optimizer','Adam lr=1e-3','same'],['Loss','spatial heatmap CE + 0.1 visibility CE','same'],
        ['Total optimizer updates','1120','1360 (+21.43%)'],['Updates through selected epoch','952','1190'],
        ['Excluded image','normal_115 crop conflict','same'],['Selection','raw validation vector mean','same']])
    body += 'Verified in '+link('scripts/hirschberg_eye_localizer.py',17)+', '+link('scripts/hirschberg_eye_localizer.py',135)+', '+link('scripts/hirschberg_eye_localizer.py',154)+' and '+link('scripts/hirschberg_localizer.py',65)+'. Gaussian sigma is 2.5 input pixels; both point channels have equal heatmap weight. No augmentation, explicit vector loss, LR schedule or deterministic CUDA settings are present.\n\n'
    body += 'Same seed does not isolate backend, shuffle length or minibatch/update differences. Historical configs do not record source-code hashes or RNG snapshots; exact training replay is not guaranteed. Checkpoint parameter shapes and current prediction paths were inspected.\n\n'
    for n in ('old','new'):
        body += n+' SHA256: `'+result['checkpoint_metadata'][n]['sha256']+'`.\n\n'
    body += 'Reproduce read-only diagnostics in a new output folder:\n\n```powershell\n.\\.venv312\\Scripts\\python.exe scripts/audit_added25_vector_regression.py --output research/hirschberg_localization/audits/NEW_AUDIT_FOLDER\n```\n\nFinal diagnostics are v2. v1 is preliminary; v2 corrects tuple-valued CSV serialization in the new audit script only. Neither audit changed model code or trained weights.'
    section('Experiment Reproduction', body)
    s = result['groups']['validation']
    section('Previous vs Added-25 Metrics', table(['Metric','Coverage','Previous','Added-25'],[
        [label,n,fmt(s['old'][key]['mean']),fmt(s['new'][key]['mean'])] for label,key,n in (
        ('All visible centers','center_error',88),('All visible pupils','pupil_error',44),
        ('All visible reflexes','reflex_error',44),('Vector error','vector_error',42),
        ('Magnitude error','magnitude_error',42),('Vector / iris radius','normalized_vector_error',29))])+
        'Raw vector P90 rises 7.675398 → 9.428090 px while median falls 3.289560 → 3.250801 px. Normalized P90 falls 0.525269 → 0.495119, while normalized mean and median increase. Regression is not uniform across every eye or statistic. These are development localization errors, not clinical accuracy.')
    body = 'Full '+artifact('validation_per_eye.csv')+' has 46 eye rows, including four incomplete pairs. It contains image/subject/OD–OS, GT P/R, old/new P/R, signed and scalar point errors, old/new vectors, vector/magnitude/angular errors, radius, normalized errors, GT/predicted visibility, source dimensions and crop/letterbox transforms. Missing GT remains null.\n\n'
    body += artifact('validation_per_point.csv')+' covers 92 targets for each model. '+artifact('all_development_per_eye.csv')+' also contains original train and added train diagnostics.\n\n'
    body += table(['Subset','Points','Old mean center','New mean center'],[
        ['Paired geometry pool',84,fmt(result['paired_center']['old']['mean']),fmt(result['paired_center']['new']['mean'])],
        ['Remaining visible points',4,fmt(result['unpaired_center']['old']['mean']),fmt(result['unpaired_center']['new']['mean'])]])
    body += table(['Existing label','Paired eyes','Old vector','New vector','Old normalized','New normalized'],[
        [label,g['paired'],fmt(g['old']['vector_error']['mean']),fmt(g['new']['vector_error']['mean']),
         fmt(g['old']['normalized_vector_error']['mean']),fmt(g['new']['normalized_vector_error']['mean'])] for label,g in result['by_class'].items()])
    body += '22 eyes regress, 18 improve, 2 tie. Existing class/source labels are used descriptively; none are inferred for the 25 new images. Small class subsets are not independent clinical benchmarks.'
    section('Per-eye Error Analysis',body)
    def ranking(items):
        return table(['Rank','Subject / eye','Image','Old vector','New vector','Delta'],[
            [i+1,r['subject_id']+' / '+r['eye'].upper(),Path(r['image']).name,fmt(number(r,'old_vector_error')),
             fmt(number(r,'new_vector_error')),fmt(number(r,'vector_regression'))] for i,r in enumerate(items)])
    body = 'Ranking unit is image/eye; one subject can appear twice. Raw and normalized rankings differ.\n\n'+ranking(reg)
    body += 'Top-10 regression sum=46.970036 px; total net change over 42 eyes=+15.227578 px. Improvements elsewhere offset the top regressions. '+artifact('top10_regression.csv')+', '+artifact('top10_regression_sheet.png')+', '+artifact('top10_regression_focused.png')+'.\n\n'
    oldsnapshot = json.loads((resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eye_crop_192_v1/development_snapshot.json')).read_text(encoding='utf-8'))
    metadata = {r['relative_path']:r for r in oldsnapshot}
    for i,r in enumerate(reg):
        body += f'### {i+1}. {r["subject_id"]}, {r["eye"].upper()}\n\n'
        body += f'Image `{r["image"]}`. GT P={xy(r["gt_pupil"])} R={xy(r["gt_reflex"])}; OLD P={xy(r["old_pupil"])} R={xy(r["old_reflex"])}; NEW P={xy(r["new_pupil"])} R={xy(r["new_reflex"])}.\n\n'
        body += f'Pupil error {fmt(number(r,"old_pupil_error"))} → {fmt(number(r,"new_pupil_error"))}; reflex error {fmt(number(r,"old_reflex_error"))} → {fmt(number(r,"new_reflex_error"))} px. GT vector={xy(r["gt_vector"])}; OLD={xy(r["old_vector"])}; NEW={xy(r["new_vector"])}. Radius={r["iris_radius"] or "unavailable"}; normalized error {fmt(number(r,"old_normalized_vector_error"))} → {fmt(number(r,"new_normalized_vector_error"))}.\n\n'
        body += f'Crop `{r["eye_crop"]}`; letterbox `(sx,sy,left,top)={r["letterbox"]}`; stored source size `{r["source_size"]}`. GT both visible, `{r["orientation"]}`; main reflex status `{metadata[r["image"]]["reflex_status"][r["eye"]]}`. Notes: `{metadata[r["image"]].get("notes") or "none"}`. Both predictions visible.\n\n'
        pdelta=number(r,'new_pupil_error')-number(r,'old_pupil_error')
        rdelta=number(r,'new_reflex_error')-number(r,'old_reflex_error')
        body += f'**OBSERVATION:** pupil scalar error changes {pdelta:+.3f} px; reflex changes {rdelta:+.3f} px. '
        if math.hypot(*json.loads(r['gt_vector']))<1e-8:
            body += 'GT centers coincide; OLD shared error cancels, NEW predictions separate despite smaller individual errors. This does not make the GT automatically wrong. '
        elif pdelta>1:
            body += 'Pupil moves farther from its annotated GT and dominates this local regression. '
        else:
            body += 'Relative error directions/cancellation change, which scalar center errors alone do not describe. '
        body += '**HYPOTHESIS:** changed pupil/glint prior or image context may explain some shifts. Overlay proximity is not a causal feature analysis or proof of incorrect annotation. '+artifact(f'regression_focus_{i+1:02}.png')+'.\n\n'
    section('Top Regression Samples',body)
    section('Top Improvement Samples',ranking(imp)+artifact('top10_improvement.csv')+'; '+artifact('top10_improvement_sheet.png')+'. All coordinates, annotations and transforms are in the full table. New model improves real vector cases, not every eye regresses. Visualization-only focused crops must not become GT-dependent training crops.')
    body = 'All 44 visible pupils improve in mean, 5.080014 → 3.914663 px. The paired 42-eye pool instead worsens 3.676274 → 3.890417 px; paired MSE rises 18.881934 → 28.629380 px². This separates population effects from pupil-tail behavior.\n\n'
    body += table(['Image / subject / eye','Old pupil','New pupil','GT reflex'],[
        [Path(r['image']).name+' / '+r['subject_id']+' / '+r['eye'],fmt(number(r,'old_pupil_error')),fmt(number(r,'new_pupil_error')),r['gt_reflex_visibility']] for r in unpaired_pupil])
    body += f'Those two pupil improvements total {reduction:.6f} px, versus {total_reduction:.6f} px reduction over all 88 points ({100*reduction/total_reduction:.2f}%). Two remaining unpaired reflexes in esotropia_brandon_108 are unchanged.\n\n'
    body += 'Largest paired pupil increases: nolan OS +12.215 px, hudson OD +9.104 px, hudson OS +6.277 px. Existing esotropia visible-pupil mean rises 4.341807 → 6.733667 px. Measurements are relative to stored GT, not proof that every optical center was independently annotated correctly.'
    section('Pupil Error Analysis',body)
    section('Reflex Error Analysis','All-visible reflex mean improves 2.214118 → 1.936074; paired mean improves 2.205184 → 1.913900 px and paired MSE 7.824926 → 5.414907 px². P90 improves 3.515837 → 2.810275 px. There are individual regressions, but not global reflex deterioration.\n\nTraining/inference channel order is consistently `(pupil, reflex)` per eye, and vector subtraction is reflex minus pupil. No channel-index or OD/OS pairing bug found. Swapped-assignment-distance gains in the CSV are ambiguity diagnostics only; they are not applied or proof of actual head swapping. Do not first increase reflex loss weighting on the unsupported premise that the whole reflex head got worse.')
    body = 'With `eP=Ppred−Pgt`, `eR=Rpred−Rgt`, vector error is `eR−eP`:\n\n`E|eR−eP|² = E|eP|² + E|eR|² − 2 E(eP·eR)`.\n\n'
    body += table(['Paired component, px²','Old','New'],[[k,fmt(result['cancellation']['old'][k]),fmt(result['cancellation']['new'][k])] for k in ('pupil_mse','reflex_mse','mean_error_dot_product','vector_mse','identity_residual')])
    body += 'Decomposition of change: pupil MSE +9.747446, reflex MSE −2.410019, dot-product/cancellation term +0.677122, net vector MSE +8.014549. Pupil tails dominate. A claim that covariance alone explains everything is not supported (centered covariance is distinct from the uncentered dot product).\n\n'
    body += 'Magnitude error rises 2.847249 → 3.645665 px. Exact zero predicted vectors with nonzero GT increase 1→5 on validation, 3→20 on original training eyes. This measures near-coincident predictions, not disease.\n\n'
    body += f'Angle is undefined for zero GT or prediction. Old coverage=40, new=36; direct means across those different sets are unfair. On common {len(common)} eyes, direction error is {fmt(supplemental["common_angular"]["old"])} → {fmt(supplemental["common_angular"]["new"])} degrees. Pixel-vector direction is **not clinical deviation angle**, and near-zero vectors have unstable directions.'
    section('Vector Error Analysis',body)
    body = 'Same 29 accepted scale-reviewed eyes, image hashes and radii for both models. Radius is Euclidean endpoint diameter / 2 in the same stored source pixels. No automatic radius or imputation. Per-eye `vector_error/radius` is averaged; this is not division of a group mean by a mean radius.\n\n'
    body += f'Raw vector mean within this 29-eye pool: {fmt(supplemental["scaled_pool_raw_mean"]["old"])} → {fmt(supplemental["scaled_pool_raw_mean"]["new"])} px (+22.47%), versus +9.00% in the full 42-eye pool. Per-eye radius weights then yield +27.15% normalized mean. Coverage/weighting explain the percentage difference without a denominator bug.\n\n'
    body += table(['Subject / eye','Radius px','Normalized regression'],[[r['subject_id']+' / '+r['eye'],fmt(number(r,'iris_radius')),fmt(number(r,'normalized_regression'))] for r in normalized[:10]])
    body += f'Noah OS, grace OS, claire OD contribute {100*supplemental["top3_normalized_net_change_fraction"]:.2f}% of net normalized sum change; small radii amplify their raw regressions. Hudson OS lacks scale, so it is absent. '+artifact('normalized_regressions.csv')+'. All new images lack reviewed radius; no normalized new-source claim is made.'
    section('Iris-normalized Error Analysis',body)
    body = '''1. Original image → human ROI: decoded RGB pixels copied, `(x0,y0)` subtracted from points. Added copies only; validation uses unchanged old stored images.
2. Stored bilateral image → half-eye crop: midpoint `width//2`, anatomical eye chosen with mirrored flag; canonical right-half flip `crop_width−1−x`.
3. Aspect-preserving letterbox, **not stretching**: factor=min(192/w,192/h), rounded resized dimensions, centered padding; separate actual sx/sy retained.
4. GT Gaussian targets use the same crop flip, scaling and padding.
5. Two-channel CNN heatmaps → spatial softmax → argmax → `(flat % 192, flat // 192)`.
6. Inverse padding/scale → inverse flip → half-crop origin. Output is in stored-image coordinates.
7. For an added original portrait, recover original coordinates by adding its source offset. Validation has no added-ROI offset.
8. Subtract same-coordinate centers; translations cancel. Radius, if available, belongs to the same pixel scale.

'''
    body += 'Code: '+', '.join(link(p,l) for p,l in (
        ('scripts/prepare_hirschberg_additional_training.py',14),('scripts/prepare_hirschberg_additional_training.py',58),
        ('research/hirschberg_localization/eye_crops.py',5),('research/hirschberg_localization/eye_crops.py',18),
        ('scripts/hirschberg_localizer.py',15),('scripts/hirschberg_localizer.py',27),
        ('scripts/hirschberg_eye_localizer.py',40),('research/hirschberg_localization/geometry.py',6)))+'.\n\n'
    body += f'25/25 ROI copies are pixel exact; all source-offset residuals <1e-8 px; maximum complete development round-trip residual={result["roundtrip_max_residual"]:.3g} px. Odd-width/mirrored inverse tests pass. No x/y, width/height, sx/sy swap, doubled offset or canonical off-by-one found in the implemented contract.\n\n'
    body += 'Integer argmax quantization is a shared limitation and scales with 1/sx,1/sy. Algebraic round-trip does not independently calibrate optical subpixel centers against Pillow pixel-center resampling conventions: **INSUFFICIENT EVIDENCE** for a resampling-phase cause; test in a separate phantom experiment before changing offsets. Both models have identical validation decoding.\n\nInference expects already bilateral eye crops; it does not automatically consume an original portrait human ROI. Running a portrait JPG directly with --bilateral-crop-confirmed would violate the contract. The audit used correct stored crops; this interface limitation did not cause the regression.'
    section('Coordinate Transformation Audit',body)
    body = 'Structural checks: 25 distinct declared IDs and source SHA256s; no exact source-byte matches to 589 original images; 25 pixel-exact ROIs; points inside correct half-crops; 100 visible targets. Owner confirmed 25 people and three coincident OD pairs (an, cuong, tu). tu differs from esotropia_tu_06. No annotation edits were made. Byte hashes and owner IDs do not rule out perceptual duplicates or undisclosed cross-source identities; no biometric identity inference was attempted.\n\nAll records say frontal/unmirrored and primary reflex identified. Capture protocol, physical mirror state, primary light source and second-reviewer point reliability are not independently established. Coincident centers alone are not wrong. **INSUFFICIENT EVIDENCE** to call the 25 annotations wrong or infer disease labels.\n\n'
    body += table(['Group','Paired eyes','Median GT separation, heat px','Below 1 heat px','GT coincidence'],[
        [g,result['target_distribution'][g]['separation_heat_px']['count'],fmt(result['target_distribution'][g]['separation_heat_px']['median']),result['target_distribution'][g]['separation_below_1_heat_px'],result['target_distribution'][g]['coincident_eyes']] for g in ('old_train','added_train','validation')])
    body += 'Near-coincident target frequency shifts: added 17/50=34% versus old train 18/212=8.49%; exact coincidence 3/50 versus 2/212. Added mean separation is 4.123968 heat pixels, so the whole batch does not collapse. These are geometry distributions, not disease distributions.\n\n'
    body += table(['Group','Median bilateral aspect','Aspect range','Mean source x sigma px'],[
        [g,fmt(v['aspect_median']),f'{v["aspect_min"]:.3f}–{v["aspect_max"]:.3f}',fmt(v['mean_source_sigma_x_px'])] for g,v in supplemental['framing'].items()])
    body += 'Seven source portraits became manually selected eye bands; 18 sources are screenshot eye crops. New median aspect 2.715 versus old 1.0; new range 2.582–7.026. These are framing/QC candidates, not a validated too-wide/too-tight cutoff. Fixed sigma=2.5 input pixels naturally corresponds to different source pixel scales. No new iris scale exists to quantify iris-relative framing. '+artifact('added25_data_quality.csv')+' retains every ROI, pixel comparison, offset residual and geometric label statistic.'
    section('Data Quality Audit',body)
    body = 'Identical 23 records, half-crops, letterbox, orientation, decoding, coordinate units, GT masking and scale log. Per-eye vector errors and all published means reproduce within 1e-8 using the same CPU inference backend. No model-dependent exclusion or denominator substitution.\n\n'
    body += 'Benchmark centers are GT-visible points; vectors require both GT-visible centers. Predicted visibility/in-image does **not** filter benchmark vectors; it is reported separately. Inference geometry uses predicted visible + in-image gating. Those two semantics are shared by both models, not a differential evaluation bug. Visibility uses three-class argmax, no confidence threshold.\n\nBoth confusion matrices, true rows/predicted columns visible–occluded–not_visible: `[[88,0,0],[2,0,0],[2,0,0]]`. All 92 predictions are visible; four hidden GT targets are falsely visible in both. Shared QC weakness, not an explanation of the metric change.\n\n'
    body += 'Sources: '+link('scripts/benchmark_hirschberg_geometry.py',14)+', '+link('research/hirschberg_localization/geometry.py',44)+', '+link('scripts/hirschberg_eye_localizer.py',103)+'.\n\n'
    body += 'No train/validation/test overlap by declared identity, stored-image hash or added source hash; same validation/test manifest rows. No test inference in this audit or the two per-eye experiments. Cross-source person independence is owner-supplied, not independently proven.\n\nHistorical qualification: '+link('research/hirschberg_localization/runs/pilot_v2/REPORT.md',9)+' already documents evaluation of 23 test images for the earlier bilateral model. Therefore “never evaluated anywhere in this project” is incorrect; “not evaluated for these audited per-eye models” is correct. This audit did not consume historical test predictions.\n\nEvaluation is fair for these checkpoints, but attribution solely to +25 data is confounded by CPU/CUDA, update counts, shuffling and selected epoch. Development validation reused for selection cannot be clinical accuracy.'
    section('Evaluation Fairness Audit',body)
    body = '**HIGH-confidence proximal explanation:** population mismatch plus pupil-tail/magnitude regression on actual paired eyes. Reflex improves on average; same-radius weighting exposes smaller-iris outliers.\n\n**HYPOTHESIS:** independent heatmap supervision has no direct penalty on relative vector. Added framing and more near-coincident labels may change pupil/glint prior. Several outlier pupils approach the marked reflex; this coordinate observation does not reveal internal features or prove the cause. Backend/update confounds and one seed prevent causal attribution.\n\nTraining resubstitution (not independent generalization):\n\n'
    body += table(['Group','Old center','New center','Old vector at heat scale','New vector at heat scale'],[
        [g,fmt(result['groups'][g]['old']['center_error']['mean']),fmt(result['groups'][g]['new']['center_error']['mean']),fmt(result['groups'][g]['old']['vector_error_heat_px']['mean']),fmt(result['groups'][g]['new']['vector_error_heat_px']['mean'])] for g in ('old_train','added_train','validation')])
    body += 'New model strongly fits added train images; original-train vector mean changes little. **INSUFFICIENT EVIDENCE** for added-source overfitting on unseen people: all 25 are train-only, with no same-source held-out group.\n\nPupil heatmap entropy 5.433412→5.090383 nats; reflex 5.143683→4.767909, peak probability rises. Sharper maps are observed, not calibrated accuracy. '+artifact('heatmap_diagnostics.csv')+'. The audit calculated centroid statistics but did not change inference decoder.\n\nOnly best.pt is saved: trainer overwrites its own best weights when validation improves, with no per-epoch weight archive. Nonbest-epoch pupil/reflex comparisons cannot be reconstructed; **INSUFFICIENT EVIDENCE**. Scalar history is available:\n\n'
    body += table(['Epoch','Old vector','New vector','Old center','New center'],[
        [e,fmt(result['history']['old'][e-1]['val_vector_error_px']),fmt(result['history']['new'][e-1]['val_vector_error_px']),fmt(result['history']['old'][e-1]['val_center_error_px']),fmt(result['history']['new'][e-1]['val_center_error_px'])] for e in (1,9,13,20,28,30,34,35,40)])
    body += 'Added-25 never beats old best 4.027541 in recorded history. Epoch-30 vector spike=28.789525, recovering next epoch: scalar instability observed, cause unproven. '+artifact('training_history_comparison.png')+'. No replay training was performed to invent missing checkpoints.'
    section('Root Cause Analysis',body)
    section('Confidence Level for Each Root Cause',table(['Claim','Status/confidence','Evidence or missing control'],[
        ['Center summary dominated by unpaired pupils','FACT / HIGH','94.90% error-sum reduction'],
        ['Paired pupil tail and magnitude worsen','OBSERVATION / HIGH','MSE identity, per-eye tables, overlays'],
        ['Uniform reflex degradation','NOT SUPPORTED / HIGH','mean/MSE/P90 improve'],
        ['More predicted zero vectors','OBSERVATION / HIGH','1→5 validation, 3→20 original train'],
        ['New labels caused this learned tendency','HYPOTHESIS / MEDIUM','target shift; no matched ablation'],
        ['Framing caused regression','HYPOTHESIS / MEDIUM','aspect shift; no isolated ROI control'],
        ['Annotations wrong','INSUFFICIENT EVIDENCE','owner-confirmed, no second-reviewer study'],
        ['ROI/axis/flip bug','NOT FOUND / HIGH within contract','pixel exact, inverse/reproduction tests'],
        ['Subpixel phase root cause','INSUFFICIENT EVIDENCE','shared code; phantom study missing'],
        ['Changed iris or visibility filtering','NOT SUPPORTED / HIGH','same denominators/masks/confusion'],
        ['Backend/update budget caused difference','HYPOTHESIS / LOW–MEDIUM','actual difference, effect not isolated'],
        ['New-source overfitting on unseen people','INSUFFICIENT EVIDENCE','no added-source holdout'],
        ['No undisclosed identity leakage','INSUFFICIENT EVIDENCE','IDs/hashes disjoint; no independent identity audit']]))
    body = '''Proposals only; none trained or deployed during this audit.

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
'''
    section('Recommended Next Experiments',body)
    section('Safety / No-change Guarantee',f'Before/after SHA256: **{result["protected_file_count"]} protected files, 0 changes**. Scope includes both full experiment folders, current classifier folder, original/derived added images, source JSONLs/scales, audited pipeline code, 589 original dataset images and legacy protected files. '+artifact('protected_before.json')+' stores the manifest.\n\nNew diagnostic scripts/tests, audit folders and this report only. No retraining, installation, image/annotation edits, classifier invocation with new points, deletion or runtime changes. 23 targeted mathematical/coordinate tests pass. Classifier binding guard remains at '+link('scripts/hirschberg_geometry_classifier.py',56)+'. File integrity is not a clinical correctness certificate.')
    section('Final Recommendation','''1. Center mean giảm chủ yếu do hai pupil ngoài tập vector. Trong tập paired, pupil tail và vector magnitude xấu hơn dù reflex tốt hơn.
2. Không: reflex không xấu đi về trung bình. Một số outlier reflex tồn tại, nhưng pupil là thành phần tăng lỗi chính.
3. Chưa thấy lỗi differential coordinate/evaluation. Shared quantization/QC/subpixel limitations chưa có bằng chứng để sửa runtime.
4. 25 ảnh không có lỗi structural offset/hash/eye-half. Có target/framing shift và thiếu independent annotation/capture/scale validation; chưa thể kết luận annotation sai.
5. Không nên tiếp tục nguyên cấu hình để săn validation. Giữ candidate để ablation có kiểm soát.
6. Tiếp theo E0 kiểm soát backend/update budget, rồi E1 vector-aware loss và E2 sampling ở run riêng; chưa triển khai code changes cho runtime.
7. Có: giữ eye_crop_192_v1 và classifier hiện tại; chỉ xét thay sau evidence geometry nhất quán và kiểm định độc lập phù hợp.
''')
    assert len(sections)==18
    text='# ADDED-25 VECTOR REGRESSION AUDIT\n\nNgày 2026-10-05, Asia/Bangkok. FACT: xác minh code/data; OBSERVATION: kết quả đo/overlay; HYPOTHESIS: cơ chế chưa kiểm chứng. INSUFFICIENT EVIDENCE: thiếu dữ liệu/control. Không clinical accuracy hay disease inference.\n\n'+'\n'.join(sections)
    with report_path.open('x',encoding='utf-8') as f:
        f.write(text)
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for n,label in (('old','Previous: CUDA train'),('new','Added-25: CPU train')):
        hist=result['history'][n]
        axes[0].plot([h['epoch'] for h in hist],[h['val_vector_error_px'] for h in hist],label=label)
        axes[1].plot([h['epoch'] for h in hist],[h['val_center_error_px'] for h in hist],label=label)
    axes[0].set(title='Validation vector error',xlabel='Epoch',ylabel='Source pixels')
    axes[1].set(title='Validation center error',xlabel='Epoch',ylabel='Source pixels')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(out/'training_history_comparison.png',dpi=150);plt.close(fig)
    # Recheck all previously protected bytes after report/chart rendering.
    before=json.loads((out/'protected_before.json').read_text(encoding='utf-8'))
    changed=[p for p,digest in before.items() if sha(resolve_workspace_path(ROOT/p))!=digest]
    assert not changed
    with (out/'final_integrity.json').open('x',encoding='utf-8') as f:
        json.dump({'protected_files':len(before),'changed':changed,'report_sections':18},f,indent=2)
    print(json.dumps({'report':str(report_path),'sections':len(sections),'characters':len(text),
                     'unpaired_pupil_share_percent':100*reduction/total_reduction,'protected_changed':changed},ensure_ascii=False))


if __name__=='__main__':
    main()
