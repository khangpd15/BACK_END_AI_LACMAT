"""Verify portable checkpoint inference and publish aggregate development evidence."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / 'integrations/backend_resnet50_20261122'
RUN = ROOT / 'research/hirschberg_training/runs/runtime_upgrade_20261122_v1'
sys.path.insert(0, str(BACKEND))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    import torch
    from PIL import Image
    from research.resnet50_geometry_adapter import JointGeometryClassifier, circle_pupil_features, CLASSES
    torch.set_num_threads(1)
    records = read(RUN / 'runtime_records.json')
    val = [r for r in records if r['split'] == 'val']
    assert len(val) == 31 and len(records) == 125
    rows = [json.loads(line) for line in (ROOT / 'data/splits/hirschberg_602020_v1/val.jsonl').read_text().splitlines()]
    truth = {r['relative_path']: r for r in rows}
    manifest = {r['relative_path']: r for r in read(RUN / 'input_manifest.json')}
    local_path = ROOT / 'research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt'
    local = torch.load(local_path, map_location='cpu', weights_only=True)
    local_sha = hashlib.sha256(local_path.read_bytes()).hexdigest()
    plan = read(RUN / 'experiment_plan.json')
    selection = read(RUN / 'selection.json')
    results = read(RUN / 'comparison_results.json')
    validation = []
    # Reload all six exported states with the backend-native ResNet implementation.
    for result in results:
        ck = torch.load(RUN / result['checkpoint'], map_location='cpu', weights_only=True)
        adapter = JointGeometryClassifier(ck, local, result['feature_method'],
            localizer_sha256=local_sha, pupil_sha256=plan['pupil_sha256'], eye_roi_sha256=plan['eye_roi_sha256'])
        details = {r['relative_path']: r for r in read((RUN / result['checkpoint']).parent / 'val_predictions.json')}
        max_feature_error = max_score_error = 0.
        for row in val:
            with Image.open(manifest[row['relative_path']]['source']) as im:
                image = im.convert('RGB')
            tensor, geometry, _ = adapter.features(image, row['record'], manifest[row['relative_path']]['orientation'])
            column = 'geometry_circle48' if result['id'] == 'circle' else 'geometry_joint48'
            max_feature_error = max(max_feature_error, float((geometry - torch.tensor(row[column])).abs().max()))
            with torch.inference_mode():
                scores = adapter.model(tensor[None], ((geometry - adapter.mean) / adapter.std)[None]).softmax(-1)[0]
            expected = torch.tensor([details[row['relative_path']]['scores'][c] for c in CLASSES])
            max_score_error = max(max_score_error, float((scores - expected).abs().max()))
            assert CLASSES[int(scores.argmax())] == details[row['relative_path']]['prediction']
        print(json.dumps({'id':result['id'],'seed':result['seed'],'feature_error':max_feature_error,'score_error':max_score_error}),flush=True)
        # Saved predictions ran on CUDA; CPU kernels differ at sub-per-mille scale.
        # Class proposals must still match on every validation image.
        assert max_feature_error < 1e-5 and max_score_error < 1e-3
        validation.append({'id':result['id'],'seed':result['seed'],'val_images':31,
            'maximum_feature_absolute_error':max_feature_error,'maximum_score_absolute_error':max_score_error,
            'all_class_proposals_match':True,'strict_checkpoint_reload':True})
        print(json.dumps(validation[-1]), flush=True)
    # GT is read solely for the following localization error analysis, after inference.
    circle_errors, paired_joint_errors, joint_errors = [], [], []
    target_count = 0
    for row in val:
        annotations = truth[row['relative_path']]
        assert annotations['orientation'] == 'unmirrored'
        for offset, side in ((0,'od'),(24,'os')):
            target = annotations['targets'][side + '_pupil']
            if not target['coordinate_valid'] or target['visibility'] != 'visible':
                continue
            target_count += 1
            gt = target['xy']; joint = row['joint_landmarks_canonical'][side+'_pupil']
            je = math.dist(gt, joint) if joint is not None else None
            if je is not None: joint_errors.append(je)
            f = row['geometry_circle48'][offset:offset+4]
            if f[3]:
                circle_errors.append(math.dist(gt,[f[0]*annotations['width'],f[1]*annotations['height']]))
                if je is not None: paired_joint_errors.append(je)
    pupil = {'reference_visible_targets':target_count,'circle_measured':len(circle_errors),
             'circle_missing':target_count-len(circle_errors),'circle_mean_error_px':statistics.mean(circle_errors),
             'joint_measured':len(joint_errors),'joint_mean_error_px_all':statistics.mean(joint_errors),
             'joint_mean_error_px_same_circle_targets':statistics.mean(paired_joint_errors)}
    eligible = [r for r in val if r['record']['screening'].get('classifier_called')]
    original = {'images':len(val),'correct':sum(r['joint_seed42_prediction']['class_proposal']==r['reference_label'] for r in val),
        'same_eligible_images':len(eligible),'same_eligible_correct':sum(r['joint_seed42_prediction']['class_proposal']==r['reference_label'] for r in eligible),
        'same_eligible_nll':statistics.mean(-math.log(r['joint_seed42_prediction']['uncalibrated_model_scores'][r['reference_label']]) for r in eligible)}
    families = [{k:v for k,v in group.items() if k!='runs'} for group in selection['ranking']]
    # Explicit allowlist: no subject IDs, image hashes, source paths or individual predictions in Git.
    public = {'date':'2026-11-22','backend_base_commit':'32e54b3','decision':'DO_NOT_REPLACE_PRODUCTION',
        'train_images':94,'validation_images':31,'test_inference':False,'seeds':[42,123,2026],
        'legacy':selection['legacy'],'original_matched_checkpoint':original,'families':families,'pupil':pupil,
        'portable_validation':validation,'protected_hashes_verified':read(RUN/'completion.json')['protected_hashes_verified'],
        'trials':[{k:r[k] for k in ('id','seed','best_epoch','epochs_completed','metrics','technical',
                  'checkpoint_sha256','strict_reload_verified','gpu_peak_allocated_bytes','seconds','same_runtime_eligible')} for r in results],
        'limitations':['Development-exposed cohort, not independent TEST.',
            'Legacy classifier trained on overlapping historical images; conditional comparison is descriptive.',
            'Only 8 of 31 VAL images pass existing online ROI/input/capture/QC guards.',
            'Offline scores on all 31 images do not represent production coverage.',
            'Circle pupil confidence differs from joint heatmap entropy; hybrid was retrained with TRAIN-only normalization.',
            'Fresh controls use CPU-extracted features with tiny floating-point differences from historical GPU cache; historical seed metrics are context only.']}
    write(RUN/'portable_validation.json',validation)
    write(RUN/'aggregate_metrics.json',public)
    write(BACKEND/'reports/resnet50_geometry_20261122/aggregate_metrics.json',public)
    with (RUN/'comparison.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['family','seed','train_accuracy','val_accuracy','val_nll','eligible_correct','eligible_nll','epochs','seconds'])
        for r in results:
            writer.writerow([r['id'],r['seed'],r['metrics']['train']['accuracy'],r['metrics']['val']['accuracy'],r['metrics']['val']['nll'],
                r['same_runtime_eligible']['correct'],r['same_runtime_eligible']['nll'],r['epochs_completed'],r['seconds']])
    # A standalone figure remains with private training artifacts, not in the backend image.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    names=['Joint48','Joint48 + circle pupil']
    for ax,metric,title in ((axes[0],'accuracy','Offline VAL accuracy (31 images)'),(axes[1],'nll','Offline VAL NLL (lower is better)')):
        ordered=list(reversed(families))
        ax.bar(names,[g['aggregate']['val'][metric]['mean'] for g in ordered],
            yerr=[g['aggregate']['val'][metric]['std'] for g in ordered],capsize=5)
        ax.set_title(title);ax.tick_params(axis='x',labelsize=8)
    for r in results:
        history=read((RUN/r['checkpoint']).parent/'history.json')
        axes[2].plot([h['epoch'] for h in history],[h['val_nll'] for h in history],label=f"{r['id']} {r['seed']}")
    axes[2].set_title('Validation NLL by epoch');axes[2].set_xlabel('Epoch');axes[2].legend(fontsize=7)
    fig.tight_layout();fig.savefig(RUN/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps({'decision':public['decision'],'pupil':pupil,'original':original},indent=2))


if __name__=='__main__':
    main()
