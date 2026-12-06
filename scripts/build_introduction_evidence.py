"""Reproduce a descriptive, source-label-stratified audit for INTRODUCTION.md.

No training, threshold changes, manual landmark substitution, or capture assertions.
All outputs are isolated from the upload page's existing experiment store.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=resolve_workspace_path(ROOT/'reports/introduction_20261015_v1'))
    ap.add_argument('--per-stratum', type=int, default=3)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seed = 'intro-20261015-v1'
    specs = {
        'filtered': ('harschberg_data_detect', {'esotropia_harschberg':'esotropia', 'exotropia_harschberg':'exotropia', 'normal_harschberg':'normal'}),
        'pedseye': ('dataset_by_pedseye_manifest', {'esotropia_patient_before':'esotropia', 'exotropia_patient_before':'exotropia', 'normal_patient_minifest_after':'normal'}),
    }
    inventory, selected, seen = [], [], set()
    for source, (dataset, groups) in specs.items():
        for folder, label in groups.items():
            pool = []
            for path in sorted((resolve_workspace_path(ROOT/'data/raw'/dataset/folder)).iterdir()):
                if not path.is_file() or path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):
                    continue
                sha = digest(path)
                row = {'path':path.relative_to(ROOT).as_posix(), 'sha256':sha, 'source':source, 'source_label':label}
                inventory.append(row)
                pool.append(row)
            pool.sort(key=lambda r: hashlib.sha256((seed+':'+r['sha256']).encode()).hexdigest())
            count = 0
            for row in pool:
                if row['sha256'] in seen:
                    continue
                selected.append(dict(row, case_id=f'C{len(selected)+1:02d}'))
                seen.add(row['sha256'])
                count += 1
                if count == args.per_stratum:
                    break
    write(out/'manifest.json', {'seed':seed, 'selection':'first N unique SHA256 per source/class ordered by sha256(seed:source_sha256); no outcome selection',
                               'per_stratum':args.per_stratum, 'inventory':inventory, 'selected':selected})
    print(f'SELECTED {len(selected)} of {len(inventory)} source files', flush=True)
    import torch
    import cv2
    import numpy as np
    from scripts import hirschberg_real_screening_page as page
    from app.services.hirschberg_ai_service import predict_hirschberg, MODEL_PATH, ONNX_PATH
    page.STORE = out/'cases'
    page.STORE.mkdir()
    started = time.perf_counter()
    engine = page.Engine()
    print(f'ENGINE READY device={engine.device}', flush=True)
    cls_snapshot = json.loads((page.CLASS_RUN/'snapshot.json').read_text(encoding='utf-8'))
    train_hashes = {r['sha256'] for r in cls_snapshot['records']}
    protected = {str(p.relative_to(ROOT)):digest(p) for p in
                 [page.CLASS_RUN/'candidate_final.pt',page.PUPIL_DEPLOY_PATH,page.IRIS_PATH,
                  page.LOCAL_RUN/'final.pt',page.EYELID_RUN/'candidate_final.pt',MODEL_PATH,ONNX_PATH]}
    versions = {}
    for name in ('torch','numpy','opencv-python','mediapipe','scikit-learn','onnxruntime','Pillow'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    protocol = {'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'python':sys.version,
                'versions':versions,'device':engine.device,'model_info':engine.model_info,
                'input_mode':'kind=auto, orientation=auto, fixation=unknown; no metadata invented',
                'preview_role':'runtime mirror preview only; capture gates are NOT overridden',
                'independent_evaluation':False,'no_training':True,'protected_sha256':protected}
    write(out/'protocol.json',protocol)
    rows = []
    for index, row in enumerate(selected,1):
        path = resolve_workspace_path(ROOT/row['path'])
        result = dict(row, classifier_train_hash_overlap=row['sha256'] in train_hashes)
        start = time.perf_counter()
        try:
            raw = path.read_bytes()
            record = engine.process(raw,row['case_id']+path.suffix,orientation='auto',kind='auto',fixation='unknown')
            result['case_folder'] = 'cases/'+record['case_id']
            result['screening'] = record['screening']
            result['model_preview'] = record.get('model_preview')
            result['roi_source'] = record.get('roi_source')
            result['comparison'] = record['binocular_comparison']
            result['eyes'] = {}
            for side, e in record['eyes'].items():
                pupil,reflex,diameter = e.get('pupil'),e.get('reflex'),e.get('iris_diameter_px')
                measurement = None
                if pupil and reflex and diameter and diameter>0:
                    dx,dy = reflex[0]-pupil[0],reflex[1]-pupil[1]
                    measurement = {'dx_px':dx,'dy_px':dy,'radius_px':diameter/2,
                                   'dx_R':dx/(diameter/2),'dy_R':dy/(diameter/2),
                                   'distance_R':float(np.hypot(dx,dy)/(diameter/2))}
                result['eyes'][side] = {'measurement':measurement,'qc':e.get('reflex_qc'),
                                        'pupil':pupil,'reflex':reflex,'bbox':e.get('bbox'),
                                        'opening':e.get('opening_geometry')}
            image = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
            result['legacy_service'] = predict_hirschberg(image)
        except Exception as exc:
            result['error'] = type(exc).__name__+': '+str(exc)
            result['traceback'] = traceback.format_exc()
        result['elapsed_seconds'] = time.perf_counter()-start
        rows.append(result)
        write(out/'results.json',rows)
        print(f'{index}/{len(selected)} {row["case_id"]} {row["source"]}/{row["source_label"]} '
              f'{result.get("screening",{}).get("reason",result.get("error","OK"))} {result["elapsed_seconds"]:.1f}s',flush=True)
    statuses = Counter(r.get('screening',{}).get('status','ERROR') for r in rows)
    reasons = Counter(r.get('screening',{}).get('reason','none') for r in rows)
    qc = Counter(reason for r in rows for e in r.get('eyes',{}).values() for reason in (e.get('qc') or {}).get('reasons',[]))
    previews = [r for r in rows if (r.get('model_preview') or {}).get('class_proposal')]
    legacy = [r for r in rows if r.get('legacy_service',{}).get('status')=='PREDICTED']
    summary = {'N':len(rows),'inventory_files':len(inventory),'inventory_unique_sha256':len({r['sha256'] for r in inventory}),
               'source_class_counts':dict(Counter(r['source']+'/'+r['source_label'] for r in rows)),
               'statuses':dict(statuses),'screening_reasons':dict(reasons),'eye_qc_reasons':dict(qc),
               'classifier_train_exact_hash_overlap':sum(r['classifier_train_hash_overlap'] for r in rows),
               'frozen_roi_images':sum(r.get('roi_source')=='exact_SHA_matched_frozen_detector_CNN_ROIs' for r in rows),
               'preview_count':len(previews),'preview_source_label_matches':sum(r['model_preview']['class_proposal']==r['source_label'] for r in previews),
               'preview_mirror_sensitive':sum((r.get('model_preview') or {}).get('reason')=='mirror_sensitive_prediction' for r in rows),
               'legacy_statuses':dict(Counter(r.get('legacy_service',{}).get('status','ERROR') for r in rows)),
               'legacy_model_ids':dict(Counter(r.get('legacy_service',{}).get('modelId','none') for r in rows)),
               'legacy_predicted_count':len(legacy),'legacy_source_label_matches':sum(r['legacy_service']['predictedClass'].lower()==r['source_label'] for r in legacy),
               'errors':sum('error' in r for r in rows),'elapsed_seconds':time.perf_counter()-started,
               'independent_evaluation':False}
    changed = [p for p,sha in protected.items() if digest(resolve_workspace_path(ROOT/p))!=sha]
    source_changed = [r['path'] for r in selected if digest(resolve_workspace_path(ROOT/r['path']))!=r['sha256']]
    summary['changed_protected_artifacts'] = changed
    summary['changed_selected_sources'] = source_changed
    write(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__ == '__main__':
    main()
