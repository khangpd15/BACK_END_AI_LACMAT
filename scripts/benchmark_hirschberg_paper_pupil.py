"""Frozen HSV pupil-refinement benchmark; model/runtime/classifier unchanged."""
import copy
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from collections import Counter
from research.hirschberg_localization.data import ROOT,sha,image_path,latest
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,to_source
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import predict_eyes
from scripts.hirschberg_paper_pupil_refinement import refine
from scripts.audit_hirschberg_localization_errors import paired_errors
from scripts.hirschberg_label_only_pilot import decision,primary_bootstrap,MODEL,PRIOR

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
PREVIOUS=BASE/'runs/label_only_seed31415_v1'
OUT=BASE/'audits/paper2023_pupil_refinement_v1'
PAPER=Path('D:/A-new-method-based-on-deep-learning-and-image-proces_2023_Photodiagnosis-and.pdf')
PROTOCOL=BASE/'PAPER2023_PUPIL_REFINEMENT_PROTOCOL.md'


def main():
    if OUT.exists():raise ValueError('New output required')
    import torch
    from PIL import Image
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    protected=json.loads((PREVIOUS/'protected_before.json').read_text())
    for path in PREVIOUS.rglob('*'):
        if path.is_file():protected[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (PAPER,PROTOCOL,Path(__file__),resolve_workspace_path(ROOT/'scripts/hirschberg_paper_pupil_refinement.py')):
        key=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path);protected[key]=sha(path)
    check=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not check()
    rows=[r for r in json.loads((PRIOR/'development_snapshot.json').read_text()) if r['split']=='val'];assert len(rows)==23
    scales=latest(PRIOR/'scale_snapshot.jsonl')
    OUT.mkdir(parents=True)
    config={'model_sha256':sha(MODEL),'paper_sha256':sha(PAPER),'protocol_sha256':sha(PROTOCOL),'source_sha256':sha(Path(__file__)),
            'refiner_sha256':sha(resolve_workspace_path(ROOT/'scripts/hirschberg_paper_pupil_refinement.py')),'snapshot_sha256':sha(PRIOR/'development_snapshot.json'),
            'scales_sha256':sha(PRIOR/'scale_snapshot.jsonl'),'primary':'corrected_minus_original','trained':False,'test_used':False,'fullface12_used':False}
    (OUT/'config.json').write_text(json.dumps(config,indent=2));(OUT/'protected_before.json').write_text(json.dumps(protected,indent=2))
    c=torch.load(MODEL,map_location='cpu',weights_only=True);assert c['size']==192 and c['architecture']=='tiny_unet_eye_v3'
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(c['state_dict']);model.eval()
    modes=('original','uncorrected','corrected');points={m:[] for m in modes};eyes={m:[] for m in modes};qc=[]
    for row in rows:
        assert sha(image_path(row['relative_path']))==row['image_sha256']
        with Image.open(image_path(row['relative_path'])) as im:image=im.convert('RGB')
        original=predict_eyes(model,image,row['orientation'],192,torch,'cpu');scale=scales.get(row['relative_path'])
        for eye in ('od','os'):
            crop,t=crop_eye(image,eye,row['orientation']);p,r=original[eye+'_pupil'],original[eye+'_reflex'];sx,sy,*_=p['letterbox_transform']
            predictions={m:copy.deepcopy(original) for m in modes}
            for mode in modes[1:]:
                if all(v['visibility']=='visible' and v['in_image'] for v in (p,r)):
                    xy,info=refine(crop,to_crop(p['peak_xy'],t),to_crop(r['peak_xy'],t),sx,sy,mode=='corrected')
                    if xy is not None:predictions[mode][eye+'_pupil']['peak_xy']=to_source(xy,t)
                else:info={'reason':'CNN_not_visible_or_out_of_crop'}
                qc.append({'image':row['relative_path'],'eye':eye,'mode':mode,**info})
            radius=radius_from_endpoints(scale['iris_endpoints'][eye+'_iris_left'],scale['iris_endpoints'][eye+'_iris_right'],image.width,image.height) if scale and scale['scale_valid'][eye] else None
            paired=all(row['points'][eye+'_'+k]['visibility']=='visible' for k in ('pupil','reflex'))
            for mode in modes:
                pred=predictions[mode]
                for k in ('pupil','reflex'):
                    gt=row['points'][eye+'_'+k];xy=pred[eye+'_'+k]['peak_xy']
                    points[mode].append({'image':row['relative_path'],'eye':eye,'kind':k,'paired':paired,'truth':gt,'prediction':xy,
                                         'error_px':math.dist(gt['xy'],xy) if gt['visibility']=='visible' else None})
                if paired:
                    pp,rr=pred[eye+'_pupil'],pred[eye+'_reflex'];gtp,gtr=(row['points'][eye+'_'+k]['xy'] for k in ('pupil','reflex'))
                    errors=paired_errors(pp['peak_xy'],rr['peak_xy'],gtp,gtr)
                    eyes[mode].append({'image':row['relative_path'],'eye':eye,'subject_id':row['subject_id'],'source':row['relative_path'].split('/')[0],
                        'pupil_error':math.dist(pp['peak_xy'],gtp),'reflex_error':math.dist(rr['peak_xy'],gtr),
                        'normalized_vector_error':errors['vector_error']/radius if radius else None,
                        'predicted_visible_pair':all(v['visibility']=='visible' and v['in_image'] for v in (pp,rr)),**errors})
    metrics={}
    for mode in modes:
        es=eyes[mode];ps=points[mode]
        metrics[mode]={'pupil_paired_px':summarize([e['pupil_error'] for e in es]),'reflex_paired_px':summarize([e['reflex_error'] for e in es]),
            'vector_px':summarize([e['vector_error'] for e in es]),'vector_over_iris':summarize([e['normalized_vector_error'] for e in es if e['normalized_vector_error'] is not None]),
            'paired_centers_px':summarize([p['error_px'] for p in ps if p['paired'] and p['error_px'] is not None]),
            'unpaired_centers_px':summarize([p['error_px'] for p in ps if not p['paired'] and p['error_px'] is not None]),
            'visible_pairs':sum(e['predicted_visible_pair'] for e in es),
            'proposal_status':dict(Counter(q['reason'] for q in qc if q['mode']==mode)),
            'by_source':{s:summarize([e['normalized_vector_error'] for e in es if e['source']==s and e['normalized_vector_error'] is not None]) for s in sorted({e['source'] for e in es})}}
    old=json.loads((PRIOR/'retained_baseline_validation.json').read_text());assert abs(metrics['original']['vector_over_iris']['mean']-old['summary']['vector_error_over_iris_radius']['mean'])<1e-8
    assert all(m['vector_px']['count']==42 and m['vector_over_iris']['count']==29 for m in metrics.values())
    primary=primary_bootstrap({'paired_eyes':eyes['original']},{'paired_eyes':eyes['corrected']},rows)
    done={'metrics':metrics,'primary':primary,'decision':decision(primary),'model_promoted':False,'trained':False,'runtime_changed':False,
          'test_used':False,'fullface12_used':False,'protected_count':len(protected),'protected_changes':check()};assert not check()
    for name,data in [('points.json',points),('paired_eyes.json',eyes),('proposal_diagnostics.json',qc),('completion.json',done)]:
        (OUT/name).write_text(json.dumps(data,indent=2))
    lines=['# Paper2023 pupil refinement — fixed pilot','', '| Mode | Pupil paired px | Reflex px | Vector px | Vector/iris | Paired centers | Unpaired centers |', '|---|---|---|---|---|---|---|']
    for mode,m in metrics.items():lines.append('| '+mode+' | '+' | '.join(f'{m[k]["mean"]:.6f}' for k in ('pupil_paired_px','reflex_paired_px','vector_px','vector_over_iris','paired_centers_px','unpaired_centers_px'))+' |')
    lines+=['',json.dumps(primary,indent=2),'','Decision: '+done['decision']+'. No promotion. Primary corrected vs original. CI contains0 => no demonstrated gain; positive point estimate => no improvement. Not proof image-processing ideas useless.',
            '', 'Hybrid adaptation of pp5-7, not exact replication: CNN seed ROI replaces FaceMesh iris; fixed gates reject uncertain contours; reflex/visibility/CNN weights unchanged. No human GT or iris radius enters refinement. Scale is evaluation only. Not degree/prism calibration.',
            '', 'All42 paired eyes kept including fallbacks. No successes-only accuracy.46 proposal attempts per mode, diagnostics with rejection reasons in proposal_diagnostics.json. Source subgroup results in completion.json.',
            '', 'Paper uses88 strabismic patients and detection-success assessment, not comparable classifier accuracy or our pixel/normalized-error metric. Repeatedly viewed development validation, no clinical claim, no test/fullface12.',
            '', 'Source: supplied Karaaslan2023 PDF, DOI10.1016/j.pdpdt.2023.103805. Paper/protocol/model/code/data hashes in config.json; protected-before/after includes previous snapshots/models/reports.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(done,indent=2))


if __name__=='__main__':main()
