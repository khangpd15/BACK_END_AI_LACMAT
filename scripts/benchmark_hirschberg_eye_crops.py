"""Frozen-policy independent eye bbox benchmark; no training or CNN inference."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from scripts.hirschberg_eye_bbox_review import SNAPSHOT
from scripts.verify_hirschberg_eye_bboxes import centers_inside


def overlap(proposal,reference):
    area=lambda b:max(0,b[2]-b[0])*max(0,b[3]-b[1])
    intersection=area([max(proposal[0],reference[0]),max(proposal[1],reference[1]),min(proposal[2],reference[2]),min(proposal[3],reference[3])])
    pa,ra=area(proposal),area(reference)
    if not pa or not ra:raise ValueError('Degenerate bbox')
    return {'iou':intersection/(pa+ra-intersection),'reference_coverage':intersection/ra,'area_ratio':pa/ra}


def padded_box(box,width,height,padding):
    x0,y0,x1,y1=box;dx=(x1-x0)*padding;dy=(y1-y0)*padding
    result=[max(0,math.floor(x0-dx)),max(0,math.floor(y0-dy)),min(width,math.ceil(x1+dx)),min(height,math.ceil(y1+dy))]
    return result if result[2]>result[0] and result[3]>result[1] else None


def assign_candidates(candidates,width):
    """No confidence or GT selection among multiple same-side candidates."""
    result={}
    for side in ('left','right'):
        selected=[b for b in candidates if ((b[0]+b[2])/2<width/2)==(side=='left')]
        result[side]={'bbox':selected[0] if len(selected)==1 else None,
                      'status':'detected' if len(selected)==1 else ('not_detected' if not selected else 'ambiguous_multiple'),
                      'candidate_count':len(selected)}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New output inside workspace required')
    qc=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/eye_bbox_pilot_qc_v1')
    protected=json.loads((qc/'protected_before.json').read_text())
    for p in qc.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    references=[json.loads(line) for line in (qc/'bbox_snapshot.jsonl').read_text().splitlines()]
    # Only path/eye/orientation used until proposals for all images have been frozen.
    targets=[{k:r[k] for k in ('relative_path','eye','orientation')} for r in references]
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    runtime={'opencv':cv2.__version__};mesh=None;mp_error=None
    try:
        import mediapipe as mp
        runtime['mediapipe']=mp.__version__
        mesh=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,refine_landmarks=True,min_detection_confidence=0.5,min_tracking_confidence=0.5)
        contours=[sorted({i for edge in edges for i in edge}) for edges in (mp.solutions.face_mesh.FACEMESH_LEFT_EYE,mp.solutions.face_mesh.FACEMESH_RIGHT_EYE)]
    except Exception as exc:mp_error=f'{type(exc).__name__}: {exc}'
    cascade_path=Path(cv2.data.haarcascades)/'haarcascade_eye.xml'
    cascade=cv2.CascadeClassifier(str(cascade_path))
    assert not cascade.empty()
    runtime['haar_model_sha256']=sha(cascade_path)
    proposals={};sizes={}
    try:
        for path in sorted({t['relative_path'] for t in targets}):
            with Image.open(image_path(path)) as source:rgb=np.array(source.convert('RGB'))
            h,w=rgb.shape[:2];sizes[path]=(w,h)
            boxes=cascade.detectMultiScale(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),scaleFactor=1.1,minNeighbors=5,minSize=(16,16))
            haar=assign_candidates([[int(x),int(y),int(x+bw),int(y+bh)] for x,y,bw,bh in boxes],w)
            for v in haar.values():
                if v['bbox']:v['bbox']=padded_box(v['bbox'],w,h,.1)
            mp_proposals={side:{'bbox':None,'status':'runtime_unavailable','error':mp_error} for side in ('left','right')}
            if mesh is not None:
                try:
                    result=mesh.process(rgb)
                    candidates=[]
                    if result.multi_face_landmarks:
                        landmarks=result.multi_face_landmarks[0].landmark
                        for indices in contours:
                            xs=[landmarks[i].x*w for i in indices];ys=[landmarks[i].y*h for i in indices]
                            box=padded_box([min(xs),min(ys),max(xs),max(ys)],w,h,.2)
                            if box:candidates.append(box)
                    mp_proposals=assign_candidates(candidates,w)
                except Exception as exc:
                    mp_proposals={side:{'bbox':None,'status':'runtime_error','error':f'{type(exc).__name__}: {exc}'} for side in ('left','right')}
            proposals[path]={'haar_eye':haar,'mediapipe_contour':mp_proposals}
    finally:
        if mesh is not None:mesh.close()
    # Freeze independent proposals before accessing reference rectangles or centers.
    out.mkdir(parents=True);(out/'proposals.json').write_text(json.dumps(proposals,indent=2))
    rows_by_path={r['relative_path']:r for r in json.loads(SNAPSHOT.read_text())}
    results=[];overlay_dir=out/'overlays';overlay_dir.mkdir()
    for index,ref in enumerate(references,1):
        path,eye=ref['relative_path'],ref['eye'];row=rows_by_path[path];w,h=sizes[path]
        assert sha(image_path(path))==row['image_sha256']==ref['image_sha256']
        left=(eye=='od')==(ref['orientation']=='unmirrored');side='left' if left else 'right'
        methods={'half_crop':{'bbox':[0,0,w//2,h] if left else [w//2,0,w,h],'status':'detected'},
                 **{method:by_side[side] for method,by_side in proposals[path].items()}}
        with Image.open(image_path(path)) as source:canvas=source.convert('RGB')
        draw=ImageDraw.Draw(canvas);draw.rectangle([ref['bbox_xyxy'][0],ref['bbox_xyxy'][1],ref['bbox_xyxy'][2]-1,ref['bbox_xyxy'][3]-1],outline='lime',width=2)
        for method,pred in methods.items():
            item={'image':path,'eye':eye,'split':row['split'],'source':'added25' if path.startswith('processed/cropped_img') else 'legacy','method':method,**pred}
            bbox=pred['bbox']
            if bbox:
                item.update(overlap(bbox,ref['bbox_xyxy']))
                inside=centers_inside(row,eye,bbox);item['visible_centers_inside']=inside
                visible=[v for v in inside.values() if v is not None];item['all_visible_centers_inside']=all(visible) if visible else None
                if method!='half_crop':draw.rectangle([bbox[0],bbox[1],bbox[2]-1,bbox[3]-1],outline='cyan' if method=='haar_eye' else 'orange',width=2)
            results.append(item)
        canvas.save(overlay_dir/f'{index:02d}_{row["split"]}_{eye}.png')
    def summarize(items):
        valid=[r for r in items if r['bbox'] is not None]
        means={k:sum(r[k] for r in valid)/len(valid) if valid else None for k in ('iou','reference_coverage','area_ratio')}
        eligible=[r for r in items if any(row['visibility']=='visible' for key,row in rows_by_path[r['image']]['points'].items() if key.startswith(r['eye']+'_'))]
        return {'total_eyes':len(items),'proposals':len(valid),'status_counts':dict(Counter(r['status'] for r in items)),**means,
                'all_visible_centers_inside_count':sum(r.get('all_visible_centers_inside') is True for r in valid),
                'visible_center_eligible_eyes':len(eligible)}
    summary={'runtime':runtime,'policy_protocol_sha256':sha(resolve_workspace_path(ROOT/'research/hirschberg_localization/EYE_CROP_BENCHMARK_PROTOCOL.md')),
             'source_code_sha256':sha(Path(__file__)),'input_snapshot_sha256':sha(qc/'bbox_snapshot.jsonl'),
             'methods':{m:summarize([r for r in results if r['method']==m]) for m in methods},
             'by_source':{source:{m:summarize([r for r in results if r['method']==m and r['source']==source]) for m in methods} for source in ('legacy','added25')},
             'limitations':['Error-selected pilot; not representative coverage or clinical performance.','Human bbox reference not fully anatomy-verified; jan OS has visual concern.','No CNN accuracy evaluated; policies not tuned or promoted.'],
             'protected_files':len(protected),'protected_changes':changes(),'trained':False,'test_evaluated':False,'default_crop_modified':False}
    assert not summary['protected_changes']
    (out/'per_eye.json').write_text(json.dumps(results,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# Independent crop benchmark v1','','Green: human reference; cyan: Haar; orange: FaceMesh. Original source pixels, no GT centers drawn.','',
           '| Policy | Proposals / eyes | Mean IoU* | Mean reference coverage* | Visible centers contained / eligible |',
           '|---|---|---|---|---|']
    for method,s in summary['methods'].items():
        fmt=lambda v:f'{v:.3f}' if v is not None else 'N/A'
        lines.append(f'| {method} | {s["proposals"]}/{s["total_eyes"]} | {fmt(s["iou"])} | {fmt(s["reference_coverage"])} | {s["all_visible_centers_inside_count"]}/{s["visible_center_eligible_eyes"]} |')
    lines+=['','*Overlap means are conditional on available proposals; failures remain in coverage denominator. Center containment counts failed proposals as failures.','',
            '## Failure counts','',json.dumps({m:s['status_counts'] for m,s in summary['methods'].items()},indent=2),'',
            '## Limits','',*summary['limitations'],'',
            'No training, no default crop change, no test use. Do not replace half-crop on these results alone. Detector failure and missing eye context must be resolved before a full consistent crop experiment.','',
            f'Protected files unchanged: {len(protected)}. Details: per_eye.json, proposals.json, summary.json, overlays/.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
