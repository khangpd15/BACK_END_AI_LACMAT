"""Export verified crop256 proposals for the current clear-image selection."""
import copy
import html
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,read_jsonl,write_json
from scripts.export_hirschberg_review163_steps import overlay

SOURCE=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
OUT=resolve_workspace_path(ROOT/'data_after_clear_images_crop256_20261010_v1')
GROUPS=('eso','exo','unk','nor')
EXTS={'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}


def main():
    assert not OUT.exists(),'Refuse overwrite'
    done=json.loads((RUN/'completion.json').read_text())
    assert done['completed'] and digest(RUN/'final.pt')==done['checkpoint_sha256']
    assert digest(RUN/'proposals.jsonl')==done['proposals_sha256']
    proposals={r['sha256']:r for r in read_jsonl(RUN/'proposals.jsonl')}
    selected=[]
    for group in GROUPS:
        for path in sorted((SOURCE/group).rglob('*')):
            if path.is_file() and path.suffix.lower() in EXTS:
                sha=digest(path)
                assert sha in proposals,'Selected image not yet inferred: '+str(path)
                selected.append((group,path,sha))
    assert selected,'No selected images'
    protected={str(p.relative_to(ROOT)):digest(p) for p in SOURCE.rglob('*') if p.is_file()}
    for p in (RUN/'final.pt',RUN/'proposals.jsonl',RUN/'completion.json',
              resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl'),resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json')):
        protected[str(p.relative_to(ROOT))]=digest(p)
    iris_path=resolve_workspace_path(ROOT/json.loads((RUN/'config.json').read_text())['iris_checkpoint'])
    protected[str(iris_path.relative_to(ROOT))]=digest(iris_path)
    OUT.mkdir();write_json(OUT/'protected_before.json',protected)
    write_json(OUT/'config.json',{'source':str(SOURCE.relative_to(ROOT)),
        'method':'reuse exact-SHA-matched inference from completed618 crop256 run; no new training',
        'pr_checkpoint_sha256':done['checkpoint_sha256'],'iris_checkpoint_sha256':digest(iris_path),
        'inference_dataset_sha256':done['proposals_sha256'],'classes_from_source_folders':True,
        'new_disease_predictions':False,'automatically_accepted':False,'source_images_modified':False})
    rows=[];coverage=Counter();seen={}
    for index,(group,path,sha) in enumerate(selected,1):
        proposal=copy.deepcopy(proposals[sha]);key=proposal['image_id']
        folder=OUT/group/(f'{index:03d}__'+path.stem);folder.mkdir(parents=True)
        shutil.copy2(path,folder/('00_original'+path.suffix))
        assert digest(folder/('00_original'+path.suffix))==sha
        shutil.copy2(RUN/'panels'/(key+'.jpg'),folder/'01_process.jpg')
        with Image.open(path) as im:image=im.convert('RGB')
        combined=image.copy()
        for side in ('image_left','image_right'):
            eye=proposal[side];stage=folder/side;stage.mkdir()
            prior=RUN/'panels'/key/side
            if prior.is_dir():
                for p in prior.iterdir():
                    if p.is_file():shutil.copy2(p,stage/p.name)
            edges=[eye['iris_left'],eye['iris_right']] if eye.get('iris_left') and eye.get('iris_right') else None
            display={'pupil':eye.get('pupil'),'reflex':eye.get('reflex'),'iris_edges':edges}
            if eye.get('bbox'):
                for name,kinds in (('pupil_only',('pupil',)),('iris_only',('iris',)),('reflex_only',('reflex',))):
                    overlay(image,eye['bbox'],display,kinds).save(stage/(name+'.png'))
            combined=overlay(combined,[0,0,image.width,image.height],display,('pupil','iris','reflex','vector'))
            for name,value in (('pupil',eye.get('pupil')),('reflex',eye.get('reflex')),('iris',edges)):
                coverage[name+('_available' if value else '_unavailable')]+=1
        combined.save(folder/'02_full_overlay.jpg',quality=95)
        duplicate=seen.get(sha);seen.setdefault(sha,str(path.relative_to(SOURCE)))
        proposal.update(selected_source_path=str(path.relative_to(ROOT)),source_group=group,
            label_provenance='existing selection folder; not an AI diagnosis',
            human_confirmation_required=True,duplicate_of_selected_path=duplicate)
        write_json(folder/'predictions.json',proposal)
        rows.append({'image_id':key,'filename':path.name,'group':group,'sha256':sha,
             'source_path':str(path.relative_to(ROOT)),'output_dir':folder.relative_to(OUT).as_posix(),
             'duplicate_of':duplicate,'human_reviewed_in_tool':proposal['human_reviewed'],
             'requires_human_review':True})
    write_json(OUT/'manifest.json',rows)
    with (OUT/'predictions.jsonl').open('x',encoding='utf-8') as f:
        for row in rows:
            f.write((OUT/row['output_dir']/'predictions.json').read_text(encoding='utf-8').replace('\n','')+'\n')
    after={p:digest(resolve_workspace_path(ROOT/p)) if (resolve_workspace_path(ROOT/p)).is_file() else None for p in protected}
    changed=[p for p in protected if protected[p]!=after[p]]
    write_json(OUT/'protected_after.json',after)
    write_json(OUT/'integrity.json',{'protected_files':len(protected),'changed':changed})
    assert not changed,changed
    summary={'images':len(rows),'unique_images':len(seen),'duplicate_copies':len(rows)-len(seen),
             'groups':dict(Counter(r['group'] for r in rows)),'coverage_per_file':dict(coverage),
             'protected_files':len(protected),'protected_changes':[],
             'independent_evaluation':False,'disease_classifier_changed':False,'new_training':False}
    sections=[]
    for group in GROUPS:
        tiles=[]
        for r in rows:
            if r['group']!=group:continue
            d=r['output_dir'];name=html.escape(r['filename'])
            tiles.append(f'<article><h3>{name}</h3><p>{r["image_id"]} · '+
                ('Có nhãn đã lưu trong tool' if r['human_reviewed_in_tool'] else 'Cần người chấm')+
                f'</p><a href="{d}/01_process.jpg"><img loading="lazy" src="{d}/01_process.jpg"></a>'+
                f'<p><a href="{d}/02_full_overlay.jpg">Overlay toàn ảnh</a> · '+
                f'<a href="{d}/predictions.json">Tọa độ / crop transform</a></p></article>')
        sections.append(f'<section id="{group}"><h2>{group} ({len(tiles)})</h2>'+''.join(tiles)+'</section>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Clear images — crop256 review</title>'+
       '<style>body{background:#141b26;color:#eee;font:16px system-ui;margin:24px}a{color:#8fd5ff}article{background:#202b3c;padding:16px;margin:16px 0;border-radius:8px}img{width:100%;height:auto}h3{overflow-wrap:anywhere}nav{position:sticky;top:0;background:#141b26;padding:12px}</style>'+
       '<h1>Clear images — pupil / iris / reflex</h1><p>118 file / 109 ảnh duy nhất. AI proposal, chưa phải nhãn đúng hoặc chẩn đoán. Nhãn nhóm được giữ từ folder nguồn.</p>'+
       '<nav>'+ ' · '.join(f'<a href="#{g}">{g}</a>' for g in GROUPS)+' · <a href="http://127.0.0.1:8773/">Tool chỉnh nhãn</a></nav>'+''.join(sections),encoding='utf-8')
    (OUT/'README.md').write_text('# Clear-image crop256 proposals\n\n'+json.dumps(summary,indent=2)+'\n\n'
        'Results reused by exact source SHA256 from completed all618 inference; no rerun or retraining needed. '
        'All current selected files included, duplicates retained and recorded. Source classes preserved; no disease label inferred. '
        'Per image: original bytes, process panel, full overlay, source crop, actual pupil/reflex heatmaps, individual landmarks and combined overlay, coordinates/transforms. '
        'Iris circle is derived from predicted horizontal edges, not segmentation. Availability is not accuracy. '
        'To correct labels use http://127.0.0.1:8773/ and search filename or image_id. '
        'For reviewed images click Nạp lại proposal AI to explicitly compare the new candidate before saving. '
        'Saved human labels remain unchanged by this export.\n',encoding='utf-8')
    write_json(OUT/'completion.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
