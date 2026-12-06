"""Read-only folder evaluation with operational predicted geometry and exposure audit."""
import argparse,csv,html,json,math,statistics,sys,time
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_hirschberg_602020 import sha,CLASSES
from scripts.hirschberg_localizer import prepare
from research.hirschberg_training.models import make_localizer,make_classifier
from research.hirschberg_training.data import decode,TARGETS
from research.hirschberg_training.resnet50_finetune_search import build_model

LABELS={'eso':'esotropia','exo':'exotropia','nor':'normal'}
EXTENSIONS={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}


def load_classifier(torch,checkpoint,kind):
    if kind=='cnn':
        if checkpoint.get('architecture')!='image_geometry_cnn_v1':
            raise ValueError('Expected original CNN + geometry checkpoint')
        if checkpoint.get('class_order')!=list(CLASSES):
            raise ValueError('Checkpoint class order mismatch')
        model=make_classifier(torch,'cnn')
    elif kind=='resnet50':
        model=build_model(torch,checkpoint['config'])
    else:
        raise ValueError('Unsupported classifier kind')
    if checkpoint['geometry_mean'].shape!=(48,) or checkpoint['geometry_std'].shape!=(48,):
        raise ValueError('Expected 48 geometry features')
    if not torch.isfinite(checkpoint['geometry_std']).all() or not (checkpoint['geometry_std']>0).all():
        raise ValueError('Invalid geometry normalization')
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    return model.eval()


def metrics(records):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,precision_recall_fscore_support
    scored=[r for r in records if r.get('reference_label') and r.get('proposal')]
    labeled=sum(bool(r.get('reference_label')) for r in records)
    if not scored:return {'files':len(records),'labeled_files':labeled,'scored':0,'correct':0,'accuracy':None,'labeled_coverage':0. if labeled else None,'end_to_end_correct_fraction':0. if labeled else None}
    true=[CLASSES.index(r['reference_label']) for r in scored];pred=[CLASSES.index(r['proposal']) for r in scored]
    p,rec,f,_=precision_recall_fscore_support(true,pred,labels=range(3),zero_division=0)
    return {'files':len(records),'labeled_files':sum(bool(r.get('reference_label')) for r in records),'scored':len(scored),
            'correct':sum(a==b for a,b in zip(true,pred)),'accuracy':accuracy_score(true,pred),
            'labeled_coverage':len(scored)/labeled,'end_to_end_correct_fraction':sum(a==b for a,b in zip(true,pred))/labeled,
            'class_counts':dict(Counter(r['reference_label'] for r in scored)),
            'balanced_accuracy':balanced_accuracy_score(true,pred),'macro_precision':float(p.mean()),'macro_recall':float(rec.mean()),
            'macro_f1':float(f.mean()),'per_class_recall':dict(zip(CLASSES,map(float,rec))),
            'confusion_matrix':confusion_matrix(true,pred,labels=range(3)).tolist(),'class_order':list(CLASSES),
            'nll':statistics.mean(-math.log(max(r['scores'][r['reference_label']],1e-12)) for r in scored),
            'reference':'owner-confirmed expert folder labels; no independent clinical exam metadata supplied','calibrated':False}


def run(args):
    import torch
    from PIL import Image,ImageDraw
    torch.set_num_threads(4)
    source=args.source.resolve();out=args.output.resolve();modelrun=args.run.resolve()
    if not args.owner_confirmed_capture or not args.owner_confirmed_labels:
        raise ValueError('Confirm unmirrored straight-light capture and expert folder labels explicitly with the two owner-confirmed flags')
    if out.exists():raise ValueError('Output exists')
    if out.is_relative_to(source):raise ValueError('Never write into source image folder')
    files=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:raise ValueError('No images')
    bundle=json.loads((modelrun/'bundle.json').read_text(encoding='utf-8'))
    kind=getattr(args,'classifier_kind','resnet50');model_label='CNN + Geometry baseline' if kind=='cnn' else 'ResNet-50'
    classifier_path=modelrun/bundle['classifier']['path']
    localizer_path=modelrun/bundle['localizer']['path']
    if not localizer_path.is_file():localizer_path=ROOT/bundle['localizer']['path']
    assert sha(classifier_path)==bundle['classifier']['sha256']
    assert sha(localizer_path)==bundle['localizer']['sha256']
    ck=torch.load(classifier_path,map_location='cpu',weights_only=True)
    lc=torch.load(localizer_path,map_location='cpu',weights_only=True)
    if ck.get('localizer_sha256') and ck['localizer_sha256']!=bundle['localizer']['sha256']:
        raise ValueError('Classifier was trained with a different localizer')
    if ck['size']!=lc['size']:raise ValueError('Localizer/classifier size mismatch')
    model=load_classifier(torch,ck,kind).to(args.device)
    local=make_localizer(torch).to(args.device);local.load_state_dict(lc['state_dict'],strict=True);local.eval()
    known=[json.loads(l) for l in (ROOT/'data/splits/hirschberg_602020_v1/all.jsonl').read_text(encoding='utf-8').splitlines()]
    split={r['image_sha256']:r for r in known}
    hist=json.loads((ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json').read_text(encoding='utf-8'))
    historic={r['sha256']:r for r in hist['items']}
    source_index=defaultdict(list)
    for folder in ('data','artifacts/screening_uploads'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and p.suffix.lower() in EXTENSIONS:
                source_index[sha(p)].append(p.relative_to(ROOT).as_posix())
    manifest=[{'source':str(p),'relative_path':p.relative_to(source).as_posix(),'sha256':sha(p)} for p in files]
    out.mkdir(parents=True);(out/'overlays').mkdir()
    write=lambda name,value:(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    write('input_manifest.json',manifest)
    write('protocol.json',{'model_run':str(modelrun),'classifier_kind':kind,'model_label':model_label,
          'image_preprocessing':'RGB letterbox [0,1]; original CNN has no ImageNet normalization' if kind=='cnn' else 'RGB letterbox [0,1]; ImageNet normalization inside classifier',
          'geometry_normalization':'original checkpoint TRAIN mean/std','classifier_sha256':bundle['classifier']['sha256'],
          'localizer_sha256':bundle['localizer']['sha256'],'capture_orientation':'unmirrored','fixation':'confirmed',
          'capture_source':'operator/owner attestation for this run','reference_source':'owner confirms expert labels for each eso/exo/nor image',
          'folder_unknown_is_not_normal':True,'source_read_only':True,'no_training':True,
          'independence_established':False,'patient_ids_provided':False,'geometry_source':'localizer predictions only; no GT landmarks',
          'scope':'operational offline recheck; explicit user authorization to evaluate all images including historical overlap'})
    started=time.monotonic();records=[];cache={}
    with torch.inference_mode():
        for index,(path,entry) in enumerate(zip(files,manifest),1):
            digest=entry['sha256'];folder=path.relative_to(source).parts[0]
            row={**entry,'folder':folder,'reference_label':LABELS.get(folder),'reference_verified':folder in LABELS,
                 'frozen_split_overlap':split.get(digest,{}).get('split'),'historical_review_overlap':digest in historic,
                 'known_development_paths':source_index.get(digest,[])[:8],
                 'known_development_exact_match':bool(source_index.get(digest)) or digest in historic,
                 'subject_id':None,'independent_test_eligible':False,'clinical_diagnosis':None,'requires_human_review':True}
            try:
                with Image.open(path) as im:
                    im.load(); image=im.convert('RGB');width,height=image.size;exif=im.getexif().get(274,1)
                row.update(width=width,height=height,exif_orientation=exif)
                if exif!=1:raise ValueError('EXIF orientation requires explicit canonicalization; source left unchanged')
                if digest not in cache:
                    array,transform=prepare(image,ck['size']);tensor=torch.tensor(array)[None].to(args.device)
                    maps,visibility=local(tensor)
                    points,geometry=decode(maps[0].cpu(),{'row':{'width':width,'height':height,'orientation':'unmirrored'},'transform':transform})
                    normalized=((geometry-ck['geometry_mean'])/ck['geometry_std'])[None].to(args.device)
                    score=model(tensor,normalized).softmax(-1)[0].cpu().tolist()
                    cache[digest]={'proposal':CLASSES[max(range(3),key=lambda i:score[i])],'scores':dict(zip(CLASSES,score)),
                                   'pupil_reflex_iris_proposals':points,'predicted_visibility':{k:v for k,v in zip(TARGETS,visibility[0].argmax(-1).cpu().tolist()) if 'iris' not in k},
                                   'valid_coordinate_targets':sum(p is not None for p in points.values())}
                row.update(cache[digest]);row['status']='HUMAN_REVIEW'
                row['matches_reference']=row['proposal']==row['reference_label'] if row['reference_label'] else None
                canvas=image.copy();draw=ImageDraw.Draw(canvas);radius=max(2,round(max(width,height)/350))
                for key,point in row['pupil_reflex_iris_proposals'].items():
                    if point:
                        x,y=point;color='#30e080' if 'pupil' in key else '#ff5555' if 'reflex' in key else '#55aaff'
                        draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
                canvas.thumbnail((640,420));name=f'{index:04d}.jpg';canvas.save(out/'overlays'/name,quality=85);row['overlay']='overlays/'+name
            except Exception as exc:
                row.update(status='INCONCLUSIVE',proposal=None,scores=None,error=str(exc))
            records.append(row)
            if index%25==0:print(json.dumps({'processed':index,'total':len(files)}),flush=True)
    write('predictions.json',records)
    labels_by_hash=defaultdict(set)
    for r in records:
        if r['reference_label']:labels_by_hash[r['sha256']].add(r['reference_label'])
    conflicts={h for h,v in labels_by_hash.items() if len(v)>1}
    unique={}
    for r in records:
        if r['sha256'] not in conflicts:unique.setdefault(r['sha256'],r)
    segments={s:metrics([r for r in records if r['frozen_split_overlap']==s]) for s in ('train','val','test')}
    segments['no_exact_development_match']=metrics([r for r in records if not r['known_development_exact_match']])
    summary={'total_files':len(records),'unique_hashes':len({r['sha256'] for r in records}),
             'folder_counts':dict(Counter(r['folder'] for r in records)),'status_counts':dict(Counter(r['status'] for r in records)),
             'historical_review_matches':sum(r['historical_review_overlap'] for r in records),
             'known_development_exact_matches':sum(r['known_development_exact_match'] for r in records),
             'frozen_split_counts':dict(Counter(r['frozen_split_overlap'] or 'not_in_frozen_split' for r in records)),
             'conflicting_reference_hashes':len(conflicts),'all_labeled_files':metrics(records),'unique_nonconflicting_images':metrics(list(unique.values())),
             'segments':segments,'independence_established':False,'unknown_reference_count':sum(r['reference_label'] is None for r in records),
             'seconds':time.monotonic()-started}
    write('summary.json',summary)
    columns=['relative_path','sha256','folder','reference_label','status','proposal','matches_reference','frozen_split_overlap','known_development_exact_match','error']
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns+list(CLASSES));writer.writeheader()
        for r in records:writer.writerow({**{k:r.get(k) for k in columns},**(r.get('scores') or {})})
    cards=[]
    for r in records:
        text=html.escape(f"{r['relative_path']} | reference={r['reference_label']} | proposal={r['proposal']} | split={r['frozen_split_overlap']} | prior_exact_match={r['known_development_exact_match']}")
        picture=f'<img loading="lazy" src="{r["overlay"]}">' if r.get('overlay') else html.escape(r.get('error',''))
        cards.append(f'<article><p>{text}</p>{picture}</article>')
    (out/'index.html').write_text('<meta charset="utf-8"><title>'+html.escape(model_label)+' folder recheck</title><style>body{font:15px sans-serif;max-width:1300px;margin:auto}article{display:inline-block;width:48%;vertical-align:top;margin:1%}img{max-width:100%}</style><h1>'+html.escape(model_label)+' — not independent TEST</h1><p>Green pupil; red reflex; blue iris landmarks. All points are AI proposals, not reference annotations. Scores uncalibrated.</p>'+''.join(cards),encoding='utf-8')
    import os
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scored=summary['all_labeled_files']
    if scored['scored']:
        fig,ax=plt.subplots(figsize=(5,4));matrix=scored['confusion_matrix'];ax.imshow(matrix,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='Expert folder reference',title='Folder recheck: includes development overlap')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(matrix[i][j]),ha='center',va='center')
        fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=150);plt.close(fig)
    for r in records:
        if sha(Path(r['source']))!=r['sha256']:raise ValueError('Source image changed while evaluating')
    assert sha(classifier_path)==bundle['classifier']['sha256'] and sha(localizer_path)==bundle['localizer']['sha256']
    after=sorted(p for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    source_list_unchanged=files==after
    write('completion.json',{'complete':source_list_unchanged,'source_files_verified':len(records),'source_list_unchanged':source_list_unchanged,'model_hashes_unchanged':True,'source_writes':False,'training_performed':False})
    lines=['# ResNet-50: kiểm tra thư mục IMAGE_REAL_STRABISMUS','',f"Nguồn: `{source}`. Model: `{modelrun.relative_to(ROOT)}` (seed42 được chọn bằng validation; không chọn model theo thư mục này).",'',
           'Chủ dự án xác nhận ảnh không lật, nhìn thẳng nguồn sáng và nhãn eso/exo/nor từng ảnh đã được chuyên môn xác nhận. Nhóm unknow không có nhãn đối chứng, không quy thành normal.', '',
           f"{summary['total_files']} file, {summary['unique_hashes']} SHA duy nhất. {summary['known_development_exact_matches']} file trùng chính xác dữ liệu phát triển; {summary['historical_review_matches']} trùng manifest review lịch sử. Split cũ: {summary['frozen_split_counts']}.", '',
           '**Đây là kiểm tra lại trên bộ ảnh hỗn hợp có exposure lịch sử, không phải TEST độc lập.** Thiếu mã người và thông tin đối chứng về bệnh nhân mới; không tìm thấy hash trùng cũng chưa xác lập độc lập. Không tinh chỉnh hoặc train sau khi xem kết quả.', '',
           '## Kết quả đối chiếu nhãn', '',f"Theo file: {json.dumps(scored,ensure_ascii=False)}",'',f"Theo SHA duy nhất không xung đột nhãn: {json.dumps(summary['unique_nonconflicting_images'],ensure_ascii=False)}",'',
           'Mọi file vẫn nằm trong mẫu số thống kê trạng thái. Accuracy chỉ tính ảnh có nhãn và suy luận thành công; ảnh lỗi/INCONCLUSIVE không bị quy thành normal. Xem status_counts và segments trong summary.json để biết coverage và overlap. Nhóm unknow chỉ có đề xuất, không có accuracy.', '',
           'Geometry được suy từ localizer, không đọc GT landmarks hoặc dùng bbox review làm đầu vào. Ảnh xử lý theo stored pixels, giữ EXIF=1; các EXIF khác được ghi INCONCLUSIVE. Predicted visibility chưa kiểm định; lỗi hidden-target của localizer trước đây vẫn còn. Phân loại offline này không phải coverage API với toàn bộ detector/QC.', '',
           '## Artifact', '', 'predictions.csv / predictions.json: từng ảnh, nhãn tham chiếu, lớp đề xuất, điểm số chưa hiệu chuẩn, hash và overlap. summary.json: metrics theo file/SHA/split. index.html + overlays/: gallery điểm AI. input_manifest.json và protocol.json: nguồn và xác nhận. completion.json: ảnh nguồn/model giữ nguyên hash; không ghi vào thư mục nguồn, không đưa ảnh vào TRAIN.']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    finalize_report(out)
    print(json.dumps({k:v for k,v in summary.items() if k!='segments'},indent=2),flush=True)


def finalize_report(out):
    """Audit saved predictions and regenerate readable reporting; no model inference."""
    import shutil
    records=json.loads((out/'predictions.json').read_text(encoding='utf-8'))
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    model_label=protocol.get('model_label','ResNet-50')
    model_description=('Dùng CNN + Geometry baseline (image_geometry_cnn_v1), checkpoint epoch20 seed42 của shared_602020_20261122_v1; ảnh RGB letterbox [0,1], không chuẩn hóa ImageNet.' if protocol.get('classifier_kind')=='cnn' else 'Dùng ResNet-50 pretrained seed42 được chọn bằng validation ở run resnet50_regularization_20261122_v1; chuẩn hóa ImageNet trong classifier.')
    known=[json.loads(l) for l in (ROOT/'data/splits/hirschberg_602020_v1/all.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup={r['image_sha256']:r for r in known};conflicts=[];orientation_conflicts=[]
    for r in records:
        old=lookup.get(r['sha256'])
        r['predicted_visibility']={k:v for k,v in r.get('predicted_visibility',{}).items() if 'iris' not in k}
        r['iris_visibility_supervised']=False
        if old:
            r['historical_reference_label']=old['class_label'];r['historical_orientation']=old['orientation']
            if r['reference_label'] and r['reference_label']!=old['class_label']:conflicts.append(r['relative_path'])
            if old['orientation']!='unmirrored':orientation_conflicts.append(r['relative_path'])
        assert sha(Path(r['source']))==r['sha256']
    hash_labels=defaultdict(set)
    for r in records:
        if r['reference_label']:hash_labels[r['sha256']].add(r['reference_label'])
    unique={}
    for r in records:
        if len(hash_labels[r['sha256']])<=1:unique.setdefault(r['sha256'],r)
    summary['all_labeled_files']=metrics(records);summary['unique_nonconflicting_images']=metrics(list(unique.values()))
    summary['segments']={s:metrics([r for r in records if r['frozen_split_overlap']==s]) for s in ('train','val','test')}
    summary['segments']['not_in_frozen_split']=metrics([r for r in records if r['frozen_split_overlap'] is None])
    summary['segments']['no_exact_development_match']=metrics([r for r in records if not r['known_development_exact_match']])
    summary['historical_label_conflicts']=conflicts;summary['historical_orientation_conflicts']=orientation_conflicts
    summary['unknown_proposal_counts']=dict(Counter(r['proposal'] for r in records if r['reference_label'] is None))
    write=lambda name,value:(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    write('predictions.json',records);write('summary.json',summary)
    s=summary['all_labeled_files'];u=summary['unique_nonconflicting_images']
    total_unique=len({r['sha256'] for r in records});unknown_count=sum(r['reference_label'] is None for r in records)
    lines=[f'# Kiểm tra thư mục ảnh bằng {model_label}','',
           f'**Đã xử lý{len(records)} ảnh. Không mặc định coi thư mục này là TEST độc lập.**', '',
           model_description+' Không chọn lại checkpoint, threshold hoặc train theo thư mục này. Giữ nguyên localizer và chuẩn hóa geometry theo TRAIN của checkpoint. Nhãn thư mục được chủ dự án xác nhận đã có chuyên môn xác nhận; ảnh không lật, nhìn thẳng nguồn sáng.','',
           f"Tổng {len(records)} file, {total_unique} ảnh SHA duy nhất; {len(records)-total_unique} bản trùng. Có{s['labeled_files']} file được gán nhãn,{unknown_count} unknow không có nhãn đối chứng. Không coi unknow là normal.",'',
           '| Lớp tham chiếu | File | Khớp nhãn | Recall |','|---|---:|---:|---:|']
    matrix=s['confusion_matrix']
    for i,label in enumerate(CLASSES):lines.append(f"| {label} | {sum(matrix[i])} | {matrix[i][i]} | {100*s['per_class_recall'][label]:.2f}% |")
    lines+=['',f"Theo file có nhãn: **{s['correct']}/{s['scored']} = {100*s['accuracy']:.2f}%**. Balanced accuracy **{100*s['balanced_accuracy']:.2f}%**, macro-F1 **{s['macro_f1']:.4f}**, NLL **{s['nll']:.4f}**.",
            f"Sau bỏ trùng SHA: **{u['correct']}/{u['scored']} = {100*u['accuracy']:.2f}%**, macro-F1 **{u['macro_f1']:.4f}**. Đây vẫn là đối chiếu ảnh đã tiếp xúc phát triển.",'',
            'Ma trận dưới đây theo file: hàng là nhãn tham chiếu, cột là dự đoán.', '', '| Tham chiếu → dự đoán | Normal | Esotropia | Exotropia |','|---|---:|---:|---:|']
    for label,row in zip(CLASSES,matrix):lines.append(f'| {label} | {row[0]} | {row[1]} | {row[2]} |')
    lines+=['','## Overlap và khả năng diễn giải','',
            f"**{summary['known_development_exact_matches']}/{len(records)} file có bản trùng SHA chính xác trong dữ liệu phát triển đang lưu.** {summary['historical_review_matches']} file có hash trong manifest review lịch sử. Không có nhóm ảnh được xác nhận là mới độc lập. Chưa được cung cấp mã người để kiểm định patient-level.", '',
            '| Nhóm đối chiếu theo frozen split | File có nhãn | Khớp nhãn | Accuracy |','|---|---:|---:|---:|']
    for name,value in summary['segments'].items():
        accuracy=f"{100*value['accuracy']:.2f}%" if value.get('accuracy') is not None else 'không có mẫu'
        lines.append(f"| {name} | {value['labeled_files']} | {value.get('correct',0)} | {accuracy} |")
    lines+=['', 'Việc đánh giá toàn bộ thư mục này, gồm ảnh trùng split TEST cũ, là kiểm tra lại theo yêu cầu mới của chủ dự án. Không dùng kết quả để tinh chỉnh model; không diễn giải thành kết quả TEST độc lập mới.', '',
            f"Đối chiếu nhãn/hướng ảnh của các hash có trong frozen manifest: label_conflicts={len(conflicts)}, orientation_conflicts={len(orientation_conflicts)}.",'',
            '## Ảnh chưa có nhãn', '',f"{unknown_count} ảnh unknow nhận đề xuất: {summary['unknown_proposal_counts']}. Không tính accuracy của nhóm này; các đề xuất không trở thành ground truth hoặc dữ liệu TRAIN.",'',
            '## Quy trình và giới hạn', '',
            f"Classifier chỉ nhận ảnh và geometry do localizer dự đoán, không dùng GT landmarks hoặc bbox review. Geometry tính lại từ ảnh thực tế. Input dùng stored pixels; EXIF khác1 sẽ được ghi INCONCLUSIVE thay vì tự đổi tọa độ. Trạng thái: {summary['status_counts']}; không bỏ ca lỗi khỏi thống kê. Labeled coverage={s['labeled_coverage']}.", '',
            'Mọi điểm pupil/reflex/iris trên overlay là đề xuất AI, không phải nhãn tham chiếu hay segmentation. Iris visibility không có supervision riêng nên không xuất cờ visibility cho iris. Các lỗi visibility pupil/reflex từ nghiên cứu trước chưa được khắc phục. Điểm lớp chưa hiệu chuẩn; clinical_diagnosis=null. Đây là phân loại offline, không phải coverage của API với đầy đủ detector/capture/QC guards.', '',
            f"Ảnh nguồn chỉ được đọc; hash{len(records)} file và hai model được đối chiếu trước/sau. Không đổi nhãn, không train, không chuyển ảnh vào dự án và không thay model đang chạy.", '',
            '## Kết quả từng ảnh', '',
            '- `index.html`: gallery từng ảnh với lớp tham chiếu/đề xuất và điểm AI.',
            '- `predictions.csv`, `predictions.json`: từng ảnh, điểm số, lỗi nếu có, SHA và overlap.',
            '- `summary.json`: metric theo file, SHA và từng nhóm overlap.',
            '- `input_manifest.json`, `protocol.json`, `completion.json`: truy vết nguồn, xác nhận và kiểm chứng.',
            '- `confusion_matrix.png`, `overlays/`: ma trận nhầm lẫn và hình điểm dự đoán.']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    shutil.copyfile(Path(__file__),out/'inference_source_snapshot.py')
    complete=json.loads((out/'completion.json').read_text());assert complete['complete'];complete['artifacts_verified']=True;write('completion.json',complete)
    print(json.dumps({'files':len(records),'file_accuracy':s['accuracy'],'unique_labeled_accuracy':u['accuracy'],'development_exact_matches':summary['known_development_exact_matches'],'label_conflicts':len(conflicts)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('D:/IMAGE_REAL_STRABISMUS'));p.add_argument('--output',type=Path,default=ROOT/'reports/image_real_strabismus_resnet50_20261122_v1');p.add_argument('--run',type=Path,default=ROOT/'research/hirschberg_training/runs/resnet50_regularization_20261122_v1');p.add_argument('--device',default='cuda');p.add_argument('--summarize-existing',action='store_true');p.add_argument('--owner-confirmed-capture',action='store_true');p.add_argument('--owner-confirmed-labels',action='store_true')
    p.add_argument('--classifier-kind',choices=('cnn','resnet50'),default='resnet50');args=p.parse_args()
    if args.summarize_existing:finalize_report(args.output)
    else:run(args)
