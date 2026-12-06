"""Train fresh localizers on byte-matched, traceable labels in an external image folder."""
import copy
import csv
import json
import math
import shutil
import statistics
import time
from collections import Counter,defaultdict
from pathlib import Path

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.data import TARGETS,validate_split
from research.hirschberg_training.localizer_labels import label_counts,apply_reviewed_images_only
from research.hirschberg_training.localizer_improvement import load_local_examples,local_trial,assessment
from research.hirschberg_training.models import make_localizer
from research.hirschberg_training.runner import write
from scripts.prepare_hirschberg_602020 import sha,valid_point

EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
LABELS={'eso':'esotropia','exo':'exotropia','nor':'normal'}


def accepted_targets(review,width,height):
    if (review.get('decision')!='accepted' or review.get('annotation_source')!='human_corrected'
        or not review.get('annotator') or review.get('coordinate_space')!='stored_source_pixels'):
        raise ValueError('Accepted human source-pixel labels are required')
    targets={k:{'xy':None,'visibility':'unknown','coordinate_valid':False,'visibility_supervised':False,
                'label_source':'unannotated'} for k in TARGETS}
    for side in ('od','os'):
        for kind in ('pupil','reflex'):
            key=side+'_'+kind;point=review.get('points',{}).get(key,{})
            visibility=point.get('visibility');xy=point.get('xy')
            if visibility not in ('visible','occluded','not_visible'):continue
            if visibility=='visible':
                if not valid_point(xy,width,height):raise ValueError('Invalid visible annotation')
                if kind=='reflex' and review.get('reflex_status',{}).get(side)!='identified':continue
            elif xy is not None:raise ValueError('Hidden targets may not have inferred coordinates')
            targets[key]={'xy':xy,'visibility':visibility,'coordinate_valid':visibility=='visible',
                          'visibility_supervised':True,'label_source':'accepted_human_source_record',
                          'annotator':review['annotator']}
        pair=[review.get('iris_endpoints',{}).get(side+'_'+k) for k in ('iris_left','iris_right')]
        radius=review.get('iris_radius_px',{}).get(side)
        if (review.get('scale_method')=='human_horizontal_iris_endpoints'
            and isinstance(radius,(int,float)) and not isinstance(radius,bool) and math.isfinite(radius) and radius>0
            and all(valid_point(p,width,height) for p in pair) and pair[0][0]<pair[1][0]):
            for key,xy in zip((side+'_iris_left',side+'_iris_right'),pair):
                targets[key].update(xy=xy,coordinate_valid=True,label_source='accepted_human_horizontal_iris_endpoints',
                                    annotator=review['annotator'])
    return targets


def select_examples(files,frozen,enriched,manifest):
    frozen_by_hash={r['image_sha256']:r for r in frozen}
    enriched_by_hash={r['image_sha256']:r for r in enriched}
    heldout_subjects={r['subject_id'] for r in frozen if r['split'] in ('val','test')}
    by_hash=defaultdict(list)
    for f in files:by_hash[f['sha256']].append(f)
    selected=[];decisions=[]
    for digest,aliases in sorted(by_hash.items()):
        file=aliases[0];old=frozen_by_hash.get(digest);record=None;reason=None
        if old and old['split']!='train':reason='frozen_'+old['split']+'_excluded_from_train'
        elif old:
            record=copy.deepcopy(enriched_by_hash.get(digest,old))
            record['label_image_path_before_relocation']=record['relative_path']
            record['annotation_provenance']='frozen_TRAIN_with_verified_human_endpoint_enrichment'
        else:
            candidates=[r for r in manifest.get(digest,{}).get('old_annotations',[])
                        if r.get('image_sha256')==digest and r.get('decision')=='accepted'
                        and r.get('cross_dataset_identity_status')=='owner_confirmed_distinct_from_existing_cohorts']
            if not candidates:reason='no_cross_cohort_verified_human_landmarks'
            else:
                source=candidates[-1]
                if source.get('orientation') not in ('unmirrored','mirrored'):reason='orientation_unverified'
                else:
                    try:targets=accepted_targets(source,file['width'],file['height'])
                    except ValueError as exc:reason='invalid_annotation: '+str(exc)
                    else:
                        record={'image_sha256':digest,'subject_id':source['subject_id'],
                                'subject_identity_status':'owner_confirmed','width':file['width'],'height':file['height'],
                                'orientation':source['orientation'],'class_label':LABELS.get(file['folder']),
                                'targets':targets,'split':'train','historical_development_exposure':True,
                                'annotation_provenance':'accepted_human_record_cross_cohort_identity_confirmed',
                                'source_review':source,'prior_training_eligible':source.get('training_eligible'),
                                'training_authorization':'Owner explicitly requested localization training on valid landmark-labelled images in this folder.'}
        if record and record['subject_id'] in heldout_subjects:reason='heldout_subject_overlap';record=None
        if record and (record['width'],record['height'])!=(file['width'],file['height']):reason='label_frame_size_mismatch';record=None
        if file.get('exif_orientation',1)!=1:reason='unsupported_exif_orientation';record=None
        if record and not any(t['coordinate_valid'] for t in record['targets'].values()):reason='no_valid_coordinate_targets';record=None
        if record and reason is None:
            record.update(relative_path=file['source'],folder_relative_path=file['relative_path'],
                          source_aliases=[f['relative_path'] for f in aliases],source_folder_label=file['folder'],
                          gt_bbox_used_as_input=False)
            selected.append(record);reason='selected_train'
        decisions.append({'sha256':digest,'source_files':[a['relative_path'] for a in aliases],
                          'decision':reason,'subject_id':record.get('subject_id') if record else None})
    return selected,decisions


def run(args):
    import torch
    from PIL import Image
    args.output=args.output.resolve();source=args.source.resolve()
    if args.output.exists():raise ValueError('Never overwrite any run')
    if args.output.is_relative_to(source):raise ValueError('Source folder is read only')
    if not torch.cuda.is_available():raise ValueError('CUDA required')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    start=time.monotonic()
    prior=WORKSPACE/'research/hirschberg_training/runs/localizer_improvement_20261122_v1'
    frozen_path=WORKSPACE/'data/splits/hirschberg_602020_v1/all.jsonl'
    enriched_path=prior/'labels/train_enriched.jsonl'
    review_path=WORKSPACE/'data/reviews/hirschberg_review_all_v1/manifest.json'
    frozen=[json.loads(l) for l in frozen_path.read_text(encoding='utf-8').splitlines()]
    enriched=[json.loads(l) for l in enriched_path.read_text(encoding='utf-8').splitlines()]
    manifest={r['sha256']:r for r in json.loads(review_path.read_text(encoding='utf-8'))['items']}
    guards=json.loads((prior/'integrity_after.json').read_text())
    for path in prior.rglob('*'):
        if path.is_file() and 'source_snapshot' not in path.parts and 'plot_cache' not in path.parts:
            guards[str(path)]=sha(path)
    guards[str(frozen_path)]=sha(frozen_path);guards[str(enriched_path)]=sha(enriched_path);guards[str(review_path)]=sha(review_path)
    files=[]
    for path in sorted(source.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:continue
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:width,height=im.size;exif=im.getexif().get(274,1)
        files.append({'source':str(path),'relative_path':path.relative_to(source).as_posix(),
                      'folder':path.relative_to(source).parts[0],'sha256':sha(path),
                      'width':width,'height':height,'exif_orientation':exif})
        guards[str(path)]=files[-1]['sha256']
    trainrows,decisions=select_examples(files,frozen,enriched,manifest)
    review_selection=None
    if getattr(args,'human_reviews',None):
        patch_path=args.human_reviews.resolve();guards[str(patch_path)]=sha(patch_path)
        trainrows,review_selection=apply_reviewed_images_only(trainrows,json.loads(patch_path.read_text(encoding='utf-8-sig')))
    valrows=[r for r in frozen if r['split']=='val']
    assert len({r['image_sha256'] for r in trainrows})==len(trainrows)
    validate_split(trainrows+[r for r in frozen if r['split']!='train'])
    if len(trainrows)<8:raise ValueError('Too few eligible, traceable TRAIN images')
    for path,digest in guards.items():assert sha(WORKSPACE/path)==digest,path
    args.output.mkdir(parents=True)
    if review_selection:
        write(args.output/'human_review_selection.json',review_selection)
        shutil.copyfile(patch_path,args.output/'human_review_input.json')
    write(args.output/'input_manifest.json',files);write(args.output/'eligibility_audit.json',decisions)
    (args.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in trainrows),encoding='utf-8')
    (args.output/'val.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in valrows),encoding='utf-8')
    train=load_local_examples(trainrows,192,torch);val=load_local_examples(valrows,192,torch)
    supervised=[i for i,k in enumerate(TARGETS) if any(e['visibility_mask'][i] for e in train)]
    config={'id':'F192','name':'folder_fresh_random_192','size':192,'balanced_visibility':False,
            'learning_rate':.001,'maximum_epochs':100,'minimum_epochs':20,'early_stopping_patience':20,
            'selection_metric':'coordinate_score','initialization':'fresh random; no historical localizer weights'}
    warm=getattr(args,'initialization','fresh')=='existing'
    initial_path=WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt'
    if warm:
        config.update(id='T192',name='folder_existing_finetune_192',learning_rate=.0001,maximum_epochs=60,
                      minimum_epochs=15,early_stopping_patience=12,
                      initialization=f'existing localizer historically trained on94; new updates use selected{len(trainrows)} only')
    split_summary=json.loads((frozen_path.parent/'summary.json').read_text())
    plan={'source':str(source),'source_files':len(files),'unique_sha256':len(decisions),
          'train_images':len(trainrows),'val_images':len(valrows),'test_inference':False,
          'config':config,'seeds':[42,123,2026],'train_label_counts':label_counts(trainrows),
          'class_counts_metadata_only':dict(Counter(r.get('class_label') for r in trainrows)),
          'eligibility_counts':dict(Counter(r['decision'] for r in decisions)),
          'old_split_files_unchanged':True,'new_training_subset':True,
          'validation_policy':'Original frozen31 VAL retained as development evaluation; no images/subjects moved from VAL/TEST to TRAIN.',
          'excluded_quality_policy':'Only byte-matched, valid human landmark records in this folder. Lost browser annotations are unavailable and not used.',
          'no_gt_bbox_input':True,'no_pseudo_labels':True,'classifier_training':False,'runtime_promoted':False,
          'selection':'VAL normalized coordinate error; representative seed42 fixed; report mean/SD across3 seeds',
          'visibility_limit':'Inspect TRAIN label counts; no visibility calibration or operational iris gating is established.',
          'reviewed_images_only':review_selection is not None,
          'input':'Full stored image RGB letterbox192; no crop seeded from GT bbox',
          'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__)}
    write(args.output/'experiment_plan.json',plan);write(args.output/'integrity_before.json',guards)
    for folder in ('research/hirschberg_training','scripts','tests'):
        for path in (WORKSPACE/folder).glob('*.py'):
            if folder=='scripts' and path.name not in ('train_folder_localizer.py','hirschberg_localizer.py','prepare_hirschberg_602020.py'):continue
            if folder=='tests' and path.name not in ('test_folder_localizer.py','test_localizer_improvement.py'):continue
            dest=args.output/'source_snapshot'/path.relative_to(WORKSPACE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    for rel in ('app/workspace_paths.py',):
        dest=args.output/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(WORKSPACE/rel,dest)
    print(json.dumps({'dataset_ready':plan},ensure_ascii=False),flush=True)
    results=[]
    for seed in plan['seeds']:
        torch.manual_seed(seed)
        if warm:
            initial=torch.load(initial_path,map_location='cpu',weights_only=True)
            initialpath=initial_path
        else:
            fresh=make_localizer(torch)
            initial={'state_dict':fresh.state_dict()}
            initialpath=args.output/f'fresh_initial_seed{seed}.pt';torch.save(initial,initialpath);del fresh
        context={'initial_localizer_sha256':sha(initialpath),'split_sha256':split_summary['split_sha256'],
                 'label_snapshot_sha256':sha(args.output/'train.jsonl'),
                 'selection_subjects':sorted(r['subject_id'] for r in trainrows+valrows),
                 'selection_hashes':sorted(r['image_sha256'] for r in trainrows+valrows)}
        results.append(local_trial(config,seed,train,val,initial,context,args,torch,supervised))
        write(args.output/'localizer_results.json',results)
    for path,digest in guards.items():assert sha(WORKSPACE/path)==digest,path
    assert sorted(r['source'] for r in files)==sorted(str(p) for p in source.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    write(args.output/'integrity_after.json',{path:sha(WORKSPACE/path) for path in guards})
    chosen=next(r for r in results if r['seed']==42)
    shutil.copyfile(args.output/chosen['checkpoint'],args.output/'localizer_best.pt')
    write(args.output/'bundle.json',{'localizer':{'path':'localizer_best.pt','sha256':chosen['sha256'],'size':192,'seed':42},
          'classifier':None,'geometry_requires_classifier_retraining':True,'runtime_promoted':False,'calibrated':False})
    metrics={key:{'mean':statistics.mean(r['metrics']['val'][key] for r in results),
                  'std':statistics.stdev(r['metrics']['val'][key] for r in results)} for key in ('coordinate_score','composite_score')}
    write(args.output/'metrics.json',{'runs':results,'validation_aggregate':metrics,
          'historical_baseline_validation':json.loads((prior/'baseline_metrics.json').read_text())['val'],'test':None})
    write(args.output/'completion.json',{'complete':False,'training_complete':True,'fits':3,'train_images':len(trainrows),
          'val_images':31,'test_inference':False,'historical_localizer_weights_loaded':warm,
          'historical_classifier_weights_loaded':False,'source_files_unchanged':True,'source_hashes_verified':len(guards),
          'seconds':time.monotonic()-start,'runtime_promoted':False})
    report(args.output)


def report(out):
    import os
    plan=json.loads((out/'experiment_plan.json').read_text())
    metrics=json.loads((out/'metrics.json').read_text());runs=metrics['runs'];old=metrics['historical_baseline_validation']
    done=json.loads((out/'completion.json').read_text())
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in runs:
        history=json.loads(((out/r['checkpoint']).parent/'history.json').read_text())
        axes[0].plot([h['epoch'] for h in history],[h['train_loss'] for h in history],label=str(r['seed']))
        axes[1].plot([h['epoch'] for h in history],[h['val']['coordinate_score'] for h in history],label=str(r['seed']))
        assert min(history,key=lambda h:h['val']['coordinate_score'])['epoch']==r['epoch']
        assert sha(out/r['checkpoint'])==r['sha256']
    axes[0].set(title='TRAIN localizer loss',xlabel='Epoch');axes[1].set(title='Validation normalized coordinate error',xlabel='Epoch')
    axes[1].axhline(old['coordinate_score'],linestyle='--',color='red',label='Historical localizer')
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=140);plt.close(fig)
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['seed','epoch','epochs_completed','val_coordinate_score','pupil_mean_px','reflex_mean_px','iris_mean_px','hidden_recall','visible_recall','seconds']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in runs:
            v=r['metrics']['val'];w.writerow({**{k:r[k] for k in ('seed','epoch','epochs_completed','seconds')},'val_coordinate_score':v['coordinate_score'],
                **{kind+'_mean_px':v['by_kind'][kind]['pixel_error']['mean'] for kind in ('pupil','reflex','iris')},
                **{k:v['visibility'][k] for k in ('hidden_recall','visible_recall')}})
    lines=['# Localizer train từ IMAGE_REAL_STRABISMUS','',
           f"Đã train mới3 localizer, seed42/123/2026, chỉ dùng **{plan['train_images']} ảnh TRAIN duy nhất** đủ nhãn và provenance lấy từ `{plan['source']}`. Validation31 giữ nguyên. Không suy luận TEST, không train classifier hoặc thay production.",'',
           'Ảnh train được đối chiếu SHA với nhãn human review đã lưu từ trước. Không dùng phiên chấm browser bị mất. Nguồn nhãn gồm frozen TRAIN đã bổ sung endpoints hợp lệ và các record accepted/human_corrected có xác nhận khác người so với cohort cũ. Các bản ghi từng pending được đưa vào manifest mới sau kiểm tra hash, tọa độ và identity theo yêu cầu train hiện tại; source records cũ không đổi.', '',
           f"Kiểm kê: {plan['source_files']} file, {plan['unique_sha256']} SHA duy nhất. Quyết định theo SHA: {plan['eligibility_counts']}. Danh sách file cụ thể trong eligibility_audit.json. Duplicate chỉ train một lần.",'',
           '## Kết quả Validation','', '| Target | Baseline mean px | New mean px ± seed SD |','|---|---:|---:|']
    for kind in ('pupil','reflex','iris'):
        values=[r['metrics']['val']['by_kind'][kind]['pixel_error']['mean'] for r in runs]
        lines.append(f"| {kind} | {old['by_kind'][kind]['pixel_error']['mean']:.2f} | {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f} |")
    a=metrics['validation_aggregate']['coordinate_score']
    lines+=['',f"Equal-target normalized coordinate error: baseline **{old['coordinate_score']:.5f}**; mới **{a['mean']:.5f} ± {a['std']:.5f}**. Thấp hơn tốt hơn. Thiếu prediction chịu penalty1 trong score; px chỉ tính điểm đo được.",'',
            '| Seed | Best epoch | VAL score | False visible / hidden | Visible recall |','|---|---:|---:|---:|---:|']
    for r in runs:
        v=r['metrics']['val']['visibility'];lines.append(f"| {r['seed']} | {r['epoch']} | {r['metrics']['val']['coordinate_score']:.5f} | {v['false_visible_on_hidden']}/{v['hidden_reference_targets']} | {100*v['visible_recall']:.2f}% |")
    lines+=['','## Phạm vi và giới hạn','',
            (f"Khởi tạo từ localizer hiện có (đã có exposure TRAIN94 trước đây); các bước cập nhật lần này chỉ dùng{plan['train_images']} ảnh được chọn. AdamW LR0.0001, max60, early-stop12." if done['historical_localizer_weights_loaded'] else 'Fresh random initialization cho từng seed; không warm-start từ localizer đã học các ảnh ngoài bộ TRAIN mới. AdamW LR0.001, max100, early-stop20.')+' Input full-image RGB192 letterbox, không lấy GT bbox để crop. Checkpoint chọn bằng VAL coordinate score; đại diện seed42 cố định.',
            f"Nhãn TRAIN: {plan['train_label_counts']}. Folder label eso/exo/nor chỉ là metadata, không được dùng làm landmark hoặc làm feature. Iris visibility chưa được suy từ tọa độ; top/bottom chưa có thì mask khỏi loss. Không thêm occlusion giả hoặc AI proposal thành nhãn thật.",
            'Chỉ có rất ít hidden target và rất ít nhãn iris trên/dưới trong TRAIN; không đủ để chứng minh visibility hoạt động tốt. Nhãn iris chưa review visibility vẫn không được dùng để gate. Không hiệu chuẩn visibility threshold hoặc thay đổi phương pháp geometry.',
            'TRAIN mới là tập con/lần bổ sung đã kiểm tra của folder, không còn94 ảnh như run cũ. Không điều chuyển VAL/TEST để bù số lượng hoặc ép lại tỷ lệ. Split v1 trên đĩa giữ nguyên. Validation31 đã dùng phát triển nhiều lần, kết quả không phải kiểm định độc lập. Baseline lịch sử có TRAIN khác, nên không gán chênh lệch riêng cho một yếu tố.',
            'Không xóa ảnh nguồn. Các ảnh không có nhãn landmark đáng tin cậy, identity chưa rõ hoặc thuộc VAL/TEST cũ không nằm trong TRAIN. Unknown không tự thành normal. Classifier ResNet-50 hiện tại chưa được train lại với geometry của localizer mới.',
            f"Nạp lại strict3 checkpoint thành công; {done['source_hashes_verified']} hash bảo vệ giữ nguyên; thời gian {done['seconds']/60:.2f} phút. Xem input_manifest.json, train.jsonl, val.jsonl, eligibility_audit.json, localizer_results.json, results.csv và source_snapshot/."]
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')
    write(out/'verification.json',{'strict_reloads':3,'hashes_unchanged':True,'test_inference':False,'lost_browser_labels_used':False,'errors':[]})
    done.update(complete=True,artifacts_verified=True,strict_reloads=3);write(out/'completion.json',done)
    print(json.dumps({'complete':True,'train_images':plan['train_images'],'validation':metrics['validation_aggregate']},indent=2),flush=True)
