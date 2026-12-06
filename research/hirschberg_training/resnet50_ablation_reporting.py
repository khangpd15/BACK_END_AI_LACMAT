"""Validate, plot and interpret a completed paired-seed ablation without TEST access."""
import csv
import json
import os
import shutil
import statistics
from pathlib import Path

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.resnet50_reporting import aggregate
from research.hirschberg_training.runner import write
from scripts.prepare_hirschberg_602020 import CLASSES, sha


def report(out):
    read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    plan=read(out/'experiment_plan.json')
    results=read(out/'ablation_results.json')
    completion=read(out/'completion.json')
    assert completion['training_complete'] and len(results)==15
    configs={c['id']:c for c in plan['arms']}
    assert {(r['id'],r['seed']) for r in results}=={(a,s) for a in configs for s in plan['seeds']}
    assert read(out/'integrity_before.json')==read(out/'integrity_after.json')
    for rel,digest in read(out/'integrity_after.json').items():
        assert sha(WORKSPACE/rel)==digest,rel
    histories={f"{r['id']}_seed{r['seed']}":read((out/r['checkpoint']).parent/'history.json') for r in results}
    for r in results:
        assert sha(out/r['checkpoint'])==r['checkpoint_sha256']
        history=histories[f"{r['id']}_seed{r['seed']}"]
        best=min(history,key=lambda row:row['val_nll'])
        assert best['epoch']==r['best_epoch']
        assert abs(best['val_nll']-r['metrics']['val']['nll'])<1e-6
        assert r['strict_reload_verified']
        for split in ('train','val'):
            predictions=read((out/r['checkpoint']).parent/f'{split}_predictions.json')
            assert len(predictions)==plan['split_counts'][split]
            assert {p['subject_id'] for p in predictions}.issubset(set(plan['selection_subjects']))
    # Check pairing explicitly over the common epoch prefix, even with different stopping times.
    schedule_checks=[]
    for seed in plan['seeds']:
        group=[r for r in results if r['seed']==seed]
        assert len({r['initial_rng_sha256'] for r in group})==1
        for epoch in range(min(r['epochs_completed'] for r in group)):
            rows=[histories[f"{r['id']}_seed{seed}"][epoch] for r in group]
            assert len({r['batch_order_sha256'] for r in rows})==1
            assert len({r['brightness_sha256'] for r in rows})==1
        schedule_checks.append({'seed':seed,'common_epochs_verified':min(r['epochs_completed'] for r in group)})
    controls={r['seed']:r for r in results if r['id']=='A0'}
    ranking=[]
    paired={}
    for ident,config in configs.items():
        group=[r for r in results if r['id']==ident]
        stats=aggregate(group)
        for split in ('train','val'):
            stats[split]['per_class_recall']={label:{'mean':statistics.mean(r['metrics'][split]['per_class_recall'][label] for r in group),
                                                    'std':statistics.stdev(r['metrics'][split]['per_class_recall'][label] for r in group)} for label in CLASSES}
        deltas=[{'seed':r['seed'],
                 'delta_val_nll':r['metrics']['val']['nll']-controls[r['seed']]['metrics']['val']['nll'],
                 'delta_val_accuracy':r['metrics']['val']['accuracy']-controls[r['seed']]['metrics']['val']['accuracy'],
                 'delta_val_macro_f1':r['metrics']['val']['macro_f1']-controls[r['seed']]['metrics']['val']['macro_f1']} for r in group]
        paired[ident]={'by_seed':deltas,
                       'mean_delta_nll':statistics.mean(r['delta_val_nll'] for r in deltas),
                       'std_delta_nll':statistics.stdev(r['delta_val_nll'] for r in deltas),
                       'seeds_lower_nll_than_A0':sum(r['delta_val_nll']<0 for r in deltas)}
        ranking.append({'id':ident,'config':config,'aggregate':stats,'runs':group})
    ranking.sort(key=lambda r:(r['aggregate']['val']['nll']['mean'],r['aggregate']['val']['nll']['std'],r['id']))
    selected=ranking[0]
    chosen=next(r for r in selected['runs'] if r['seed']==42)
    write(out/'seed_comparison.json',{'arms':ranking,'paired_vs_A0':paired})
    write(out/'selected_config.json',{'config':selected['config'],'selection':'mean validation NLL, SD tie-break',
          'representative_seed':42,'ranking':[r['id'] for r in ranking],'test_inference':False,'production_change':False})
    write(out/'metrics.json',{'by_arm':{r['id']:r['aggregate'] for r in ranking},
          'selected_seed42':chosen['metrics'],'test':None})
    write(out/'training_history.json',histories)
    write(out/'paired_seed_comparison.json',paired)
    disagreement_counts={}
    paired_predictions=[]
    for seed in plan['seeds']:
        lookups={}
        for ident in configs:
            trial=next(r for r in results if r['id']==ident and r['seed']==seed)
            predictions=read((out/trial['checkpoint']).parent/'val_predictions.json')
            lookups[ident]={p['subject_id']:p for p in predictions}
        assert all(set(rows)==set(lookups['A0']) for rows in lookups.values())
        for subject,base in lookups['A0'].items():
            row={'seed':seed,'subject_id':subject,'relative_path':base['relative_path'],'truth':base['truth']}
            for ident in configs:
                prediction=lookups[ident][subject]
                assert prediction['truth']==base['truth']
                row[ident+'_prediction']=prediction['prediction']
                row[ident+'_correct']=prediction['prediction']==base['truth']
            paired_predictions.append(row)
    for ident in configs:
        disagreement_counts[ident]={
            'arm_only_correct':sum(r[ident+'_correct'] and not r['A0_correct'] for r in paired_predictions),
            'A0_only_correct':sum(r['A0_correct'] and not r[ident+'_correct'] for r in paired_predictions),
            'denominator':'93 validation subject-seed pairs; repeated subjects, not 93 independent patients'}
    write(out/'validation_disagreement_counts.json',disagreement_counts)
    with (out/'validation_paired_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired_predictions[0]))
        writer.writeheader();writer.writerows(paired_predictions)
    if not (out/'classifier_best.pt').exists():
        shutil.copyfile(out/chosen['checkpoint'],out/'classifier_best.pt')
    assert sha(out/'classifier_best.pt')==chosen['checkpoint_sha256']
    write(out/'bundle.json',{'classifier':{'path':'classifier_best.pt','sha256':chosen['checkpoint_sha256'],
          'architecture':'resnet50_branch_ablation_v1','config':selected['config'],'seed':42},
          'localizer':{'path':'research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt',
                       'sha256':plan['localizer_sha256']},'runtime_promoted':False,'calibrated':False})
    fields=['id','arm','seed','geometry_features','total_parameters','trainable_parameters','best_epoch','epochs_completed',
            'train_accuracy','train_nll','val_accuracy','val_balanced_accuracy','val_macro_precision','val_macro_recall',
            'val_macro_f1','val_nll','normal_recall','esotropia_recall','exotropia_recall','seconds','gpu_peak_allocated_bytes']
    with (out/'ablation_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in results:
            vm=r['metrics']['val'];tm=r['metrics']['train']
            writer.writerow({**{k:r[k] for k in ('id','arm','seed','best_epoch','epochs_completed','seconds','gpu_peak_allocated_bytes')},
                             'geometry_features':len(configs[r['id']]['feature_indices']),
                             **{k:r['technical'][k] for k in ('total_parameters','trainable_parameters')},
                             'train_accuracy':tm['accuracy'],'train_nll':tm['nll'],
                             **{'val_'+k:vm[k] for k in ('accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','nll')},
                             **{label+'_recall':vm['per_class_recall'][label] for label in CLASSES}})
    import matplotlib
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ordered=[next(r for r in ranking if r['id']==ident) for ident in configs]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    colors={42:'#1f77b4',123:'#ff7f0e',2026:'#2ca02c'}
    arm_labels=['A0\nFull fusion','A1\nImage only','A2\nGeometry only','A3\nNo iris','A4\nCoordinates only']
    for ax,key,title in zip(axes,('nll','accuracy'),('Validation NLL (lower is better)','Validation accuracy')):
        for i,row in enumerate(ordered):
            stats=row['aggregate']['val'][key]
            ax.errorbar(i,stats['mean'],yerr=stats['std'],fmt='o',capsize=5,color='black',
                        label='Mean +/- SD' if i==0 else None)
            for j,r in enumerate(row['runs']):
                ax.scatter(i+(j-1)*.09,r['metrics']['val'][key],s=25,color=colors[r['seed']],
                           label=f"Seed {r['seed']}" if i==0 else None)
        ax.set(xticks=range(5),xticklabels=arm_labels,title=title,ylabel='Mean +/- seed SD')
        ax.tick_params(axis='x',labelsize=9)
    axes[0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'ablation_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(5,2,figsize=(12,16))
    for row,arm in enumerate(ordered):
        for r in arm['runs']:
            history=histories[f"{r['id']}_seed{r['seed']}"]
            x=[h['epoch'] for h in history]
            axes[row,0].plot(x,[h['train_loss'] for h in history],label=str(r['seed']))
            axes[row,1].plot(x,[h['val_nll'] for h in history],label=str(r['seed']))
        for col,title in enumerate(('TRAIN weighted/smoothed loss','Validation NLL')):
            axes[row,col].set(title=f"{arm['id']} {arm['config']['arm']}: {title}",xlabel='Epoch')
            axes[row,col].legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(20,4))
    for ax,arm in zip(axes,ordered):
        r=next(r for r in arm['runs'] if r['seed']==42);matrix=r['metrics']['val']['confusion_matrix']
        ax.imshow(matrix,cmap='Blues',vmin=0,vmax=12)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['normal','eso','exo'],yticklabels=['normal','eso','exo'],
               xlabel='Predicted',ylabel='Reference',title=f"{arm['id']} VAL seed42")
        for i in range(3):
            for j in range(3):ax.text(j,i,str(matrix[i][j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in selected['runs']:
        history=histories[f"{r['id']}_seed{r['seed']}"]
        for ax,group in zip(axes,('backbone','classification_heads')):
            values=[h['learning_rates_used'].get(group) for h in history]
            if any(v is not None for v in values):ax.plot([h['epoch'] for h in history],values,label=str(r['seed']))
            ax.set(title=f'Selected {selected["id"]}: {group}',xlabel='Epoch',ylabel='LR',yscale='log')
    for ax in axes:
        if ax.lines:ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_rates.png',dpi=150);plt.close(fig)
    lines=['# ResNet-50: Ablation Study nhánh ảnh và geometry','',
           '**Đã chạy 15 lượt mới: 5 cấu hình × seed42/123/2026. Chỉ đánh giá TRAIN94 và Validation31. Không suy luận TEST, không thay localizer hoặc production.**','',
           '## Kết quả ba seed','',
           '| Cấu hình | Geometry | VAL NLL mean ± SD | VAL Accuracy mean ± SD | Macro-F1 mean ± SD | ΔNLL so A0 |','|---|---:|---:|---:|---:|---:|']
    for arm in ordered:
        a=arm['aggregate']['val'];d=paired[arm['id']]
        lines.append(f"| {arm['id']} {arm['config']['arm']} | {len(arm['config']['feature_indices'])} | {a['nll']['mean']:.4f} ± {a['nll']['std']:.4f} | {100*a['accuracy']['mean']:.2f}% ± {100*a['accuracy']['std']:.2f} pp | {a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std']:.4f} | {d['mean_delta_nll']:+.4f} |")
    lines+=['',f"Cấu hình có mean Validation NLL thấp nhất: **{selected['id']} {selected['config']['arm']}**. Checkpoint đại diện luôn là seed42; không chọn seed có accuracy cao nhất. Đây là ứng viên nghiên cứu, chưa thay model đang chạy.",'',
            '## Geometry giúp hay gây nhiễu?','']
    a1=paired['A1'];a3=paired['A3'];a4=paired['A4']
    if a1['mean_delta_nll']>0:
        lines.append(f"Image-only A1 có NLL cao hơn full fusion A0 trung bình {a1['mean_delta_nll']:.4f}. Kết quả phù hợp với geometry có ích trong giao thức hiện tại; A1 thắng A0 ở {a1['seeds_lower_nll_than_A0']}/3 seed nên cần xét độ nhất quán, không suy ra lợi ích độc lập lâm sàng.")
    else:
        lines.append(f"Image-only A1 có NLL thấp hơn full fusion A0 trung bình {-a1['mean_delta_nll']:.4f}, thắng ở {a1['seeds_lower_nll_than_A0']}/3 seed. Full geometry chưa chứng minh lợi ích bổ sung trong giao thức này; có thể liên quan đến nhiễu, redundancy, capacity hoặc tối ưu, chưa xác định cơ chế nhân quả.")
    for ident,description,d in [('A3','Bỏ toàn bộ iris, giữ pupil/reflex',a3),('A4','Bỏ đồng thời confidence và validity, giữ tọa độ',a4)]:
        lines.append(f"{ident}: {description}: ΔNLL={d['mean_delta_nll']:+.4f} ± {d['std_delta_nll']:.4f}, {d['seeds_lower_nll_than_A0']}/3 seed thấp hơn A0. Δ âm là tốt hơn. Chỉ gợi ý nhóm feature đáng điều tra; A4 không tách riêng confidence với validity.")
    lines+=['','Geometry-only A2 đo thông tin dự đoán trong nhánh geometry mà không dùng backbone ảnh; geometry vẫn được sinh từ ảnh bởi localizer, không độc lập về nguồn. Kết quả kém không tự chứng minh từng landmark sai.','',
            '## Recall từng lớp, trung bình ba seed','',
            '| Cấu hình | Normal | Esotropia | Exotropia | Balanced accuracy |','|---|---:|---:|---:|---:|']
    for arm in ordered:
        v=arm['aggregate']['val'];rec=v['per_class_recall']
        lines.append(f"| {arm['id']} | {100*rec['normal']['mean']:.2f}% | {100*rec['esotropia']['mean']:.2f}% | {100*rec['exotropia']['mean']:.2f}% | {100*v['balanced_accuracy']['mean']:.2f}% |")
    lines+=['','## Từng lượt TRAIN/Validation','',
            '| Arm | Seed | Best epoch | TRAIN accuracy | TRAIN NLL | VAL accuracy | VAL NLL |','|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        t,v=r['metrics']['train'],r['metrics']['val']
        lines.append(f"| {r['id']} | {r['seed']} | {r['best_epoch']} | {100*t['accuracy']:.2f}% | {t['nll']:.4f} | {100*v['accuracy']:.2f}% | {v['nll']:.4f} |")
    lines+=['','## Số tham số và ngân sách tối ưu','',
            '| Arm | Total parameters | Trainable parameters | Image features | Geometry inputs |','|---|---:|---:|---:|---:|']
    for arm in ordered:
        technical=arm['runs'][0]['technical']
        lines.append(f"| {arm['id']} | {technical['total_parameters']} | {technical['trainable_parameters']} | {technical['image_feature_size']} | {technical['geometry_input_size']} |")
    lines+=['', 'Mỗi epoch có24 optimizer updates. Xem best_checkpoint_updates/optimizer_steps_completed trong kết quả từng lượt. Geometry-only có thể cần LR hoặc ngân sách riêng; lượt chạm max60 khi NLL vẫn giảm chưa loại trừ underfitting. Không mở thêm tuning dựa trên TEST.', '',
            'validation_paired_predictions.csv đối chiếu5 arm trên từng người/seed để review lỗi. validation_disagreement_counts.json đếm lỗi được sửa hoặc phát sinh so A0;93 cặp người-seed vẫn chỉ có31 người, không phải93 mẫu độc lập.']
    lines+=['','## Kiểm soát kỹ thuật và diễn giải','',
            'Mọi arm khởi tạo từ cùng ImageNet weights và cùng shared head/geometry weights theo seed. Với nhánh bị bỏ, weight được cắt theo cột tương ứng, không sinh thêm RNG. Đã xác minh initial RNG, thứ tự batch và brightness augmentation khớp ở mọi epoch chung. TRAIN order/augmentation được lưu bằng SHA mỗi epoch.',
            'A0 đối chiếu ba seed với run regularization trước; xem control_reproduction.json. Không deserialize classifier cũ để khởi tạo; chỉ đọc metrics lịch sử và hash checkpoint để bảo vệ kết quả cũ.',
            'Mọi classifier nạp lại strict từ file trước khi tính TRAIN/VAL cuối. Kiểm tra frozen backbone và toàn bộ BatchNorm buffers so với pretrained; geometry-only bỏ hẳn backbone, image-only bỏ hẳn geometry branch. Image features=2048, geometry branch=32 khi tồn tại.',
            'Geometry gốc gồm 12 target × (x/width, y/height, confidence từ entropy, validity). A3 dùng16 giá trị pupil/reflex; A4 dùng24 tọa độ. Mean/std fit trên TRAIN94, std floor0.05; chọn cột sau chuẩn hóa. Không dùng GT landmarks làm feature. Confidence không phải xác suất visibility đã hiệu chuẩn.',
            'Giữ AdamW, LR backbone1e-4/head0.000316, WD0.01, batch4, dropout0, smoothing0.1, fine-tune layer3–4, BN frozen; max60 epoch, early-stop12, min15. Model weights không được tối ưu hyperparameter riêng cho từng arm. Khác capacity và early stopping là giới hạn của đối chiếu; không tuyên bố loại bỏ feature xác lập nguyên nhân gây nhiễu.',
            'Localizer vẫn có iris supervision ít và lỗi false-visible đã biết. Geometry được cache từ ảnh gốc; augmentation chỉ đổi brightness của nhánh ảnh, giống giao thức đối chứng. Thí nghiệm chưa kiểm tra recompute geometry sau augmentation.',
            'TRAIN weighted/smoothed loss khác unweighted NLL; không so trực tiếp hai loss này. So TRAIN NLL với VAL NLL để nhận biết khoảng cách fit. Validation chỉ31 ảnh/người, đã dùng lặp lại cho phát triển; chênh lệch nhỏ hoặc không nhất quán giữa seed là bằng chứng chưa đủ. Seed SD không phải confidence interval theo người.',
            'Không dùng thư mục IMAGE_REAL_STRABISMUS hoặc TEST để lựa chọn cấu hình. Các đối chiếu trên thư mục đó đã có exposure lịch sử. Không đưa ảnh mới vào TRAIN, không đổi nhãn/manifest, không deploy.','',
            '## Artifact','',
            'ablation_results.csv/json: 15 lượt; seed_comparison.json và paired_seed_comparison.json: mean/SD và chênh lệch theo seed; metrics.json: TRAIN/VAL; training_history.json: loss/LR/schedule; trials/: checkpoint và prediction TRAIN/VAL của từng arm/seed; bundle.json và classifier_best.pt: ứng viên nghiên cứu; source_snapshot/: source lúc chạy; integrity_before/after.json: hash dữ liệu, localizer và kết quả cũ.','',
            f"Thời gian huấn luyện/kiểm tra: {completion['seconds']/60:.2f} phút; peak allocated GPU {completion['gpu_peak_allocated_bytes']/1024**3:.3f} GiB. Tất cả15 checkpoint được giữ để tái lập."]
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')
    snapshot=out/'source_snapshot/research/hirschberg_training/resnet50_ablation_reporting.py'
    shutil.copyfile(Path(__file__),snapshot)
    required=['experiment_plan.json','ablation_results.csv','ablation_results.json','seed_comparison.json',
              'paired_seed_comparison.json','selected_config.json','metrics.json','training_history.json',
              'validation_paired_predictions.csv','validation_disagreement_counts.json',
              'classifier_best.pt','bundle.json','source_snapshot','learning_curves.png','learning_rates.png',
              'confusion_matrix.png','ablation_comparison.png','experiment_report.md']
    assert all((out/name).exists() for name in required)
    assert not any('test_predictions' in p.name for p in out.rglob('*.json'))
    verification={'trials':15,'strict_reloads':15,'frozen_backbone_bn_verified':True,'hashes_unchanged':True,
                  'paired_schedule_checks':schedule_checks,'test_inference':False,'required_artifacts':required,'errors':[]}
    write(out/'verification.json',verification)
    completion.update(complete=True,artifacts_verified=True,selected_arm=selected['id'],
                      strict_reloads=15,paired_training_schedule_verified=True)
    write(out/'completion.json',completion)
    print(json.dumps({'complete':True,'selected':selected['id'],
                      'arms':{r['id']:r['aggregate']['val'] for r in ordered}},indent=2),flush=True)
