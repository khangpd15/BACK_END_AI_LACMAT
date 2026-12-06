"""Verify and summarize localization and paired downstream experiments, without TEST."""
import csv
import json
import os
import shutil
import statistics
from pathlib import Path

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.resnet50_reporting import aggregate
from research.hirschberg_training.runner import write
from scripts.prepare_hirschberg_602020 import sha


def report(out):
    read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    plan=read(out/'experiment_plan.json');done=read(out/'completion.json')
    loc=read(out/'localizer_results.json');down=read(out/'downstream_results.json')
    base=read(out/'baseline_metrics.json');selection=read(out/'selected_localizer.json')
    audit=read(out/'labels/label_audit.json');review=read(out/'human_review_status.json')
    assert len(loc)==9 and len(down)==9 and done['training_complete']
    assert {(r['id'],r['seed']) for r in loc}=={(c['id'],s) for c in plan['configs'] for s in plan['seeds']}
    assert {(r['pipeline'],r['seed']) for r in down}=={(p,s) for p in plan['downstream_arms'] for s in plan['seeds']}
    assert read(out/'integrity_before.json')==read(out/'integrity_after.json')
    for rel,digest in read(out/'integrity_after.json').items():assert sha(WORKSPACE/rel)==digest,rel
    for r in loc+down:
        checkpoint=out/r['checkpoint'];assert sha(checkpoint)==r.get('sha256',r.get('checkpoint_sha256'))
        assert r.get('strict_reload',r.get('strict_reload_verified'))
    for r in loc:
        history=read((out/r['checkpoint']).parent/'history.json')
        best=min(history,key=lambda h:h['val']['composite_score'])
        assert r['epoch']==best['epoch']
    groups=[]
    for pipeline in plan['downstream_arms']:
        runs=[r for r in down if r['pipeline']==pipeline];stats=aggregate(runs)
        groups.append({'pipeline':pipeline,'runs':runs,'aggregate':stats})
    groups.sort(key=lambda g:(g['aggregate']['val']['nll']['mean'],g['aggregate']['val']['nll']['std'],g['pipeline']))
    winner=groups[0];chosen=next(r for r in winner['runs'] if r['seed']==42)
    candidate42=next(r for r in loc if r['id']==selection['candidate_id'] and r['seed']==42)
    if not (out/'candidate_localizer_best.pt').exists():
        shutil.copyfile(out/candidate42['checkpoint'],out/'candidate_localizer_best.pt')
    assert sha(out/'candidate_localizer_best.pt')==candidate42['sha256']
    write(out/'candidate_localizer.json',{'id':candidate42['id'],'seed':42,'size':candidate42['size'],
          'path':'candidate_localizer_best.pt','sha256':candidate42['sha256'],
          'metrics':candidate42['metrics'],'research_only':True,'runtime_promoted':False})
    controls={r['seed']:r for r in down if r['pipeline']=='current_localizer_raw48'}
    assert all(abs(r['control_delta_nll'])<1e-6 for r in controls.values())
    paired={g['pipeline']:[{'seed':r['seed'],'delta_val_nll':r['metrics']['val']['nll']-controls[r['seed']]['metrics']['val']['nll'],
                            'delta_val_accuracy':r['metrics']['val']['accuracy']-controls[r['seed']]['metrics']['val']['accuracy']} for r in g['runs']] for g in groups}
    write(out/'seed_comparison.json',{'pipelines':groups,'paired_vs_current':paired})
    write(out/'metrics.json',{'baseline_localizer':base,'localizer_runs':loc,
          'downstream_aggregate':{g['pipeline']:g['aggregate'] for g in groups},'selected_seed42':chosen['metrics'],'test':None})
    if winner['pipeline']=='current_localizer_raw48':
        localizer_path=WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt'
        localizer_size=192;geometry_mode='raw48'
    else:
        candidate=next(r for r in loc if r['id']==selection['candidate_id'] and r['seed']==42)
        localizer_path=out/candidate['checkpoint'];localizer_size=candidate['size']
        geometry_mode='visibility_gated48' if winner['pipeline'].endswith('gated48') else 'raw48'
    for source,name in ((out/chosen['checkpoint'],'classifier_best.pt'),(localizer_path,'localizer_best.pt')):
        target=out/name
        if not target.exists():shutil.copyfile(source,target)
        assert sha(target)==sha(source)
    write(out/'bundle.json',{'classifier':{'path':'classifier_best.pt','sha256':sha(out/'classifier_best.pt'),
          'architecture':'resnet50_branch_ablation_v1','size':192,'seed':42,'pipeline':winner['pipeline']},
          'localizer':{'path':'localizer_best.pt','sha256':sha(out/'localizer_best.pt'),'size':localizer_size},
          'new_localizer_candidate':{'path':'candidate_localizer_best.pt','sha256':candidate42['sha256'],
                                     'size':candidate42['size'],'runtime_promoted':False},
          'geometry_mode':geometry_mode,'visibility_threshold':.5,
          'iris_visibility_supervised':any('iris' in key for key in plan['visibility_supervised_targets']),
          'normalizer':'TRAIN-only mean/std inside classifier checkpoint; std floor .05',
          'runtime_promoted':False,'calibrated':False,'independent_validation':False})
    write(out/'selected_config.json',{'pipeline':winner['pipeline'],'representative_seed':42,
          'localizer_candidate':selection['candidate_id'],'localizer_candidate_passed_rule':selection['candidate_beats_baseline_rule'],
          'runtime_promoted':False,'test_inference':False})
    histories={r['id']+'_seed'+str(r['seed']):read((out/r['checkpoint']).parent/'history.json') for r in loc}
    histories.update({r['pipeline']+'_seed'+str(r['seed']):read((out/r['checkpoint']).parent/'history.json') for r in down})
    write(out/'training_history.json',histories)
    with (out/'localizer_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['id','seed','size','epoch','epochs_completed','coordinate_score','composite_score','hidden_recall','visible_recall',
                'false_visible_on_hidden','hidden_reference_targets','pupil_mean_px','reflex_mean_px','iris_mean_px','seconds']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in loc:
            m=r['metrics']['val'];v=m['visibility']
            w.writerow({**{k:r[k] for k in fields if k in r},'coordinate_score':m['coordinate_score'],
                        'composite_score':m['composite_score'],**{k:v[k] for k in ('hidden_recall','visible_recall','false_visible_on_hidden','hidden_reference_targets')},
                        **{kind+'_mean_px':m['by_kind'][kind]['pixel_error']['mean'] for kind in ('pupil','reflex','iris')}})
    with (out/'downstream_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['pipeline','seed','best_epoch','train_accuracy','train_nll','val_accuracy','val_nll','val_macro_f1','val_balanced_accuracy','seconds']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in down:w.writerow({**{k:r[k] for k in ('pipeline','seed','best_epoch','seconds')},
                **{split+'_'+k:r['metrics'][split][k] for split,keys in [('train',('accuracy','nll')),('val',('accuracy','nll','macro_f1','balanced_accuracy'))] for k in keys}})
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={42:'#1f77b4',123:'#ff7f0e',2026:'#2ca02c'}
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for i,c in enumerate(plan['configs']):
        runs=[r for r in loc if r['id']==c['id']]
        values=([r['metrics']['val']['coordinate_score'] for r in runs],
                [r['metrics']['val']['visibility']['hidden_recall'] for r in runs],
                [r['metrics']['val']['visibility']['visible_recall'] for r in runs])
        for col,(ax,values_i) in enumerate(zip(axes,values)):
            ax.errorbar(i,statistics.mean(values_i),yerr=statistics.stdev(values_i),fmt='ko',capsize=4,
                        label='Mean +/- seed SD' if i==0 and col==0 else None)
            for j,r in enumerate(runs):
                ax.scatter(i+(j-1)*.08,values_i[j],color=colors[r['seed']],s=20,
                           label=f"Seed {r['seed']}" if i==0 and col==0 else None)
    for ax,key,title in zip(axes,('coordinate_score','hidden_recall','visible_recall'),('Normalized coordinate error','Hidden-target recall','Visible-target recall')):
        value=base['val'][key] if key=='coordinate_score' else base['val']['visibility'][key]
        ax.axhline(value,color='red',linestyle='--',label='Old localizer')
        ax.set(xticks=range(3),xticklabels=[c['id'] for c in plan['configs']],title=title)
        ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'localizer_comparison.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    ordered=[next(g for g in groups if g['pipeline']==p) for p in plan['downstream_arms']]
    names=['Old raw48','New raw48','New gated48']
    for ax,key in zip(axes,('nll','accuracy')):
        for i,g in enumerate(ordered):
            stat=g['aggregate']['val'][key];ax.errorbar(i,stat['mean'],yerr=stat['std'],fmt='ko',capsize=4)
            for j,r in enumerate(g['runs']):ax.scatter(i+(j-1)*.08,r['metrics']['val'][key],color=colors[r['seed']],label=str(r['seed']) if i==0 else None)
        ax.set(xticks=range(3),xticklabels=names,title='Validation '+key,ylabel='Mean +/- seed SD')
    axes[0].legend(title='Seed');fig.tight_layout();fig.savefig(out/'downstream_comparison.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for row,c in enumerate(plan['configs']):
        for r in (r for r in loc if r['id']==c['id']):
            h=histories[r['id']+'_seed'+str(r['seed'])];x=[v['epoch'] for v in h]
            axes[row,0].plot(x,[v['train_loss'] for v in h],label=str(r['seed']))
            axes[row,1].plot(x,[v['val']['composite_score'] for v in h],label=str(r['seed']))
        for col,title in enumerate(('TRAIN weighted localizer loss','Validation composite score')):
            axes[row,col].set(title=c['id']+' '+title,xlabel='Epoch');axes[row,col].legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=120);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,g in zip(axes,ordered):
        r=next(r for r in g['runs'] if r['seed']==42);m=r['metrics']['val']['confusion_matrix'];ax.imshow(m,cmap='Blues',vmin=0,vmax=12)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=['normal','eso','exo'],yticklabels=['normal','eso','exo'],title=names[ordered.index(g)]+' VAL42',xlabel='Predicted',ylabel='Reference')
        for i in range(3):
            for j in range(3):ax.text(j,i,str(m[i][j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=140);plt.close(fig)
    lines=['# Cải thiện Localizer và kiểm tra geometry với ResNet-50','',
           '**9 lượt fine-tune localizer và 9 lượt train mới classifier đã hoàn tất. Giữ TRAIN94/VAL31; không suy luận TEST31, không đổi production.**','',
           '## Nhãn được bổ sung thực tế','',
           f"Đã bổ sung **{audit['added_coordinates']} tọa độ iris ngang** từ log human_horizontal_iris_endpoints có reviewer, accepted, đúng SHA ảnh và hash nguồn review. Chỉ điền target còn thiếu trong TRAIN. Không thay manifest đóng băng hoặc tự sửa nhãn cũ. {len(audit['conflicts_not_overwritten'])} xung đột được giữ lại để review, không ghi đè.",
           'Không có visibility iris mới trong log cũ; tọa độ iris không được tự quy thành visible. Top/bottom không suy từ đường tròn. Nhãn pupil/reflex TRAIN hiện có365 visible,11 not_visible và0 occluded; không thể tuyên bố học tốt riêng lớp occluded.', '',
           '## So sánh localizer trên cùng nhãn Validation','',
           '| Model | Coordinate score mean ± SD | Hidden recall | Visible recall | False visible / hidden theo seed |','|---|---:|---:|---:|---|']
    bv=base['val']['visibility']
    lines.append(f"| Old frozen localizer | {base['val']['coordinate_score']:.5f} | {100*bv['hidden_recall']:.2f}% | {100*bv['visible_recall']:.2f}% | {bv['false_visible_on_hidden']}/{bv['hidden_reference_targets']} |")
    for rank in selection['ranking']:
        runs=rank['runs'];vm=[r['metrics']['val']['visibility'] for r in runs]
        lines.append(f"| {rank['id']} | {rank['mean_coordinate']:.5f} ± {statistics.stdev(r['metrics']['val']['coordinate_score'] for r in runs):.5f} | {100*statistics.mean(v['hidden_recall'] for v in vm):.2f}% | {100*statistics.mean(v['visible_recall'] for v in vm):.2f}% | {', '.join(str(v['false_visible_on_hidden'])+'/'+str(v['hidden_reference_targets']) for v in vm)} |")
    selected_loc=[r for r in loc if r['id']==selection['candidate_id']]
    lines+=['','## Sai số pupil/reflex/iris của candidate','',
            '| Nhóm | Old mean px | New mean px ± seed SD | Old P95 px | New P95 px, trung bình seed |','|---|---:|---:|---:|---:|']
    for kind in ('pupil','reflex','iris'):
        old=base['val']['by_kind'][kind]['pixel_error']
        values=[r['metrics']['val']['by_kind'][kind]['pixel_error']['mean'] for r in selected_loc]
        p95=statistics.mean(r['metrics']['val']['by_kind'][kind]['pixel_error']['p95'] for r in selected_loc)
        lines.append(f"| {kind} | {old['mean']:.2f} | {statistics.mean(values):.2f} ± {statistics.stdev(values):.2f} | {old['p95']:.2f} | {p95:.2f} |")
    lines+=['','Các số px dùng đúng cùng reference Validation và kích thước ảnh gốc. Mean/P95 chỉ trên tọa độ đo được; missing prediction được ghi riêng và chịu penalty trong coordinate score. Iris Validation chỉ có36 tọa độ của9 mắt, chưa đại diện cho mọi mắt/điều kiện.','',
            '| Candidate seed | TRAIN false-visible / hidden | VAL false-visible / hidden | VAL loại nhầm visible |','|---|---:|---:|---:|']
    for r in selected_loc:
        t=r['metrics']['train']['visibility'];v=r['metrics']['val']['visibility']
        lines.append(f"| {r['seed']} | {t['false_visible_on_hidden']}/{t['hidden_reference_targets']} | {v['false_visible_on_hidden']}/{v['hidden_reference_targets']} | {v['binary_confusion_matrix'][0][1]}/{v['visible_reference_targets']} |")
    lines+=['','Giảm false-visible có đánh đổi với loại nhầm điểm visible. Class-weighted visibility outputs chưa được hiệu chuẩn; ngưỡng0.5 là đối chứng nghiên cứu cố định, không phải ngưỡng an toàn đã xác minh. Không kích hoạt gating tự động khi chỉ nhìn hidden recall.']
    lines+=['',f"Ứng viên mới để kiểm tra downstream: **{selection['candidate_id']}**. Đạt quy tắc thắng baseline về composite và coordinate gate: **{selection['candidate_beats_baseline_rule']}**. Score=equal-target mean(error/image diagonal)+0.02×binary visibility balanced error. Coordinate mean của candidate phải ≤105% baseline. L1 chỉ thêm nhãn192; L2 thêm nhãn + balanced visibility192; L3 như L2 nhưng256. Cả ba warm-start cùng localizer hiện tại, AdamW1e-4, max60, early-stop12, min15.",'',
            '## ResNet-50 với geometry tính lại','',
            '| Pipeline | VAL NLL mean ± SD | VAL Accuracy mean ± SD | Macro-F1 |','|---|---:|---:|---:|']
    for g in ordered:
        v=g['aggregate']['val'];lines.append(f"| {g['pipeline']} | {v['nll']['mean']:.4f} ± {v['nll']['std']:.4f} | {100*v['accuracy']['mean']:.2f}% ± {100*v['accuracy']['std']:.2f} pp | {v['macro_f1']['mean']:.4f} |")
    raw=next(g for g in groups if g['pipeline']=='new_localizer_raw48')
    current=next(g for g in groups if g['pipeline']=='current_localizer_raw48')
    raw_delta=raw['aggregate']['val']['nll']['mean']-current['aggregate']['val']['nll']['mean']
    lines+=['',f"Mean Validation NLL thấp nhất: **{winner['pipeline']}**. Đại diện luôn seed42. Đây là ứng viên nghiên cứu, không deploy. Cải thiện sai số landmark hoặc visibility không tự đảm bảo phân loại tốt hơn.",
            f"Raw geometry mới có Δmean NLL so với pipeline cũ={raw_delta:+.6f}. Chênh lệch nhỏ so với biến thiên seed không được diễn giải thành cải thiện/thoái hóa chắc chắn. Xem chênh lệch ghép theo seed trong seed_comparison.json.",
            f"candidate_localizer_best.pt là localizer **{selection['candidate_id']}** mới được chọn theo landmark/visibility (seed42), khác với localizer_best.pt trong bundle của pipeline thắng downstream. Nếu pipeline cũ thắng, bundle vẫn dùng localizer cũ; candidate mới được giữ riêng để review, không âm thầm thay thế.",
            'Mỗi pipeline dùng ImageNet khởi tạo, hyperparameter ResNet-50 giữ nguyên từ A0 ablation; không nạp classifier cũ. Geometry do localizer dự đoán; mean/std fit lại trên TRAIN cho từng seed/pipeline. Baseline classifier tái hiện A0 cả3 seed. Geometry raw48 giữ semantics cũ; gated48 dùng ngưỡng p_visible0.5 cố định, xóa4 feature của target bị reject. Chỉ gate target có supervision TRAIN; không gate iris legacy chưa có nhãn visibility.',
            'Classifier nhận ảnh192; localizer có thể nhận256 với transform riêng. Không được thay localizer vào classifier cũ hoặc dùng normalizer cũ. Bundle ghi rõ cả hai kích thước và geometry mode.', '',
            '## Phần cần người review','',
            f"Đã chuẩn bị **{review['images']} ảnh TRAIN** trong human_review/index.html. Còn {review['iris_targets_missing_visibility']} iris target thiếu visibility và {review['targets_missing_coordinate']} target thiếu tọa độ hợp lệ (bao gồm target thực sự hidden, không có nghĩa tất cả cần tọa độ). Nhãn visibility/top/bottom mới **chưa được tạo**. Xem queue.json và labels/label_audit.json.",
            'Review từng target bằng ảnh gốc; AI proposals là gợi ý riêng, không tự trở thành reference. Người review nhập tên, chọn visibility, kiểm tra tọa độ và đánh dấu từng target rồi xuất JSON. Import có kiểm tra hash/người/hệ tọa độ, chỉ TRAIN; visible cần tọa độ trong ảnh, hidden không được gán tọa độ suy đoán.',
            'Lệnh sau khi có nhãn do người review xuất: python -B scripts/improve_hirschberg_localizer.py --human-reviews <workspace_path_to_review.json> --output research/hirschberg_training/runs/localizer_improvement_with_human_labels_v2. Không chạy lại trên thư mục output cũ.', '',
            '## Giới hạn và kiểm chứng','',
            'Visibility Validation chỉ có6 hidden target và không có occluded; không coi các dự đoán sai là nhãn sửa tự động. Iris Validation có ít nhãn bốn điểm và chưa có visibility đối chứng. Gating chưa hiệu chuẩn, cần xem visible recall và coverage cùng hidden recall, không chỉ overall visibility accuracy.',
            'Nhãn review ngang cũ và nhãn snapshot bốn điểm có thể khác protocol; xung đột đã được loại khỏi cập nhật. L1 đối chiếu thay đổi labels + fine-tuning với checkpoint frozen, không tách riêng ảnh hưởng của fine-tuning bổ sung. Thí nghiệm không có warm-start baseline fine-tune với nhãn cũ nên không gán mọi cải thiện cho bổ sung nhãn.',
            'Localizer checkpoint chọn bằng composite Validation; candidate family chọn bằng mean3 seed và coordinate guard. Downstream dùng cùng3 seed cho localizer mới và classifier, nên độ biến thiên chứa cả hai nguồn. Baseline localizer vẫn là một checkpoint frozen; đây không phải đánh giá phương sai localizer baseline qua nhiều seed.',
            'Validation31 đã được dùng nhiều lần trong phát triển; seed SD không phải patient confidence interval. Không có bằng chứng kiểm định lâm sàng độc lập. TRAIN metrics localizer dùng nhãn đã bổ sung nên không so trực tiếp với TRAIN metrics cũ có ít reference hơn.',
            f"Strict reload9 localizer +9 classifier, hash{done['source_hashes_verified']} file bảo vệ không đổi. Thời gian {done['seconds']/60:.2f} phút; peak allocated GPU {done['peak_gpu_allocated_bytes']/1024**3:.3f} GiB. Giữ mọi checkpoint và source_snapshot.", '',
            '## Artifact','',
            'localizer_results.csv/json, downstream_results.csv/json, metrics.json, seed_comparison.json, training_history.json, selected_localizer.json, selected_config.json, bundle.json, localizer_best.pt, classifier_best.pt; localizer_trials/ và downstream/ chứa checkpoint, lịch sử và prediction TRAIN/VAL; human_review/ chứa workspace gán nhãn riêng; labels/ chứa nhãn TRAIN phiên bản mới và provenance.']
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')
    snapshot=out/'source_snapshot/research/hirschberg_training/localizer_improvement_reporting.py'
    shutil.copyfile(Path(__file__),snapshot)
    required=['experiment_report.md','metrics.json','bundle.json','localizer_best.pt','classifier_best.pt','candidate_localizer_best.pt',
              'localizer_results.csv','downstream_results.csv','localizer_comparison.png','downstream_comparison.png',
              'learning_curves.png','confusion_matrix.png','human_review/index.html','labels/label_audit.json']
    assert all((out/p).exists() for p in required)
    assert not list(out.rglob('*test_predictions*'))
    write(out/'verification.json',{'strict_localizer_reloads':9,'strict_classifier_reloads':9,'hashes_unchanged':True,
          'test_inference':False,'required_artifacts':required,'errors':[]})
    done.update(complete=True,artifacts_verified=True,selected_pipeline=winner['pipeline'],
                localizer_candidate=selection['candidate_id'],human_review_pending=True)
    write(out/'completion.json',done)
    print(json.dumps({'complete':True,'selected_pipeline':winner['pipeline'],
          'localizer_candidate':selection['candidate_id'],'localizer_candidate_passed_rule':selection['candidate_beats_baseline_rule'],
          'downstream':{g['pipeline']:g['aggregate']['val'] for g in groups}},indent=2),flush=True)
