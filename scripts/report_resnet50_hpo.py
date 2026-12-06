import csv,json,os,statistics,argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_hirschberg_602020 import sha,CLASSES

def report(out):
    import torch
    from research.hirschberg_training.resnet50_finetune_search import build_model
    def read(p): return json.loads(p.read_text(encoding='utf-8'))
    done=read(out/'completion.json');assert done['complete'] and not done['current_test_evaluated']
    plan=read(out/'experiment_plan.json');selection=read(out/'selected_config.json'); seeds=read(out/'seed_comparison.json')
    stored=read(out/'search_results.json')
    results=stored['all'] if isinstance(stored,dict) else stored+read(out/'confirmation_results.json');configs={c['id']:c for c in plan['configs']}
    assert len(results)==33
    pretrained=torch.load(Path(plan['weights_path']),map_location='cpu',weights_only=True)
    for result in seeds['seeds']:
        p=out/result['checkpoint']; assert sha(p)==result['sha256']; ck=torch.load(p,map_location='cpu',weights_only=True)
        model=build_model(torch,ck['config']);model.load_state_dict(ck['state_dict'],strict=True)
        assert torch.equal(ck['geometry_mean'],torch.tensor(plan['geometry_mean'])) and torch.equal(ck['geometry_std'],torch.tensor(plan['geometry_std']))
        for name,param in model.image.named_parameters():
            if not param.requires_grad: assert torch.equal(param.detach(),pretrained[name]),name
        if ck['config']['batchnorm']=='frozen':
            for name,value in model.image.named_buffers():
                if name in pretrained and name.endswith(('running_mean','running_var')): assert torch.equal(value,pretrained[name]),name
        model.train(); bns=[m for m in model.image.modules() if isinstance(m,torch.nn.BatchNorm2d)]
        assert all(m.training==(ck['config']['batchnorm']=='trainable') for m in bns)
        assert ck['epoch']==min(read(p.parent/'history.json'),key=lambda e:e['val_nll'])['epoch']
    assert read(out/'integrity_before.json')==read(out/'integrity_after.json')
    for rel,h in read(out/'integrity_before.json').items(): assert sha(ROOT/rel)==h
    assert not list(out.glob('*test*predictions*'))
    winner=min(selection['ranking'],key=lambda r:(r['mean_nll'],r['std_nll'],r['id']));assert winner['id']==selection['config']['id']
    assert sha(out/'classifier_best.pt')==read(out/'bundle.json')['classifier']['sha256']
    with (out/'search_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=list(configs[results[0]['id']])+['seed','nll','accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','best_epoch','seconds','gpu_peak_allocated_bytes']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in results:w.writerow({**configs[r['id']],**{k:r[k] for k in ('seed','best_epoch','seconds','gpu_peak_allocated_bytes')},**{k:r['validation'][k] for k in ('nll','accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1')}})
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    histories=read(out/'training_history.json')
    for name,hist in histories.items():
        config=configs[name.split('_seed')[0]]
        used={'classification_heads':config['head_lr']}
        if config['fine_tuning']!='frozen':used['backbone']=config['backbone_lr']
        for entry in hist:
            entry['learning_rates_used']=dict(used);entry['learning_rates_next']=dict(entry['learning_rates']);used=entry['learning_rates']
    (out/'training_history.json').write_text(json.dumps(histories,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for r in seeds['seeds']:
        hist=histories[selection['config']['id']+'_seed'+str(r['seed'])]
        axes[0].plot([e['train_loss'] for e in hist],label=str(r['seed']));axes[1].plot([e['val_nll'] for e in hist],label=str(r['seed']))
    for ax,title in zip(axes,['TRAIN weighted smoothed loss','Validation unweighted NLL']):ax.set(title=title,xlabel='Epoch');ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    m=read(out/'metrics.json')['val']['confusion_matrix'];fig,ax=plt.subplots(figsize=(5,4));ax.imshow(m,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,title='VALIDATION: selected config, seed42',xlabel='Predicted',ylabel='Reference')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(m[i][j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4));ax.bar(range(27),[r['validation']['nll'] for r in results[:27]]);ax.set(xticks=range(27),xticklabels=[r['id'] for r in results[:27]],ylabel='Validation NLL',title='27 configurations, seed42');ax.tick_params(axis='x',rotation=70,labelsize=7);fig.tight_layout();fig.savefig(out/'hyperparameter_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4));ax.bar([str(r['seed']) for r in seeds['seeds']],[r['metrics']['val']['accuracy'] for r in seeds['seeds']]);ax.set(ylim=(0,1),ylabel='Validation accuracy',xlabel='Seed',title='Selected configuration');fig.tight_layout();fig.savefig(out/'seed_comparison.png',dpi=150);plt.close(fig)
    old={};histtest={}
    for name in ('shared_602020_20261122_v1','resnet18_602020_20261122_v1','resnet50_602020_20261122_v1'):
        metric=read(out.parent/name/'metrics.json');old[name]=metric['val']['classifier'];histtest[name]=metric['test']['classifier']
    hpo18=read(out.parent/'resnet18_hpo_602020_20261122_v1/aggregate_metrics.json');old['ResNet18 tuned mean']= {k:v['mean'] for k,v in hpo18['val'].items()};histtest['ResNet18 tuned mean']=hpo18['test']
    write=lambda n,v:(out/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
    for split in ('train','val'):
        seeds['aggregate'][split]['per_class_recall']={c:{'mean':statistics.mean(r['metrics'][split]['per_class_recall'][c] for r in seeds['seeds']), 'std':statistics.stdev(r['metrics'][split]['per_class_recall'][c] for r in seeds['seeds'])} for c in CLASSES}
    write('seed_comparison.json',seeds)
    write('search_results.json',{'screening':results[:27],'confirmation':results[27:],'all':results})
    write('historical_comparison.json',{'validation':old,'historical_test_read_only':histtest,'new_current_test_evaluation':False})
    mode_summary={};bn_summary={}
    for field,target in [('fine_tuning',mode_summary),('batchnorm',bn_summary)]:
        for val in sorted({c[field] for c in configs.values()}):
            group=[r['validation']['nll'] for r in results[:27] if configs[r['id']][field]==val];target[val]={'mean_screening_nll':statistics.mean(group),'best_nll':min(group),'n':len(group)}
    write('scientific_analysis.json',{'mode_summary':mode_summary,'bn_summary':bn_summary,'bn_effect_causal':False})
    new=seeds['aggregate']['val'];r18=hpo18['val'];gain=r18['nll']['mean']-new['nll']['mean']
    lines=['# ResNet-50 pretrained: validation-only HPO','', '## Protocol', '',
      '33 runs: 27 screening seed42 + top3 configurations with seeds123/2026. Same frozen94/31/31, images, labels, localizer, predicted geometry and TRAIN normalization. No old classifier was deserialized. No current TEST inference was run. Historical TEST scores are retained read-only in historical_comparison.json.',
      '', 'Selected by mean validation NLL, then standard deviation, then ID; representative seed42 fixed in advance. AdamW, ReduceLROnPlateau factor0.5/patience3, max60 epochs, early stopping patience12 (minimum15 epochs). ImageNet V1 normalization; initialization differs from random baselines.','', '## Selected configuration','', '```json',json.dumps(selection['config'],indent=2),'```','', '## Validation comparison','', '| Model | Accuracy | Balanced accuracy | Macro-F1 | NLL |','|---|---:|---:|---:|---:|']
    for name,v in old.items():lines.append(f"| {name} | {v['accuracy']:.4f} | {v['balanced_accuracy']:.4f} | {v['macro_f1']:.4f} | {v['nll']:.4f} |")
    lines.append(f"| ResNet50 HPO mean3 | {new['accuracy']['mean']:.4f} | {new['balanced_accuracy']['mean']:.4f} | {new['macro_f1']['mean']:.4f} | {new['nll']['mean']:.4f} |")
    lines+=['','### Historical TEST only — no new inference','', '| Historical run | Stored accuracy |','|---|---:|']
    for name,v in histtest.items():
        value=v['accuracy']['mean'] if isinstance(v['accuracy'],dict) else v['accuracy']
        lines.append(f'| {name} | {value:.4f} |')
    lines.append('| New ResNet50 HPO | NOT EVALUATED — locked |')
    lines+=['',f"Validation NLL reduction vs tuned ResNet18 mean: {gain:.4f}. Accuracy mean ± sample SD: {new['accuracy']['mean']:.4f} ± {new['accuracy']['std']:.4f}; NLL {new['nll']['mean']:.4f} ± {new['nll']['std']:.4f}. SD across seeds is not a patient confidence interval.",'','## Fine-tuning and BatchNorm','',json.dumps({'fine_tuning':mode_summary,'batchnorm':bn_summary},indent=2),
      '', 'Frozen mode freezes parameters; trainable BN statistics can still adapt running means/variances. With small batches, these estimates are noisy. The BN groups use different hyperparameters, so group differences are observational, not a causal paired test. Layer/mode summaries also confound other parameters; best individual configuration is not proof of a superior mode.',
      '', '## Fit and scientific conclusion','']
    for r in seeds['seeds']:
        tr,va=r['metrics']['train'],r['metrics']['val'];lines.append(f"Seed {r['seed']}: TRAIN accuracy {tr['accuracy']:.4f}, validation {va['accuracy']:.4f}; TRAIN NLL {tr['nll']:.4f}, validation {va['nll']:.4f}; gap {va['nll']-tr['nll']:.4f}. A positive gap and rising validation loss while TRAIN loss falls indicate overfitting; poor fit on both suggests optimization/domain limitations, not automatically insufficient network capacity.")
    lines+=['',('Validation improves numerically versus tuned R18; ' if gain>0 else 'Validation does not improve versus tuned R18; ')+ '31 repeatedly used validation images and selection over33 runs cannot establish genuine generalization. An independent cohort is required before deciding whether the gain warrants model replacement. No clinical accuracy claim or automatic deployment.',
      '', 'Dataset limits: only94 training subjects,31 validation subjects, historical label/development exposure and limited iris/occlusion labels. Localizer is frozen with previously documented hidden-point false visibility; classifier HPO cannot repair its geometry errors. Correlated image/geometry features may encode source/style and localizer biases.',
      '',f"Wall time {done['seconds']/60:.2f} min; GPU peak allocated {done['gpu_peak_allocated_bytes']/1024**3:.3f} GiB; reserved {done['gpu_peak_reserved_bytes']/1024**3:.3f} GiB. Per-trial parameter counts, memory, time, LR and losses are saved in trials/config, validation and training_history.json.",
      '', '## Independent evaluation command', '', '```powershell', '.\\.venv312\\Scripts\\python.exe -B scripts/evaluate_resnet50_independent.py --run '+out.relative_to(ROOT).as_posix()+' --manifest data/independent/cohort.json --output reports/resnet50_independent_v1','```',
      '', 'Manifest must contain cohort_role=independent_test, independence_attested=true and records with relative_path (inside data/independent), image_sha256, subject_id, subject_identity_status=owner_confirmed, orientation, fixation=confirmed, class_label and label_source. The evaluator rejects all historical image hashes/subject IDs and never uses GT landmarks. No independent data currently provided, so this evaluation has not been performed.',
      '', '## Verification','', 'Strict reload three seeds; correct best-epoch selection and configuration ranking; before/after integrity hashes equal. Technical tests cover freeze masks, BN.train state, differential LR, normalization, 2048-d fusion and gradients. TEST remains locked. Source snapshot and checkpoint retention preserve all histories; nonselected generated weights were pruned.']
    lines+=['','## Phân tích khoa học theo các câu hỏi','',
       f"1. **ResNet-50 so với ResNet-18:** NLL validation trung bình {new['nll']['mean']:.4f} so với {r18['nll']['mean']:.4f}, chênh lệch giảm {gain:.4f}. Đây là so sánh validation đã dùng để lựa chọn, không chứng minh cải thiện trên người mới. Patience12 thay10 và BN mới là các yếu tố đồng thay đổi ngoài backbone.",
       '2. **Frozen hay partial fine-tuning:** bảng mode_summary ghi mean/best của mỗi nhóm; các cấu hình còn khác LR, dropout, smoothing và BN nên không thể quy chênh lệch riêng cho chế độ fine-tuning.',
       '3. **Overfitting/underfitting:** đối chiếu TRAIN/validation NLL và learning curves từng seed bên trên. TRAIN tốt hơn rõ validation và validation tăng sau cực tiểu là dấu hiệu overfitting. Nếu cả hai kém, chưa đủ phân biệt underfitting với domain shift, nhãn hoặc tối ưu hóa chưa phù hợp.',
       '4. **BatchNorm/batch nhỏ:** running statistics thật sự cập nhật ở trainable và không cập nhật ở frozen theo kiểm thử. Các nhóm screening không phải cặp đối chứng nên kết quả chỉ gợi ý; cần thí nghiệm paired BN với cùng hparams để kết luận nhân quả.',
       f"5. **Ổn định seed:** SD accuracy {new['accuracy']['std']:.4f}, SD NLL {new['nll']['std']:.4f} trên ba seed. Chỉ ba lần lặp và cùng31 người validation không tạo một kiểm định độc lập.",
       '6. **Đủ để tiếp tục nghiên cứu?** Có thể dùng chênh lệch validation và SD để ưu tiên đối chứng tiếp, nhưng chưa đủ để thay model hoặc kết luận lợi ích thực sự. Bước quyết định là cohort mới đã xác minh, không mở lại TEST cũ hay chọn lại seed có accuracy cao nhất.',
       '7. **Giới hạn dataset/localizer/geometry:** tập TRAIN chỉ94 ảnh; metadata và nhãn có exposure lịch sử; iris/occlusion còn ít nhãn. Localizer và geometry cố định có sai số/visibility đã biết, không được sửa bởi classifier sâu hơn. Cần tách ablation image-only/geometry-only và thêm tham chiếu định vị độc lập trong nghiên cứu sau, không suy từ accuracy classifier rằng localizer đã tốt hơn.']
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')
    required=['experiment_plan.json','search_results.csv','search_results.json','selected_config.json','seed_comparison.json','metrics.json','training_history.json','classifier_best.pt','bundle.json','completion.json','source_snapshot','learning_curves.png','confusion_matrix.png','hyperparameter_comparison.png','seed_comparison.png','experiment_report.md']
    assert all((out/name).exists() for name in required)
    write('verification.json',{'strict_reloads':3,'selection_verified':True,'integrity_verified':True,'current_test_inference':False,'required_artifacts_checked':required,'errors':[]})
    print(json.dumps({'validation':new,'gain_nll_vs_tuned18':gain,'selected':selection['config']},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);report(p.parse_args().run.resolve())
