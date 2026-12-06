"""Report completed paired resolution pilot; no inference or promotion."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();folder=args.run.resolve()
    if not folder.is_relative_to(ROOT):parser.error('Workspace run required')
    final=json.loads((folder/'completion.json').read_text());config=json.loads((folder/'config.json').read_text())
    assert final['steps_each']==config['steps']==280 and not final['model_promoted']
    protected=json.loads((folder/'protected_before.json').read_text())
    changes=[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h];assert not changes
    reports={size:json.loads((folder/f'input{size}/final_validation.json').read_text()) for size in ('192','256')}
    baseline=json.loads((folder/'retained_baseline_validation.json').read_text())
    assert all(r['images']==23 and r['summary']['measurable_reference_eyes']==42 and r['center_error_px']['count']==88 and r['summary']['vector_error_over_iris_radius']['count']==29 for r in [baseline,*reports.values()])
    a={(d['image'],d['eye']):d for d in reports['192']['details']};b={(d['image'],d['eye']):d for d in reports['256']['details']}
    assert set(a)==set(b)
    per_eye=[]
    for key,d in a.items():
        other=b[key];assert d['truth']==other['truth']
        per_eye.append({'image':key[0],'eye':key[1],'source':d['source'],'vector_error192_px':d['vector_error_px'],
                        'vector_error256_px':other['vector_error_px'],'delta256_minus192_px':other['vector_error_px']-d['vector_error_px'],
                        'normalized_error192':d['vector_error_over_iris_radius'],'normalized_error256':other['vector_error_over_iris_radius'],
                        'gt_zero_vector':d['truth']['distance_px']==0,'visible_pair192':d['predicted_pair_visible'],'visible_pair256':other['predicted_pair_visible']})
    (folder/'paired_per_eye.json').write_text(json.dumps(per_eye,indent=2))
    lines=['# Pilot fine-tune resolution192/256','',
           'Hai nhánh train xong 280 updates từ cùng retained weights, cùng 134 ảnh train/268 mắt và chuỗi minibatch. Input resolution192 là đối chứng matched; Gaussian sigma giữ độ rộng tương đối. Không train 12 người fullface hoặc dùng test.',
           '', '| Model | Center px | Vector px | Vector / iris | Visible pairs |','|---|---|---|---|---|']
    for name,r in [('Retained192 trước fine-tune',baseline),('Fine-tune192',reports['192']),('Fine-tune256',reports['256'])]:
        lines.append(f'| {name} | {r["center_error_px"]["mean"]:.4f} | {r["summary"]["vector_error_px"]["mean"]:.4f} | {r["summary"]["vector_error_over_iris_radius"]["mean"]:.4f} | {r["summary"]["predicted_visible_pair_count"]}/42 |')
    # Primary bootstrap: all 23 validation people, each cluster carries its
    # valid-eye numerator/count. Do not treat 29 eyes as independent or drop
    # people with no scale from the resampling population.
    import numpy as np
    rows=json.loads((folder/'development_snapshot.json').read_text())
    people={r['subject_id']:[0.,0] for r in rows if r['split']=='val'}
    subjects_by_path={r['relative_path']:r['subject_id'] for r in rows if r['split']=='val'}
    for key,d in a.items():
        if d['vector_error_over_iris_radius'] is not None:
            value=people[subjects_by_path[d['image']]]
            value[0]+=b[key]['vector_error_over_iris_radius']-d['vector_error_over_iris_radius'];value[1]+=1
    assert len(people)==23 and sum(v[1] for v in people.values())==29
    clusters=np.array(list(people.values()));rng=np.random.default_rng(31415)
    resampled=clusters[rng.integers(0,23,(10000,23))].sum(1)
    valid=resampled[:,1]>0
    bootstrap=resampled[valid,0]/resampled[valid,1]
    difference={'resampled_subjects':23,'valid_scale_eyes':29,'mean':float(clusters[:,0].sum()/clusters[:,1].sum()),
                'bootstrap95':np.quantile(bootstrap,[.025,.975]).tolist(),'zero_denominator_resamples':int((~valid).sum())}
    (folder/'primary_subject_bootstrap.json').write_text(json.dumps(difference,indent=2))
    lines+=['','Primary endpoint: final280; không chọn best milestone. Cùng23 validation, 88 visible centers, 42 measurable eyes, 29 scale-valid eyes.',
            '',f'Primary paired normalized-eye delta256-192: {difference["mean"]:.6f}; bootstrap95 {difference["bootstrap95"]}; resample đủ23 validation people, 29 valid-scale eyes. Trainer completion.json còn có conditional diagnostic chỉ trên subjects có scale; không dùng diagnostic đó thay primary cluster bootstrap. Đây là validation đã xem nhiều lần và một training seed; không là clinical accuracy hoặc replication.',
            '',f'Raw vector cải thiện ở {sum(r["delta256_minus192_px"]<0 for r in per_eye)}/42 mắt; không loại outlier, zero vectors hoặc visibility failures.',
            '', '## Theo nguồn','']
    for source in reports['192']['by_source']:
        x=reports['192']['by_source'][source];y=reports['256']['by_source'][source]
        lines.append(f'- {source}: vector px192={x["vector_error_px"]["mean"]:.4f}, px256={y["vector_error_px"]["mean"]:.4f}; norm192={x["vector_error_over_iris_radius"]["mean"]:.4f}, norm256={y["vector_error_over_iris_radius"]["mean"]:.4f}.')
    candidate256=final['results']['256'];candidate192=final['results']['192'];old=final['baseline']
    both_vs_old=candidate256['vector_px']<old['vector_px'] and candidate256['vector_over_iris']<old['vector_over_iris']
    both_vs_control=candidate256['vector_px']<candidate192['vector_px'] and candidate256['vector_over_iris']<candidate192['vector_over_iris']
    lines+=['','## Quyết định','',
            f'256 tốt hơn retained192 trên cả raw và normalized vector: {both_vs_old}. Tốt hơn matched fine-tune192 trên cả hai: {both_vs_control}.',
            'Không promotion tự động từ pilot một seed. Retained eye_crop_192_v1/best.pt và classifier hiện tại giữ nguyên; checkpoint mới chỉ là experimental. Không evaluate 12 reference để chọn size. Nếu không tốt hơn baseline thì không gọi đây là bản nâng cấp.',
            '',f'{len(protected)} protected files không đổi; target192 parity đã kiểm tra trên cả268 mắt train. Exposure2240 mắt mỗi nhánh, không drop-tail; architecture/loss formula/crop/decoder gốc giữ nguyên.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    verification={'protected_count':len(protected),'protected_changes':changes,'final_updates_per_case':280,
                  'source_code_sha256_verified':sha(resolve_workspace_path(ROOT/'scripts/hirschberg_resolution_finetune_pilot.py'))==config['source_code_sha256'],
                  'same_gt_cases':42,'visible_centers':88,'normalized_eyes':29,'checkpoints':{size:sha(folder/f'input{size}/step_280.pt') for size in ('192','256')},
                  'model_promoted':False,'fullface12_trained':False,'fullface12_evaluated':False,'test_evaluated':False}
    assert verification['source_code_sha256_verified']
    (folder/'verification.json').write_text(json.dumps(verification,indent=2));print(json.dumps({'results':final['results'],'baseline':old,'protected':len(protected),'256_better_than_baseline':both_vs_old,'256_better_than_control':both_vs_control},indent=2))


if __name__=='__main__':main()
