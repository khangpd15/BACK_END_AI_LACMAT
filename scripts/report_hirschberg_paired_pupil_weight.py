"""Read fixed final pupil-weight pilot; report paired endpoints without promotion."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha
from scripts.hirschberg_paired_pupil_weight_pilot import AUDIT,PRIOR,PROTOCOL


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    folder=args.run.resolve();assert folder.is_relative_to(ROOT)
    c=json.loads((folder/'config.json').read_text());done=json.loads((folder/'completion.json').read_text())
    assert done['steps']==280 and not done['model_promoted'] and not done['test_used'] and not done['fullface12_used']
    assert sha(PROTOCOL)==c['protocol_sha256'] and sha(resolve_workspace_path(ROOT/'scripts/hirschberg_paired_pupil_weight_pilot.py'))==c['source_code_sha256']
    protected=json.loads((folder/'protected_before.json').read_text())
    changed=[name for name,h in protected.items() if not (resolve_workspace_path(ROOT/name)).is_file() or sha(resolve_workspace_path(ROOT/name))!=h];assert not changed
    old=json.loads((AUDIT/'summary.json').read_text())['metrics'];r=done['weighted_summary']
    report=json.loads((folder/'final_validation.json').read_text())
    metrics={}
    for label,key in [('Retained192','retained192_argmax'),('Matched192','finetune192_argmax')]:
        m=old[key]
        metrics[label]={'pupil_px':m['pupil_error_paired']['mean'],'reflex_px':m['reflex_error_paired']['mean'],
                        'vector_px':m['vector_error_px']['mean'],'vector_over_iris':m['normalized_vector_error']['mean'],
                        'center_all_px':m['center_error_px']['mean'],'visible_pairs':m['visible_pairs']}
    metrics['Paired pupil weight2']={'pupil_px':r['paired']['pupil_error']['mean'],'reflex_px':r['paired']['reflex_error']['mean'],
                                     'vector_px':r['paired']['vector_error']['mean'],'vector_over_iris':r['paired']['normalized_vector_error']['mean'],
                                     'center_all_px':report['center_error_px']['mean'],'visible_pairs':r['visible_pairs']}
    assert report['center_error_px']['count']==88 and r['paired_visible_centers']['count']==84 and r['unpaired_visible_centers']['count']==4
    assert done['primary_vs_matched192']['subjects']==23 and done['primary_vs_matched192']['normalized_eyes']==29
    lines=['# Pilot tăng trọng số pupil trên mắt có đủ hai tâm','',
           'Đã chạy đủ 280 updates, seed31415, 134 ảnh train/268 eye crops. Chỉ đổi spatial CE: pupil weight2 khi cả hai GT centers visible, reflex weight1; chuẩn hóa theo tổng visible weights. Kiến trúc, crop, input192, argmax và visibility loss giữ nguyên. Đối chứng matched192 dùng checkpoint của lần chạy trước, cùng initial weights, index plan, số steps, optimizer/lr và phiên bản Torch; không train lại đối chứng.',
           '', '| Model | Pupil paired px | Reflex paired px | Vector px | Vector / iris | Center all px | Visible pairs |',
           '|---|---|---|---|---|---|---|']
    for name,m in metrics.items():
        lines.append(f'| {name} | {m["pupil_px"]:.4f} | {m["reflex_px"]:.4f} | {m["vector_px"]:.4f} | {m["vector_over_iris"]:.4f} | {m["center_all_px"]:.4f} | {m["visible_pairs"]}/42 |')
    delta=done['primary_vs_matched192']
    lines+=['',f'Primary delta weight2 − matched192: {delta["mean_delta"]:.6f}; bootstrap95 {delta["bootstrap95"]}. Resample đủ23 subject clusters, giữ29 normalized paired eyes; raw vector tốt hơn ở {delta["raw_vector_improved_eyes"]}/42 mắt.',
            '', 'Kết luận: pilot này chưa cải thiện endpoint geometry. Pupil mean gần như không đổi (3.9937 →3.9930 px); normalized vector mean kém hơn đối chứng (0.1588 →0.1633), CI chứa0. Retained model vẫn tốt hơn về point estimate normalized vector (0.1531). Giữ model gốc; không tăng thêm weight hoặc thử seed khác trong pilot này.',
            '', 'So với retained baseline: '+json.dumps(done['secondary_vs_retained']),
            '', 'Center trên cùng84 paired points: '+json.dumps(r['paired_visible_centers']),
            'Center trên4 unpaired visible points: '+json.dumps(r['unpaired_visible_centers']),
            'Matched192 trước weighting: paired84 mean2.9374 px; unpaired4 mean11.7251 px. Gain center tổng3.3369 →2.9003 xuất phát từ4 unpaired points; paired centers hơi kém (2.9374 →2.9422). Không dùng center tổng để kết luận geometry tốt hơn.',
            '', 'Phân rã vector MSE = pupil MSE + reflex MSE −2 error_dot: '+json.dumps(r['mse_decomposition']),
            '', 'Train-only diagnostic (262 GT-paired eyes,112 scale-valid eyes) được lưu trước updates. Lỗi train là độ khớp training data, không là generalization. Không chọn samples/coef theo diagnostic, không sửa GT zero vectors. Xem train_only_diagnostics.json để đọc theo nguồn và zero-vector subgroup.',
            '', 'Validation đã được xem nhiều lần, chỉ một training seed. Đây là pilot thăm dò; không chọn best milestone, không đánh giá fullface12/test, không suy ra chẩn đoán. Không promote checkpoint hoặc thay CNN/classifier hiện tại. Experimental checkpoint chỉ xuất geometry proposals để human review.',
            '', f'{len(protected)} file nguồn/annotation/checkpoint/report cũ được kiểm tra SHA256 và giữ nguyên. Chi tiết: completion.json, weighted_validation_attribution.json, final_validation.json.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'report_summary.json').write_text(json.dumps({'metrics':metrics,'primary':delta,'protected_count':len(protected),'protected_changes':changed},indent=2))
    print(json.dumps({'metrics':metrics,'primary':delta,'protected_count':len(protected)},indent=2))


if __name__=='__main__':main()
