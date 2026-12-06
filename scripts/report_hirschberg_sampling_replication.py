"""Verify paired replication and report prespecified seeds separately from seed 42."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, latest, image_path
from scripts.hirschberg_sampling_replication import source_plan, SEEDS, CASES, STEPS, MILESTONES
from scripts.hirschberg_e0_matched_control import weights_digest
from scripts.hirschberg_localizer import network
from scripts.report_hirschberg_e1_control import compare_rows
from scripts.report_hirschberg_e0_control import clustered_interval
from scripts.audit_added25_vector_regression import group_summary, cancellation

METRICS = ('vector_error', 'normalized_vector_error')


def independent_exposure(case, added, seed):
    """Independent random permutation partitioning; no sampler implementation calls."""
    generator = random.Random(seed)
    reference = []
    for _ in range(42):
        order = list(range(268))
        generator.shuffle(order)
        reference.extend(order)
    added = set(added)
    if case == 'uniform':
        values = reference[:8960]
    elif case == 'cap10':
        old = iter(i for i in reference if i not in added)
        new = iter(i for i in reference if i in added)
        values = [next(new) if position % 10 == 0 else next(old) for position in range(1, 8961)]
    else:
        raise ValueError('Unknown case')
    counts = [0]*268
    digest = hashlib.sha256()
    for start in range(0, len(values), 8):
        digest.update(json.dumps(values[start:start+8]).encode())
    for index in values:
        counts[index] += 1
    new_count = sum(counts[i] for i in added)
    return {'counts': counts, 'stream_sha256': digest.hexdigest(),
            'source_counts': {'original': 8960-new_count, 'added': new_count}}


def seed_summary(results, seeds):
    selected = [r for r in results if r['seed'] in seeds]
    assert len(selected) == len(seeds) and len(set(seeds)) == len(seeds)
    return {key: {'mean_delta': statistics.mean(r['deltas'][key] for r in selected),
                  'sample_sd_delta': statistics.stdev(r['deltas'][key] for r in selected),
                  'improved_seeds': sum(r['deltas'][key] < 0 for r in selected), 'seeds': list(seeds)}
            for key in METRICS}


def dump_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict, tuple)) else v for k, v in row.items()} for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    folder = args.run.resolve()
    out = folder/'analysis'
    if not folder.is_relative_to(ROOT) or out.exists() or (folder/'REPORT.md').exists():
        parser.error('Existing workspace run with new analysis/report required')
    protocol = json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    completion = json.loads((folder/'completion.json').read_text(encoding='utf-8'))
    assert protocol['seeds'] == list(SEEDS) and protocol['cases'] == list(CASES)
    assert completion['completed_steps_per_case'] == STEPS and not completion['protected_changes']
    protected = json.loads((folder/'protected_before.json').read_text(encoding='utf-8'))
    assert all(sha(resolve_workspace_path(ROOT/p)) == digest for p, digest in protected.items())
    assert all(sha(resolve_workspace_path(ROOT/p)) == digest for p, digest in protocol['source_code_sha256'].items())
    assert sha(folder/'development_snapshot.json') == protocol['snapshot_sha256']
    snapshot = json.loads((folder/'development_snapshot.json').read_text(encoding='utf-8'))
    val = [r for r in snapshot if r['split'] == 'val']
    added_train = [r for r in snapshot if r['split'] == 'train' and r.get('source_relative_path')]
    assert len(val) == 23 and len(added_train) == 25
    scales_path = resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path) == protocol['scales_sha256']
    scales = latest(scales_path)
    import torch
    torch.set_num_threads(2)
    out.mkdir()
    overlays = out/'overlays'
    overlays.mkdir()
    from PIL import Image, ImageDraw
    results = []
    flat = []
    train_rows = []
    base = resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
    for seed in (42, *SEEDS):
        paths = ({'old': base/'e0_matched_cpu_steps_seed42_v1/added25',
                  'new': base/'e2_added25_cap10_seed42_v1'} if seed == 42 else
                 {'old': folder/f'seed_{seed}/uniform', 'new': folder/f'seed_{seed}/cap10'})
        states = {}
        if seed != 42:
            initial_hashes = []
            for alias, case in (('old', 'uniform'), ('new', 'cap10')):
                initial = torch.load(paths[alias]/'initial.pt', map_location='cpu', weights_only=True)
                initial_hashes.append(weights_digest(initial['state_dict']))
                plan, states[alias] = source_plan(case, protocol['added_indices'], seed)
                assert plan == independent_exposure(case, protocol['added_indices'], seed)
                assert plan == protocol['plans'][f'seed_{seed}/{case}']
                assert plan == json.loads((paths[alias]/'exposures.json').read_text(encoding='utf-8'))
            assert initial_hashes[0] == initial_hashes[1]
        else:
            initial_hashes = [weights_digest(torch.load(p/'initial.pt', map_location='cpu', weights_only=True)['state_dict']) for p in paths.values()]
            assert initial_hashes[0] == initial_hashes[1]
        milestones = []
        for step in ((1120,) if seed == 42 else MILESTONES):
            models = {}
            confusions = {}
            for alias, path in paths.items():
                checkpoint = torch.load(path/f'step_{step:04d}.pt', map_location='cpu', weights_only=True)
                assert checkpoint['step'] == step and checkpoint['architecture'] == 'tiny_unet_eye_v3'
                assert checkpoint['initial_weights_sha256'] == initial_hashes[0]
                assert checkpoint['size'] == 192
                assert all(int(state['step']) == step for state in checkpoint['optimizer_state_dict']['state'].values())
                if seed != 42:
                    assert checkpoint['seed'] == seed and checkpoint['sampler_state'] == states[alias][step]
                    assert checkpoint['protocol_sha256'] == sha(folder/'protocol.json')
                model = network(torch, spatial_logits=True, targets=2)
                model.load_state_dict(checkpoint['state_dict'])
                model.eval()
                models[alias] = model
                saved = json.loads((path/f'validation_step_{step:04d}.json').read_text(encoding='utf-8'))
                confusions[alias] = saved['visibility_confusion']
            rows = compare_rows(val, models, scales, torch)
            for row in rows:
                row.update(seed=seed, step=step, evaluation_split='val')
            summary = group_summary(rows)
            for alias, path in paths.items():
                summary[alias].pop('vector_error_heat_px')
                saved = json.loads((path/f'validation_step_{step:04d}.json').read_text(encoding='utf-8'))
                assert abs(summary[alias]['vector_error']['mean']-saved['summary']['vector_error_px']['mean']) < 1e-8
                assert abs(summary[alias]['normalized_vector_error']['mean']-saved['summary']['vector_error_over_iris_radius']['mean']) < 1e-8
                assert abs(summary[alias]['center_error']['mean']-saved['center_error_px']['mean']) < 1e-8
            assert summary['paired'] == 42 and summary['old']['normalized_vector_error']['count'] == 29
            point = {'step': step, 'summary': summary, 'visibility_confusion': confusions,
                     'by_source': {source: group_summary([r for r in rows if r['image'].split('/')[0] == source])
                                   for source in sorted({r['image'].split('/')[0] for r in rows})},
                     'cancellation': {alias: cancellation(rows, alias) for alias in models}}
            milestones.append(point)
            flat.extend(rows)
            print(json.dumps({'seed': seed, 'step': step, 'e0': summary['old']['vector_error']['mean'], 'e2': summary['new']['vector_error']['mean']}), flush=True)
        final = milestones[-1]
        final_rows = rows
        added_rows = compare_rows(added_train, models, scales, torch)
        for row in added_rows:
            row.update(seed=seed, step=1120, evaluation_split='train')
        train_rows.extend(added_rows)
        added_summary = group_summary(added_rows)
        for alias in models:
            added_summary[alias].pop('vector_error_heat_px')
        deltas = {key: final['summary']['new'][key]['mean']-final['summary']['old'][key]['mean'] for key in METRICS}
        result = {'seed': seed, 'role': 'exploratory' if seed == 42 else 'prespecified replication',
                  'initial_weights_sha256': initial_hashes[0], 'milestones': milestones,
                  'deltas': deltas, 'subject_bootstrap': {key: clustered_interval(final_rows, key) for key in METRICS},
                  'train_only_added_source': added_summary}
        results.append(result)
        worst = sorted([r for r in final_rows if r['paired']], key=lambda r: max(r['old_vector_error'], r['new_vector_error']), reverse=True)[:4]
        for rank, row in enumerate(worst, 1):
            with Image.open(image_path(row['image'])) as source:
                canvas = source.convert('RGB')
            draw = ImageDraw.Draw(canvas)
            radius = max(3, round(canvas.width/180))
            for alias, color in (('gt', 'yellow'), ('old', 'lime'), ('new', 'red')):
                for kind in ('pupil', 'reflex'):
                    x, y = row[alias+'_'+kind]
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)
                draw.line([tuple(row[alias+'_pupil']), tuple(row[alias+'_reflex'])], fill=color, width=2)
            draw.text((5, 5), f'Seed {seed} | GT yellow / E0 green / E2 red', fill='white', stroke_width=1, stroke_fill='black')
            canvas.save(overlays/f'seed_{seed}_worst_{rank}_{row["eye"]}.png')
    replicate_summary = seed_summary(results, SEEDS)
    replication_results = [r for r in results if r['seed'] in SEEDS]
    both_improved = sum(all(r['deltas'][key] < 0 for key in METRICS) for r in replication_results)
    outcome = f'E2 giảm cả hai mean geometry ở {both_improved}/2 seed xác nhận.'
    assert len({r['initial_weights_sha256'] for r in results}) == 3
    final_rows = [r for r in flat if r['step'] == 1120]
    assert len(flat) == 414 and len(final_rows) == 138 and len(train_rows) == 150
    assert all(sha(resolve_workspace_path(ROOT/p)) == digest for p, digest in protected.items())
    result = {'protocol': protocol, 'results': results, 'prespecified_seed_summary': replicate_summary,
              'replication_outcome': outcome, 'both_metrics_improved_seeds': both_improved,
              'checks': {'metrics_reproduced': True, 'independent_exposures_reproduced': True,
                         'protected_count': len(protected), 'protected_changes': [],
                         'test_evaluated': False, 'classifier_modified': False},
              'analysis_code_sha256': {p: sha(resolve_workspace_path(ROOT/p)) for p in ('scripts/report_hirschberg_sampling_replication.py',
                  'scripts/report_hirschberg_e1_control.py', 'scripts/report_hirschberg_e0_control.py')},
              'decision': 'Keep eye_crop_192_v1; replication is development evidence only'}
    (out/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    dump_csv(out/'per_eye_all_milestones.csv', flat)
    dump_csv(out/'per_eye_final.csv', final_rows)
    dump_csv(out/'added_source_train_only.csv', train_rows)
    table = ['| Seed | Vai trò | E0 vector px | E2 vector px | Δ px | E0 / iris | E2 / iris | Δ / iris |',
             '|---|---|---|---|---|---|---|---|']
    for r in results:
        summary = r['milestones'][-1]['summary']
        values = [r['seed'], r['role'], *[f'{v:.6f}' for key in METRICS for v in (
            summary['old'][key]['mean'], summary['new'][key]['mean'], r['deltas'][key])]]
        table.append('| '+' | '.join(map(str, values))+' |')
    lines = ['# Lặp đối chứng sampling E0/E2', '', outcome, '',
             'Hai seed xác nhận 7 và 2026 được chốt trước train. Seed 42 báo riêng vì đã dùng để chọn hướng thử nghiệm.', '',
             'Giữ kiến trúc/loss/decoder, 134 ảnh train, 23 ảnh validation, CPU 4 threads, batch 8, Adam 0.001; mỗi nhánh 1.120 steps. Initial weights bằng nhau trong mỗi cặp và khác giữa seed.', '',
             'Primary: checkpoint cuối 1.120. Δ = E2 − E0; âm là tốt hơn. Không chọn mốc best theo validation.', '',
             *table, '', '## Hai seed xác nhận: mean ± sample SD của chênh lệch', '']
    for key, value in replicate_summary.items():
        lines.append(f"- {key}: {value['mean_delta']:+.6f} ± {value['sample_sd_delta']:.6f}; giảm ở {value['improved_seeds']}/2 seed.")
    lines += ['', 'Chỉ hai seed xác nhận: SD mang tính mô tả, không phải khoảng tin cậy hoặc chứng minh 10% tối ưu.', '',
              '## Khoảng bootstrap theo subject, từng seed', '',
              'Mỗi khoảng mô tả lấy mẫu validation cho hai model cố định, không đo training variance. Hai mắt cùng người luôn lấy mẫu cùng nhau.', '']
    for r in results:
        for key in METRICS:
            low, high = r['subject_bootstrap'][key]['new_minus_old_percentile_95']
            lines.append(f"- Seed {r['seed']} {key}: [{low:+.6f}, {high:+.6f}].")
    lines += ['', '## Diagnostic theo nguồn và zero vector', '']
    for r in results:
        point = r['milestones'][-1]
        for source, group in point['by_source'].items():
            lines.append(f"- Seed {r['seed']}, {source}: E0 {group['old']['vector_error']['mean']:.6f} → E2 {group['new']['vector_error']['mean']:.6f} px.")
        lines.append(f"- Seed {r['seed']}, vector dự đoán zero dù GT khác zero: E0 {point['summary']['old']['zero_predicted_vector_nonzero_gt']} → E2 {point['summary']['new']['zero_predicted_vector_nonzero_gt']} mắt.")
    lines += ['', '## 25 ảnh bổ sung: train-only', '', 'Tất cả 25 ảnh mới thuộc train. Các số sau chỉ là độ khớp in-sample, không phải generalization.', '']
    for r in results:
        summary = r['train_only_added_source']
        lines.append(f"- Seed {r['seed']}: E0 {summary['old']['vector_error']['mean']:.6f} → E2 {summary['new']['vector_error']['mean']:.6f} px.")
    lines += ['', '## Quyết định và giới hạn', '',
              'Giữ model eye_crop_192_v1 và classifier binding. Không promotion tự động. Hai seed mới không chứng minh tỷ lệ 10% tối ưu; validation đã được xem nhiều lần, nguồn mới không có holdout. Không suy ra độ chính xác sàng lọc lâm sàng.', '',
              'Model hiện tại có metric validation lịch sử 4.027541 px / 0.153111. Lịch sử dùng chính sách train/backend khác, nên đây là tham chiếu, không phải đối chứng sampling matched trong từng seed.', '',
              'Metric geometry sử dụng GT-visible; visibility confusion đầy đủ trong comparison.json. Metric này không xác nhận INCONCLUSIVE.', '',
              f"{len(protected)} file bảo vệ không đổi. Sampler/exposure replay độc lập khớp; metric tái tính khớp <1e-8. Không dùng test, sửa annotation hoặc train classifier.", '',
              'Artifacts: 414 dòng validation mọi mốc, 138 dòng checkpoint cuối, 150 dòng train-only, 12 overlay, comparison.json và comparison.png.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    os.environ['MPLCONFIGDIR'] = str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = list(range(3))
    for ax, key, ylabel in zip(axes, METRICS, ('Vector error, source px', 'Error / iris radius')):
        for alias, label in (('old', 'E0 uniform'), ('new', 'E2 cap10')):
            ax.plot(x, [r['milestones'][-1]['summary'][alias][key]['mean'] for r in results], marker='o', label=label)
        ax.set_xticks(x, ['42 (exploratory)', '7 (replication)', '2026 (replication)'])
        ax.set_ylabel(ylabel)
        ax.set_title('Fixed final update 1120')
        ax.grid(alpha=.2)
        ax.legend()
    figure.tight_layout()
    figure.savefig(out/'comparison.png', dpi=150)
    plt.close(figure)
    print(json.dumps({'prespecified_seed_summary': replicate_summary, 'checks': result['checks']}, indent=2))


if __name__ == '__main__':
    main()
