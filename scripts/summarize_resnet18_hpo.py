"""Verify and report a completed search without selecting models using TEST."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.hirschberg_training.resnet18_finetune_search import build_model, WEIGHTS_SHA256
from scripts.prepare_hirschberg_602020 import CLASSES, sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def summarize(output):
    import torch
    output = output.resolve()
    completion = read(output / 'completion.json')
    if not completion['complete']:
        raise ValueError('Search not complete')
    plan, selection = read(output / 'search_plan.json'), read(output / 'selection.json')
    screening, confirmations = read(output / 'screening_results.json'), read(output / 'confirmation_results.json')
    evaluated, aggregate = read(output / 'selected_seed_metrics.json'), read(output / 'aggregate_metrics.json')
    retained = read(output / 'checkpoint_retention.json')
    configs = {c['id']: c for c in plan['configs']}
    assert len(screening) == 27 and len(confirmations) == 6
    assert {r['id'] for r in screening} == set(configs) and all(r['seed'] == 42 for r in screening)
    top = sorted(screening, key=lambda r: (r['validation']['nll'], r['id']))[:3]
    assert {(r['id'], r['seed']) for r in confirmations} == {(r['id'], s) for r in top for s in (123, 2026)}
    ranking = []
    for leader in top:
        runs = [leader] + [r for r in confirmations if r['id'] == leader['id']]
        ranking.append((statistics.mean(r['validation']['nll'] for r in runs), leader['id']))
    assert selection['config']['id'] == min(ranking)[1]
    assert selection['selected_single_seed'] == 42 and not selection['test_seen_before_selection']
    assert {r['seed'] for r in evaluated} == {42, 123, 2026}
    summary = read(ROOT / 'data/splits/hirschberg_602020_v1/summary.json')
    for split, expected in summary['split_sha256'].items():
        assert sha(ROOT / f'data/splits/hirschberg_602020_v1/{split}.jsonl') == expected
    for relative, expected in summary['source_sha256'].items():
        assert sha(ROOT / relative) == expected
    rows = [json.loads(line) for line in (ROOT / 'data/splits/hirschberg_602020_v1/all.jsonl').read_text(encoding='utf-8').splitlines()]
    for row in rows:
        assert sha(ROOT / row['relative_path']) == row['image_sha256']
    test_rows = [r for r in rows if r['split'] == 'test']
    weights = Path(plan['pretrained_path'])
    assert sha(weights) == WEIGHTS_SHA256
    pretrained = torch.load(weights, map_location='cpu', weights_only=True)
    for result in evaluated:
        path = output / result['checkpoint']
        assert sha(path) == result['sha256']
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = build_model(torch, checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        assert checkpoint['config'] == selection['config']
        assert checkpoint['seed'] == result['seed']
        history = read(path.parent / 'history.json')
        assert checkpoint['epoch'] == min(history, key=lambda e: e['val_nll'])['epoch']
        assert not any(r['subject_id'] in checkpoint['selection_subjects'] or r['image_sha256'] in checkpoint['selection_hashes'] for r in test_rows)
        for name, parameter in model.image.named_parameters():
            if not parameter.requires_grad:
                assert torch.equal(parameter.detach(), pretrained[name]), 'Frozen parameter changed: ' + name
        for name, value in model.image.named_buffers():
            if name in pretrained and name.endswith(('running_mean', 'running_var')):
                assert torch.equal(value, pretrained[name]), 'BN statistics changed: ' + name
    for entry in retained:
        assert (output / entry['path']).is_file() == entry['retained']
    assert sum(r['retained'] for r in retained) == len(list((output / 'trials').rglob('classifier_best.pt'))) == 3
    for split in ('train', 'val', 'test'):
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'nll'):
            values = [r['metrics'][split][metric] for r in evaluated]
            assert math.isclose(statistics.mean(values), aggregate[split][metric]['mean'])
            assert math.isclose(statistics.stdev(values), aggregate[split][metric]['std'])
    old_metrics = {}
    for name, label in [('shared_602020_20261122_v1', 'CNN nhỏ, random'),
                        ('resnet18_602020_20261122_v1', 'ResNet-18, random'),
                        ('resnet50_602020_20261122_v1', 'ResNet-50, random')]:
        old = output.parent / name
        bundle = read(old / 'bundle.json')
        for role in ('localizer', 'classifier'):
            assert sha((old / bundle[role]['path']).resolve()) == bundle[role]['sha256']
        old_metrics[label] = read(old / 'metrics.json')['test']['classifier']
    audit = ROOT / 'audits/resnet18_hpo_602020_20261122'
    audit.mkdir(parents=True, exist_ok=True)
    evidence = {'trials_verified': 33, 'source_images_verified': len(rows), 'historical_label_sources_verified': 3,
                'strict_checkpoint_reloads': 3, 'frozen_parameters_unchanged': True, 'batchnorm_statistics_fixed': True,
                'configuration_selection_verified': True, 'single_model_seed_fixed_in_advance': 42,
                'test_subject_hash_leakage': False, 'retained_checkpoints': 3,
                'previous_models_unchanged': True, 'errors': []}
    (audit / 'verification.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    with (output / 'all_trials.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = ['id', 'seed', 'fine_tuning', 'backbone_lr', 'head_lr', 'weight_decay', 'batch_size', 'dropout',
                  'label_smoothing', 'best_epoch', 'epochs_completed', 'val_nll', 'val_accuracy', 'val_macro_f1', 'seconds']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in screening + confirmations:
            writer.writerow({**configs[result['id']], 'seed': result['seed'], 'best_epoch': result['best_epoch'],
                             'epochs_completed': result['epochs_completed'], 'val_nll': result['validation']['nll'],
                             'val_accuracy': result['validation']['accuracy'], 'val_macro_f1': result['validation']['macro_f1'],
                             'seconds': result['seconds']})
    os.environ['MPLCONFIGDIR'] = str(output / 'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(12, 4))
    ordered = sorted(screening, key=lambda r: r['validation']['nll'])
    colors = {'frozen': '#7788bb', 'layer4': '#339966', 'layer3_4': '#dd9944'}
    axis.bar(range(len(ordered)), [r['validation']['nll'] for r in ordered],
             color=[colors[configs[r['id']]['fine_tuning']] for r in ordered])
    axis.set(xticks=range(len(ordered)), xticklabels=[r['id'] for r in ordered], ylabel='Validation NLL (lower is better)',
             title='27 predefined configurations, screening seed42')
    axis.tick_params(axis='x', rotation=65, labelsize=8)
    from matplotlib.patches import Patch
    axis.legend(handles=[Patch(color=color, label=label) for label, color in colors.items()], fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'validation_search.png', dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4))
    for result in sorted(evaluated, key=lambda r: r['seed']):
        history = read((output / result['checkpoint']).parent / 'history.json')
        axis.plot([r['epoch'] for r in history], [r['val_nll'] for r in history], label=f"seed {result['seed']}")
    axis.set(xlabel='Epoch', ylabel='Validation NLL', title='Selected configuration: three seeds')
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / 'selected_learning_curves.png', dpi=150)
    plt.close(fig)
    final = next(r for r in evaluated if r['seed'] == 42)
    fig, axis = plt.subplots(figsize=(5, 4))
    matrix = final['metrics']['test']['confusion_matrix']
    axis.imshow(matrix, cmap='Blues')
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel='Predicted', ylabel='Reference', title='Selected configuration, fixed seed42: TEST31')
    for i in range(3):
        for j in range(3):
            axis.text(j, i, str(matrix[i][j]), ha='center', va='center')
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=150)
    plt.close(fig)
    config = selection['config']
    mode_name = {'frozen': 'Frozen backbone', 'layer4': 'Layer 4', 'layer3_4': 'Layer 3–4'}[config['fine_tuning']]
    lines = ['# ResNet-18 pretrained: tìm siêu tham số — 22/11/2026', '',
             'Đã sàng lọc 27 cấu hình với seed42, sau đó xác nhận ba cấu hình tốt nhất với seed123 và seed2026: **33 lượt train**. '
             'Chọn cấu hình bằng NLL validation trung bình trên ba seed; checkpoint đại diện luôn lấy **seed42 đã định trước**, không chọn seed theo TEST.', '',
             '## Cấu hình được chọn', '', '| Tham số | Giá trị |', '|---|---|',
             f"| ID | {config['id']} |", f'| Fine-tuning | {mode_name} |',
             f"| LR backbone ban đầu | {config['backbone_lr']:.8g}{' (không cập nhật vì frozen)' if config['fine_tuning']=='frozen' else ''} |",
             f"| LR head ban đầu | {config['head_lr']:.8g} |", f"| Weight decay | {config['weight_decay']} |",
             f"| Batch size | {config['batch_size']} |", f"| Dropout cả geometry/fusion | {config['dropout']} |",
             f"| Label smoothing | {config['label_smoothing']} |", '| Optimizer | AdamW |',
             '| Scheduler | ReduceLROnPlateau, factor0.5, patience3 |', '| Random seeds | 42, 123, 2026 |', '',
             f"Seed42 chọn epoch **{final['best_epoch']}**. Thời gian toàn bộ search: **{completion['seconds']/60:.2f} phút** (không gồm tổng hợp báo cáo).", '',
             '## Kết quả TEST trên cùng 31 ảnh', '', '| Model | Accuracy | Balanced accuracy | Macro-F1 | NLL |', '|---|---:|---:|---:|---:|']
    for label, metric in list(old_metrics.items()) + [('ResNet-18 pretrained HPO, seed42', final['metrics']['test'])]:
        lines.append(f"| {label} | {100*metric['accuracy']:.2f}% | {100*metric['balanced_accuracy']:.2f}% | {metric['macro_f1']:.4f} | {metric['nll']:.4f} |")
    lines.extend(['', 'Ba seed của cấu hình đã chọn:', '', '| Seed | Epoch chọn | Validation accuracy | TEST đúng /31 | TEST accuracy | TEST macro-F1 |', '|---|---:|---:|---:|---:|---:|'])
    for result in sorted(evaluated, key=lambda r: r['seed']):
        metric = result['metrics']['test']
        correct = sum(metric['confusion_matrix'][i][i] for i in range(3))
        lines.append(f"| {result['seed']} | {result['best_epoch']} | {100*result['metrics']['val']['accuracy']:.2f}% | {correct} | {100*metric['accuracy']:.2f}% | {metric['macro_f1']:.4f} |")
    a = aggregate['test']
    lines.extend(['', f"TEST accuracy trung bình ± độ lệch chuẩn giữa ba seed: **{100*a['accuracy']['mean']:.2f}% ± {100*a['accuracy']['std']:.2f} điểm phần trăm**. "
                  f"Macro-F1: **{a['macro_f1']['mean']:.4f} ± {a['macro_f1']['std']:.4f}**. Đây là biến thiên giữa seed, không phải khoảng tin cậy theo bệnh nhân.", '',
                  '## Điều kiện và giới hạn', '',
                  '- Giữ split 94 TRAIN /31 validation /31 TEST, localizer và 48 feature geometry dự đoán. Mean/std geometry khớp baseline; không đưa tọa độ nhãn vào classifier.',
                  '- Trọng số ImageNet ResNet-18 trong cache được xác minh SHA-256 đầy đủ. Chuẩn hóa ảnh theo mean/std ImageNet; tất cả BatchNorm giữ running statistics cố định cho batch nhỏ.',
                  '- Mỗi chế độ frozen/layer4/layer3–4 có chín cấu hình. Ba mức của mỗi trục được bao phủ trong kế hoạch định trước; không vét hết mọi tổ hợp. LR dùng đầu, giữa log và cuối của khoảng được đề xuất.',
                  '- Tối đa 60 epoch/lượt, dừng sớm patience10 sau ít nhất15 epoch. Chọn checkpoint từng lượt theo NLL validation không trọng số. Augmentation độ sáng chỉ TRAIN; class weights chỉ tính từ TRAIN.',
                  '- So với các baseline random, lượt này thay cả khởi tạo pretrained, chuẩn hóa ảnh và siêu tham số; không quy mức thay đổi chỉ cho hyperparameter tuning.',
                  '- Validation chỉ có31 ảnh và được dùng nhiều lần để lựa chọn; TEST cũng đã được xem trong các lượt phát triển trước. Không gọi đây là kiểm định lâm sàng độc lập hoặc bằng chứng tổng quát hóa chắc chắn.',
                  '- Không đánh giá TEST của các cấu hình thua để chọn lại. TEST chỉ dùng cho cấu hình đã khóa, báo cáo cả ba seed, không chọn seed/threshold theo TEST.',
                  '- Điểm số chưa hiệu chuẩn. Không train lại localizer; các lỗi visibility đã ghi ở lượt trước chưa tự được khắc phục bởi thay classifier. Không thay model web/service.', '',
                  '## Artifact và kiểm chứng', '',
                  'Giữ ba checkpoint của cấu hình đã chọn trong `trials/`. 30 checkpoint thua được dọn có kiểm tra phạm vi; config/history/validation của cả33 lượt và hash checkpoint vẫn giữ. '
                  '`checkpoint_retention.json` ghi rõ file nào còn. Không tạo bản sao dataset hoặc checkpoint localizer.', '',
                  '`search_plan.json`, `screening_results.json`, `confirmation_results.json`, `selection.json`, `all_trials.csv`, `selected_seed_metrics.json`, '
                  '`aggregate_metrics.json`, `bundle.json`, `completion.json` và source snapshot cung cấp đầy đủ truy vết.', '',
                  'Đã kiểm tra selection theo mean validation NLL, strict reload của ba checkpoint, không leakage người/hash TEST, frozen parameters và BN statistics giữ nguyên, '
                  '156 ảnh và ba nguồn nhãn lịch sử không đổi hash, checkpoint các baseline và pretrained không đổi. Chi tiết: `audits/resnet18_hpo_602020_20261122/verification.json` tại gốc workspace.', '',
                  'Biểu đồ: `validation_search.png`, `selected_learning_curves.png`, `confusion_matrix.png`.'])
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'verified': True, 'selected_config': config, 'seed42_test': final['metrics']['test'], 'three_seed_test': aggregate['test']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'research/hirschberg_training/runs/resnet18_hpo_602020_20261122_v1')
    summarize(parser.parse_args().run)
