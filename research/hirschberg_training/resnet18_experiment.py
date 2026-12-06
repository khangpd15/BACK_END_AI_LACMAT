"""ResNet18/50 backbone experiments preserving frozen split/geometry."""
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

from app.workspace_paths import WORKSPACE
from scripts.hirschberg_localizer import prepare
from scripts.prepare_hirschberg_602020 import CLASSES, sha
from research.hirschberg_training.data import validate_split
from research.hirschberg_training.models import make_classifier
from research.hirschberg_training.runner import batches, classification_assessment, render_results, write


def load_inputs(rows, predictions_path, size, torch):
    from PIL import Image
    predictions = json.loads(predictions_path.read_text(encoding='utf-8'))
    lookup = {r['relative_path']: r for r in predictions}
    if len(lookup) != len(predictions) or set(lookup) != {r['relative_path'] for r in rows}:
        raise ValueError('Frozen geometry rows do not match the split')
    examples = []
    for row in rows:
        source = WORKSPACE / row['relative_path']
        if sha(source) != row['image_sha256']:
            raise ValueError('Source image changed')
        prediction = lookup[row['relative_path']]
        if prediction['subject_id'] != row['subject_id']:
            raise ValueError('Geometry subject mismatch')
        values = prediction['geometry']
        if len(values) != 48 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError('Invalid predicted geometry')
        with Image.open(source) as image:
            image = image.convert('RGB')
            if row['orientation'] == 'mirrored':
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            array, _ = prepare(image, size)
        examples.append({'image': torch.tensor(array), 'geometry': torch.tensor(values, dtype=torch.float32),
                         'class': CLASSES.index(row['class_label']), 'row': row})
    return examples


def run(args):
    import torch
    backbone = getattr(args, 'backbone', 'resnet18')
    if backbone not in ('resnet18', 'resnet50'):
        raise ValueError('Expected resnet18 or resnet50')
    if args.output.exists():
        raise ValueError('Refusing to overwrite an existing run')
    if args.epochs < 1 or args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Invalid epochs or unavailable CUDA')
    started = time.monotonic()
    baseline = args.baseline_run
    config = json.loads((baseline / 'config.json').read_text(encoding='utf-8'))
    baseline_bundle = json.loads((baseline / 'bundle.json').read_text(encoding='utf-8'))
    baseline_metrics = json.loads((baseline / 'metrics.json').read_text(encoding='utf-8'))
    split_dir = WORKSPACE / baseline_bundle['split']
    summary = json.loads((split_dir / 'summary.json').read_text(encoding='utf-8'))
    for name, expected in summary['split_sha256'].items():
        if sha(split_dir / f'{name}.jsonl') != expected or config['split_sha256'][name] != expected:
            raise ValueError('Frozen split mismatch')
    rows = [json.loads(line) for line in (split_dir / 'all.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_split(rows)
    guards = {baseline / baseline_bundle[role]['path']: baseline_bundle[role]['sha256'] for role in ('localizer', 'classifier')}
    previous_resnet18 = baseline.parent / 'resnet18_602020_20261122_v1'
    resnet18_metrics = None
    if backbone == 'resnet50' and (previous_resnet18 / 'completion.json').is_file():
        previous_config = json.loads((previous_resnet18 / 'config.json').read_text(encoding='utf-8'))
        previous_bundle = json.loads((previous_resnet18 / 'bundle.json').read_text(encoding='utf-8'))
        if previous_config['split_sha256'] != summary['split_sha256'] or previous_config['localizer_sha256'] != baseline_bundle['localizer']['sha256']:
            raise ValueError('ResNet18 comparison uses different split or localizer')
        resnet18_metrics = json.loads((previous_resnet18 / 'metrics.json').read_text(encoding='utf-8'))
        guards[previous_resnet18 / previous_bundle['classifier']['path']] = previous_bundle['classifier']['sha256']
    for path, expected in guards.items():
        if sha(path) != expected:
            raise ValueError('Baseline checkpoint changed')
    training_rows, validation_rows = ([r for r in rows if r['split'] == split] for split in ('train', 'val'))
    train = load_inputs(training_rows, baseline / 'train_localizer_predictions.json', config['size'], torch)
    validation = load_inputs(validation_rows, baseline / 'val_localizer_predictions.json', config['size'], torch)
    mean = torch.stack([e['geometry'] for e in train]).mean(0)
    std = torch.stack([e['geometry'] for e in train]).std(0).clamp_min(.05)
    old_checkpoint = torch.load(baseline / baseline_bundle['classifier']['path'], map_location='cpu', weights_only=True)
    if not torch.equal(mean, old_checkpoint['geometry_mean']) or not torch.equal(std, old_checkpoint['geometry_std']):
        raise ValueError('Geometry differs from baseline; not a controlled backbone comparison')
    selected_subjects = sorted({r['subject_id'] for r in training_rows + validation_rows})
    selected_hashes = sorted({r['image_sha256'] for r in training_rows + validation_rows})
    if set(selected_hashes) != set(old_checkpoint['selection_hashes']):
        raise ValueError('Selection set differs from CNN baseline')
    torch.set_num_threads(4)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.output.mkdir(parents=True)
    experiment = {'architecture': backbone + '_image_geometry_v1', 'initialization': 'random; no pretrained weights',
        'baseline': baseline.relative_to(WORKSPACE).as_posix(), 'seed': args.seed, 'maximum_epochs': args.epochs,
        'size': config['size'], 'batch_size': config['batch_size'], 'lr': .001, 'weight_decay': .01,
        'label_smoothing': .05, 'class_weighting': 'inverse training frequency',
        'brightness_augmentation': [.85, 1.15], 'early_stopping_patience': 12, 'minimum_epochs': 20,
        'selection': 'unweighted validation NLL; test evaluated only after checkpoint selection',
        'image_features': 512 if backbone == 'resnet18' else 2048, 'geometry_features': 48, 'geometry_normalization_matches_baseline_exactly': True,
        'localizer_retrained': False, 'localizer_sha256': baseline_bundle['localizer']['sha256'],
        'split_sha256': summary['split_sha256'], 'class_order': list(CLASSES),
        'torch': str(torch.__version__), 'device': args.device,
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'independent_test': False, 'runtime_promoted': False,
        'limitations': ['Single seed; test already used in earlier development comparisons.',
                       'CNN baseline RNG state at classifier initialization was not saved; this run resets seed explicitly.',
                       'Localizer visibility limitations are unchanged.']}
    write(args.output / 'config.json', experiment)
    write(args.output / 'dataset_summary.json', summary)
    for relative in ('research/hirschberg_training/models.py', 'research/hirschberg_training/resnet18_experiment.py',
                     'research/hirschberg_training/runner.py', 'research/hirschberg_localization/resnet_reference.py',
                     'scripts/train_hirschberg_' + backbone + '.py', 'scripts/hirschberg_localizer.py'):
        destination = args.output / 'source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORKSPACE / relative, destination)
    model = make_classifier(torch, backbone=backbone).to(args.device)
    experiment['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write(args.output / 'config.json', experiment)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    counts = torch.bincount(torch.tensor([e['class'] for e in train]), minlength=3)
    weights = (len(train) / (3 * counts.float())).to(args.device)
    best, stale, history = float('inf'), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in batches(train, config['batch_size'], shuffle=True):
            images = torch.stack([e['image'] for e in batch]).to(args.device)
            geometry = ((torch.stack([e['geometry'] for e in batch]) - mean) / std).to(args.device)
            labels = torch.tensor([e['class'] for e in batch], device=args.device)
            brightness = torch.empty(len(batch), 1, 1, 1, device=args.device).uniform_(.85, 1.15)
            logits = model((images * brightness).clamp(0, 1), geometry)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights, label_smoothing=.05)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, _ = classification_assessment(model, validation, mean, std, torch, args.device, config['batch_size'])
        history.append({'epoch': epoch, 'train_loss': sum(losses) / len(losses),
                        'val_nll': metrics['nll'], 'val_accuracy': metrics['accuracy']})
        if metrics['nll'] < best:
            best, stale = metrics['nll'], 0
            torch.save({'architecture': experiment['architecture'], 'backbone': backbone,
                'state_dict': model.state_dict(), 'size': config['size'], 'epoch': epoch,
                'geometry_mean': mean, 'geometry_std': std, 'class_order': list(CLASSES),
                'localizer_sha256': baseline_bundle['localizer']['sha256'],
                'selection_subjects': selected_subjects, 'selection_hashes': selected_hashes,
                'split_sha256': summary['split_sha256'], 'seed': args.seed}, args.output / 'classifier_best.pt')
        else:
            stale += 1
        write(args.output / 'classifier_history.json', history)
        print(json.dumps({**history[-1], 'best_nll': best}), flush=True)
        if epoch >= 20 and stale >= 12:
            break
    checkpoint = torch.load(args.output / 'classifier_best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    test_rows = [r for r in rows if r['split'] == 'test']
    if any(r['subject_id'] in selected_subjects or r['image_sha256'] in selected_hashes for r in test_rows):
        raise ValueError('Test exposure in selection set')
    testing = load_inputs(test_rows, baseline / 'test_localizer_predictions.json', config['size'], torch)
    results = {}
    for name, examples in (('train', train), ('val', validation), ('test', testing)):
        metrics, details = classification_assessment(model, examples, mean, std, torch, args.device, config['batch_size'])
        results[name] = {'localizer': baseline_metrics[name]['localizer'], 'classifier': metrics}
        write(args.output / f'{name}_classifier_predictions.json', details)
    baseline_predictions = json.loads((baseline / 'test_classifier_predictions.json').read_text(encoding='utf-8'))
    candidate_predictions = json.loads((args.output / 'test_classifier_predictions.json').read_text(encoding='utf-8'))
    paired = {'both_correct': 0, backbone + '_only_correct': 0, 'cnn_only_correct': 0, 'both_wrong': 0}
    for old, new in zip(baseline_predictions, candidate_predictions, strict=True):
        if old['relative_path'] != new['relative_path'] or old['truth'] != new['truth']:
            raise ValueError('Comparison uses different test images or labels')
        a, b = old['prediction'] == old['truth'], new['prediction'] == new['truth']
        paired['both_correct' if a and b else 'cnn_only_correct' if a else backbone + '_only_correct' if b else 'both_wrong'] += 1
    write(args.output / 'metrics.json', results)
    comparison = {'cnn': {s: m['classifier'] for s, m in baseline_metrics.items()},
                  backbone: {s: m['classifier'] for s, m in results.items()}, 'paired_test': paired,
                  'localizer_unchanged': True, 'single_seed_exploratory_comparison': True}
    if resnet18_metrics is not None:
        comparison['resnet18'] = {s: m['classifier'] for s, m in resnet18_metrics.items()}
        old_predictions = json.loads((previous_resnet18 / 'test_classifier_predictions.json').read_text(encoding='utf-8'))
        pair18 = {'both_correct': 0, 'resnet50_only_correct': 0, 'resnet18_only_correct': 0, 'both_wrong': 0}
        for old, new in zip(old_predictions, candidate_predictions, strict=True):
            if old['relative_path'] != new['relative_path'] or old['truth'] != new['truth']:
                raise ValueError('ResNet18 test comparison mismatch')
            a, b = old['prediction'] == old['truth'], new['prediction'] == new['truth']
            pair18['both_correct' if a and b else 'resnet18_only_correct' if a else 'resnet50_only_correct' if b else 'both_wrong'] += 1
        comparison['paired_test_vs_resnet18'] = pair18
    write(args.output / 'comparison.json', comparison)
    render_results(args.output, results, json.loads((baseline / 'localizer_history.json').read_text()), history)
    localizer = {**baseline_bundle['localizer'], 'path': os.path.relpath(baseline / baseline_bundle['localizer']['path'], args.output).replace('\\', '/')}
    bundle = {'localizer': localizer, 'classifier': {'path': 'classifier_best.pt',
              'sha256': sha(args.output / 'classifier_best.pt'), 'best_epoch': checkpoint['epoch'], 'backbone': backbone},
              'runtime_promoted': False, 'calibrated': False, 'outputs_require_human_review': True}
    write(args.output / 'bundle.json', bundle)
    for path, expected in guards.items():
        if sha(path) != expected:
            raise ValueError('Baseline checkpoint changed during experiment')
    for row in rows:
        if sha(WORKSPACE / row['relative_path']) != row['image_sha256']:
            raise ValueError('Source image changed during experiment')
    write(args.output / 'completion.json', {'complete': True, 'seconds': time.monotonic() - started,
          'epochs_completed': len(history), 'best_epoch': checkpoint['epoch'], 'source_images_verified': len(rows),
          'baseline_checkpoints_unchanged': True, 'test_used_for_selection': False, **bundle})
    print(json.dumps({'complete': True, 'best_epoch': checkpoint['epoch'], 'test': results['test']['classifier'], 'paired_test': paired}), flush=True)
