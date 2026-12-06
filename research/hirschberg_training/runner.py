import json
import math
from pathlib import Path
import random
import shutil
import time

from research.hirschberg_training.data import CLASSES, TARGETS, WORKSPACE, decode, load_examples, sha, validate_split
from research.hirschberg_training.models import make_classifier, make_localizer


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def batches(items, size, shuffle=False):
    indices = list(range(len(items)))
    if shuffle:
        random.shuffle(indices)
    for offset in range(0, len(indices), size):
        yield [items[i] for i in indices[offset:offset + size]]


def coordinate_loss(maps, target, mask):
    distribution = target.flatten(2)
    distribution = distribution / distribution.sum(-1, keepdim=True).clamp_min(1e-8)
    per_target = -(distribution * maps.flatten(2).log_softmax(-1)).sum(-1)
    count = mask.sum(0)
    means = (per_target * mask).sum(0) / count.clamp_min(1)
    return means[count > 0].mean()


def localizer_assessment(model, examples, torch, device, batch_size):
    import numpy as np
    model.eval()
    errors = {key: [] for key in TARGETS}
    normalized = {key: [] for key in TARGETS}
    missing = {key: 0 for key in TARGETS}
    records, visibility_correct, visibility_total = [], 0, 0
    with torch.inference_mode():
        for batch in batches(examples, batch_size):
            maps, visible = model(torch.stack([e['image'] for e in batch]).to(device))
            maps, visible = maps.cpu(), visible.cpu().argmax(-1)
            for index, example in enumerate(batch):
                points, geometry = decode(maps[index], example)
                row = example['row']
                scale = math.hypot(row['width'], row['height'])
                for key in TARGETS:
                    target = row['targets'][key]
                    if target['coordinate_valid']:
                        if points[key] is None:
                            missing[key] += 1
                            normalized[key].append(1.0)
                        else:
                            error = math.dist(points[key], target['xy'])
                            errors[key].append(error)
                            normalized[key].append(error / scale)
                mask = example['visibility_mask'].bool()
                visibility_correct += int((visible[index][mask] == example['visibility'][mask]).sum())
                visibility_total += int(mask.sum())
                records.append({'relative_path': row['relative_path'], 'subject_id': row['subject_id'],
                                'predicted_source_points': points, 'geometry': geometry.tolist()})
    per_target = {key: {'annotated': len(normalized[key]), 'measured': len(errors[key]), 'missing_predictions': missing[key],
                        'mean_px': float(np.mean(errors[key])) if errors[key] else None,
                        'median_px': float(np.median(errors[key])) if errors[key] else None,
                        'p95_px': float(np.percentile(errors[key], 95)) if errors[key] else None,
                        'mean_error_per_image_diagonal': float(np.mean(normalized[key])) if normalized[key] else None}
                  for key in TARGETS}
    score = float(np.mean([np.mean(v) for v in normalized.values() if v]))
    groups = {}
    for kind in ('pupil', 'reflex', 'iris'):
        keys = [k for k in TARGETS if (kind in k)]
        values = [v for k in keys for v in errors[k]]
        groups[kind] = {'annotated': sum(len(normalized[k]) for k in keys),
                        'missing_predictions': sum(missing[k] for k in keys),
                        'mean_px': float(np.mean(values)) if values else None,
                        'p95_px': float(np.percentile(values, 95)) if values else None}
    return {'images': len(examples), 'selection_score': score, 'per_target': per_target, 'by_kind': groups,
            'pupil_reflex_visibility_accuracy': visibility_correct / visibility_total if visibility_total else None}, records


def encode_geometry(localizer, examples, torch, device, batch_size):
    localizer.eval()
    encoded = []
    with torch.inference_mode():
        for batch in batches(examples, batch_size):
            maps, _ = localizer(torch.stack([e['image'] for e in batch]).to(device))
            for logits, example in zip(maps.cpu(), batch):
                _, geometry = decode(logits, example)
                encoded.append({'image': example['image'], 'geometry': geometry, 'class': example['class'], 'row': example['row']})
    return encoded


def classification_assessment(model, examples, mean, std, torch, device, batch_size):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
    model.eval()
    truth, prediction, probabilities, details = [], [], [], []
    with torch.inference_mode():
        for batch in batches(examples, batch_size):
            images = torch.stack([e['image'] for e in batch]).to(device)
            geometry = ((torch.stack([e['geometry'] for e in batch]) - mean) / std).to(device)
            scores = model(images, geometry).softmax(-1).cpu()
            for item, score in zip(batch, scores):
                expected, predicted = item['class'], int(score.argmax())
                truth.append(expected)
                prediction.append(predicted)
                probabilities.append(score.tolist())
                details.append({'relative_path': item['row']['relative_path'], 'subject_id': item['row']['subject_id'],
                                'truth': CLASSES[expected], 'prediction': CLASSES[predicted],
                                'scores': dict(zip(CLASSES, score.tolist())), 'status': 'HUMAN_REVIEW',
                                'clinical_diagnosis': None})
    nll = sum(-math.log(max(1e-12, score[label])) for score, label in zip(probabilities, truth)) / len(truth)
    return {'images': len(examples), 'accuracy': accuracy_score(truth, prediction),
            'balanced_accuracy': balanced_accuracy_score(truth, prediction),
            'macro_f1': f1_score(truth, prediction, labels=[0, 1, 2], average='macro', zero_division=0),
            'nll': nll, 'class_order': list(CLASSES), 'confusion_matrix': confusion_matrix(truth, prediction, labels=[0, 1, 2]).tolist(),
            'calibrated': False}, details


def run(args):
    import torch
    if args.output.exists():
        raise ValueError('Refusing to overwrite experiment directory')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; explicitly choose --device cpu')
    if args.localizer_epochs < 1 or args.classifier_epochs < 1 or args.batch_size < 1 or args.size < 64:
        raise ValueError('Invalid epoch, batch or image size')
    started = time.monotonic()
    torch.set_num_threads(4)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = [json.loads(line) for line in (args.split_dir / 'all.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    validate_split(rows)
    summary = json.loads((args.split_dir / 'summary.json').read_text(encoding='utf-8'))
    for split, expected in summary['split_sha256'].items():
        if sha(args.split_dir / f'{split}.jsonl') != expected:
            raise ValueError('Frozen split changed')
    train_rows, val_rows = ([r for r in rows if r['split'] == split] for split in ('train', 'val'))
    selected_subjects = sorted({r['subject_id'] for r in train_rows + val_rows})
    selected_hashes = sorted({r['image_sha256'] for r in train_rows + val_rows})
    for row in rows:
        if row['split'] == 'test' and (row['subject_id'] in selected_subjects or row['image_sha256'] in selected_hashes):
            raise ValueError('Test exposure in training/selection set')
    args.output.mkdir(parents=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(initialization='random; no pretrained or historical checkpoints',
                  localizer_architecture='tiny_unet_twelve_targets_v1', classifier_architecture='image_geometry_cnn_v1',
                  localizer_loss='target-balanced Gaussian spatial cross-entropy + .1 masked visibility CE',
                  localizer_selection='validation mean error / image diagonal, equal weight per annotated target',
                  classifier_selection='unweighted validation NLL', early_stopping_patience=12, minimum_epochs=20,
                  geometric_augmentation=False, photometric_brightness=[.85, 1.15],
                  classifier_geometry='frozen localizer predictions only; no annotated coordinates as features',
                  independent_clinical_test=False, runtime_promoted=False,
                  torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
                  target_order=list(TARGETS), class_order=list(CLASSES),
                  split_sha256=summary['split_sha256'])
    write(args.output / 'config.json', config)
    source_snapshot = args.output / 'source_snapshot'
    for relative in ('research/hirschberg_training/data.py', 'research/hirschberg_training/models.py',
                     'research/hirschberg_training/runner.py', 'scripts/train_hirschberg_602020.py',
                     'scripts/hirschberg_localizer.py', 'scripts/prepare_hirschberg_602020.py', 'app/workspace_paths.py'):
        destination = source_snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORKSPACE / relative, destination)
    write(args.output / 'dataset_summary.json', summary)
    training = load_examples(train_rows, args.size, torch)
    validation = load_examples(val_rows, args.size, torch)
    model = make_localizer(torch).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, stale, history = float('inf'), 0, []
    for epoch in range(1, args.localizer_epochs + 1):
        model.train()
        losses = []
        for batch in batches(training, args.batch_size, shuffle=True):
            image, target, mask, flags, visibility_mask = [torch.stack([e[key] for e in batch]).to(args.device)
                                                        for key in ('image', 'heat', 'mask', 'visibility', 'visibility_mask')]
            brightness = torch.empty(len(batch), 1, 1, 1, device=args.device).uniform_(.85, 1.15)
            maps, visibility = model((image * brightness).clamp(0, 1))
            spatial = coordinate_loss(maps, target, mask)
            visibility_loss = torch.nn.functional.cross_entropy(visibility.flatten(0, 1), flags.flatten(), reduction='none').reshape_as(flags)
            loss = spatial + .1 * (visibility_loss * visibility_mask).sum() / visibility_mask.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite localizer loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, _ = localizer_assessment(model, validation, torch, args.device, args.batch_size)
        score = metrics['selection_score']
        history.append({'epoch': epoch, 'train_loss': sum(losses)/len(losses), 'val_score': score})
        if score < best:
            best, stale = score, 0
            torch.save({'architecture': config['localizer_architecture'], 'state_dict': model.state_dict(),
                        'size': args.size, 'epoch': epoch, 'target_order': list(TARGETS),
                        'selection_subjects': selected_subjects, 'selection_hashes': selected_hashes,
                        'split_sha256': summary['split_sha256'], 'seed': args.seed}, args.output / 'localizer_best.pt')
        else:
            stale += 1
        write(args.output / 'localizer_history.json', history)
        print(json.dumps({'stage': 'localizer', **history[-1], 'best': best}), flush=True)
        if epoch >= 20 and stale >= 12:
            break
    localizer_checkpoint = torch.load(args.output / 'localizer_best.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(localizer_checkpoint['state_dict'])
    train_features = encode_geometry(model, training, torch, args.device, args.batch_size)
    val_features = encode_geometry(model, validation, torch, args.device, args.batch_size)
    features = torch.stack([e['geometry'] for e in train_features])
    mean, std = features.mean(0), features.std(0).clamp_min(.05)
    classifier = make_classifier(torch).to(args.device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=.01)
    counts = torch.bincount(torch.tensor([e['class'] for e in train_features]), minlength=3)
    weights = (len(train_features) / (3 * counts.float())).to(args.device)
    best, stale, classifier_history = float('inf'), 0, []
    for epoch in range(1, args.classifier_epochs + 1):
        classifier.train()
        losses = []
        for batch in batches(train_features, args.batch_size, shuffle=True):
            image = torch.stack([e['image'] for e in batch]).to(args.device)
            geometry = ((torch.stack([e['geometry'] for e in batch]) - mean) / std).to(args.device)
            labels = torch.tensor([e['class'] for e in batch], device=args.device)
            brightness = torch.empty(len(batch), 1, 1, 1, device=args.device).uniform_(.85, 1.15)
            logits = classifier((image * brightness).clamp(0, 1), geometry)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights, label_smoothing=.05)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite classifier loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, _ = classification_assessment(classifier, val_features, mean, std, torch, args.device, args.batch_size)
        classifier_history.append({'epoch': epoch, 'train_loss': sum(losses)/len(losses), 'val_nll': metrics['nll'], 'val_accuracy': metrics['accuracy']})
        if metrics['nll'] < best:
            best, stale = metrics['nll'], 0
            torch.save({'architecture': config['classifier_architecture'], 'state_dict': classifier.state_dict(),
                        'size': args.size, 'epoch': epoch, 'geometry_mean': mean, 'geometry_std': std,
                        'class_order': list(CLASSES), 'localizer_sha256': sha(args.output / 'localizer_best.pt'),
                        'selection_subjects': selected_subjects, 'selection_hashes': selected_hashes,
                        'split_sha256': summary['split_sha256'], 'seed': args.seed}, args.output / 'classifier_best.pt')
        else:
            stale += 1
        write(args.output / 'classifier_history.json', classifier_history)
        print(json.dumps({'stage': 'classifier', **classifier_history[-1], 'best_nll': best}), flush=True)
        if epoch >= 20 and stale >= 12:
            break
    checkpoint = torch.load(args.output / 'classifier_best.pt', map_location=args.device, weights_only=True)
    classifier.load_state_dict(checkpoint['state_dict'])
    # First model-based evaluation on TEST occurs only after both checkpoints are fixed.
    testing = load_examples([r for r in rows if r['split'] == 'test'], args.size, torch)
    test_features = encode_geometry(model, testing, torch, args.device, args.batch_size)
    results = {}
    for split, examples, encoded in (('train', training, train_features), ('val', validation, val_features), ('test', testing, test_features)):
        local_metrics, local_details = localizer_assessment(model, examples, torch, args.device, args.batch_size)
        class_metrics, class_details = classification_assessment(classifier, encoded, mean, std, torch, args.device, args.batch_size)
        results[split] = {'localizer': local_metrics, 'classifier': class_metrics}
        write(args.output / f'{split}_localizer_predictions.json', local_details)
        write(args.output / f'{split}_classifier_predictions.json', class_details)
    write(args.output / 'metrics.json', results)
    bundle = {'localizer': {'path': 'localizer_best.pt', 'sha256': sha(args.output / 'localizer_best.pt'),
                            'best_epoch': localizer_checkpoint['epoch'], 'roles': ['pupil', 'reflex', 'iris_extrema']},
              'classifier': {'path': 'classifier_best.pt', 'sha256': sha(args.output / 'classifier_best.pt'), 'best_epoch': checkpoint['epoch']},
              'split': str(args.split_dir.relative_to(WORKSPACE)), 'independent_clinical_validation': False,
              'calibrated': False, 'runtime_promoted': False, 'outputs_require_human_review': True}
    write(args.output / 'bundle.json', bundle)
    render_results(args.output, results, history, classifier_history)
    # Recheck frozen inputs after the full run.
    for row in rows:
        if sha(WORKSPACE / row['relative_path']) != row['image_sha256']:
            raise ValueError('Source image changed during training')
    write(args.output / 'completion.json', {'complete': True, 'seconds': time.monotonic() - started,
          'source_images_verified': len(rows), 'test_used_for_selection': False, 'runtime_promoted': False,
          'localizer_epochs_completed': len(history), 'classifier_epochs_completed': len(classifier_history), **bundle})
    print(json.dumps({'complete': True, 'output': str(args.output), 'test': results['test'], 'bundle': bundle}), flush=True)


def render_results(output, results, localizer_history, classifier_history):
    import os
    os.environ['MPLCONFIGDIR'] = str(output / 'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot([e['epoch'] for e in localizer_history], [e['val_score'] for e in localizer_history])
    axes[0].set(title='Localizer validation error', xlabel='Epoch', ylabel='Error / image diagonal')
    axes[1].plot([e['epoch'] for e in classifier_history], [e['val_nll'] for e in classifier_history])
    axes[1].set(title='Classifier validation NLL', xlabel='Epoch', ylabel='NLL')
    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png', dpi=150)
    plt.close(fig)
    matrix = results['test']['classifier']['confusion_matrix']
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap='Blues')
    axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
             xlabel='Predicted', ylabel='Reference', title=f"TEST: {results['test']['classifier']['images']} development images")
    for row in range(3):
        for column in range(3):
            axis.text(column, row, str(matrix[row][column]), ha='center', va='center')
    fig.tight_layout()
    fig.savefig(output / 'confusion_matrix.png', dpi=150)
    plt.close(fig)
