"""Validation-only staged hyperparameter search for ImageNet ResNet18 + geometry."""
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import time

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.data import validate_split
from research.hirschberg_training.models import make_classifier
from research.hirschberg_training.resnet18_experiment import load_inputs
from research.hirschberg_training.runner import batches, classification_assessment, write
from scripts.prepare_hirschberg_602020 import CLASSES, sha

SEEDS = (42, 123, 2026)
MODES = ('frozen', 'layer4', 'layer3_4')
WEIGHTS_SHA256 = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'


def search_plan():
    """27 predefined balanced trials; no test values or training outcomes are inputs."""
    rng = random.Random(20261122)
    rows = []
    for mode in MODES:
        rates = list(itertools.product((1e-5, math.sqrt(1e-9), 1e-4), (1e-4, math.sqrt(1e-7), 1e-3)))
        rng.shuffle(rates)
        values = {}
        for name, choices in (('weight_decay', (1e-4, .001, .01)), ('batch_size', (4, 8, 16)),
                              ('dropout', (0., .2, .3)), ('label_smoothing', (0., .05, .1))):
            balanced = list(choices) * 3
            rng.shuffle(balanced)
            values[name] = balanced
        for index, (backbone_lr, head_lr) in enumerate(rates):
            rows.append({'id': f'config_{len(rows)+1:02d}', 'fine_tuning': mode,
                         'backbone_lr': backbone_lr, 'head_lr': head_lr,
                         **{name: choices[index] for name, choices in values.items()}})
    active = [tuple((k, v) for k, v in row.items() if k != 'id' and not (row['fine_tuning'] == 'frozen' and k == 'backbone_lr')) for row in rows]
    if len(set(active)) != len(rows):
        raise ValueError('Duplicate effective search configuration')
    return rows


def build_model(torch, config, pretrained=None):
    nn = torch.nn
    core = make_classifier(torch, backbone='resnet18')
    if pretrained is not None:
        core.image.load_state_dict({k: v for k, v in pretrained.items() if not k.startswith('fc.')}, strict=True)
    core.geometry[2] = nn.Dropout(config['dropout'])
    core.head[2] = nn.Dropout(config['dropout'])

    class FinetuneModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.image, self.geometry, self.head = core.image, core.geometry, core.head
            self.register_buffer('imagenet_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
            self.register_buffer('imagenet_std', torch.tensor([.229, .224, .225])[None, :, None, None])

        def train(self, mode=True):
            super().train(mode)
            # Keep all pretrained BN statistics fixed for small batches in every mode.
            self.image.eval()
            return self

        def forward(self, image, geometry):
            appearance = self.image((image - self.imagenet_mean) / self.imagenet_std)
            return self.head(torch.cat((appearance, self.geometry(geometry)), dim=1))

    model = FinetuneModel()
    for parameter in model.image.parameters():
        parameter.requires_grad_(False)
    mode = config['fine_tuning']
    if mode not in MODES:
        raise ValueError('Unknown fine-tuning mode')
    if mode in ('layer4', 'layer3_4'):
        for parameter in model.image.layer4.parameters():
            parameter.requires_grad_(True)
    if mode == 'layer3_4':
        for parameter in model.image.layer3.parameters():
            parameter.requires_grad_(True)
    return model


def optimizer_for(torch, model, config):
    backbone = [p for p in model.image.parameters() if p.requires_grad]
    heads = list(model.geometry.parameters()) + list(model.head.parameters())
    groups = []
    if backbone:
        groups.append({'params': backbone, 'lr': config['backbone_lr'], 'name': 'backbone'})
    groups.append({'params': heads, 'lr': config['head_lr'], 'name': 'classification_heads'})
    return torch.optim.AdamW(groups, weight_decay=config['weight_decay'])


def remove_generated_checkpoint(path, root):
    path, root = path.resolve(), root.resolve()
    if not path.is_relative_to(root / 'trials') or path.name != 'classifier_best.pt':
        raise ValueError('Refusing to remove an unexpected checkpoint')
    if path.is_file():
        path.unlink()


def run_trial(config, seed, train, validation, mean, std, pretrained, context, args, torch):
    directory = args.output / 'trials' / f"{config['id']}_seed{seed}"
    if directory.exists():
        raise ValueError('Refusing to overwrite trial')
    directory.mkdir(parents=True)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_model(torch, config, pretrained).to(args.device)
    optimizer = optimizer_for(torch, model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.5, patience=3,
        threshold=1e-4, min_lr=[1e-7 if group['name'] == 'backbone' else 1e-6 for group in optimizer.param_groups])
    counts = torch.bincount(torch.tensor([e['class'] for e in train]), minlength=3)
    weights = (len(train) / (3 * counts.float())).to(args.device)
    history, best, stale, best_state, best_epoch = [], float('inf'), 0, None, None
    started = time.monotonic()
    write(directory / 'config.json', {**config, 'seed': seed, 'pretrained_sha256': WEIGHTS_SHA256,
          'trainable_backbone_parameters': sum(p.numel() for p in model.image.parameters() if p.requires_grad),
          'batchnorm': 'all backbone BN running statistics fixed', 'optimizer': 'AdamW',
          'scheduler': 'ReduceLROnPlateau factor .5 patience3 threshold1e-4',
          'maximum_epochs': args.epochs, 'minimum_epochs': 15, 'early_stopping_patience': 10})
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in batches(train, config['batch_size'], shuffle=True):
            image = torch.stack([e['image'] for e in batch]).to(args.device)
            geometry = ((torch.stack([e['geometry'] for e in batch]) - mean) / std).to(args.device)
            labels = torch.tensor([e['class'] for e in batch], device=args.device)
            brightness = torch.empty(len(batch), 1, 1, 1, device=args.device).uniform_(.85, 1.15)
            logits = model((image * brightness).clamp(0, 1), geometry)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights,
                                                      label_smoothing=config['label_smoothing'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite trial loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, _ = classification_assessment(model, validation, mean, std, torch, args.device, config['batch_size'])
        scheduler.step(metrics['nll'])
        history.append({'epoch': epoch, 'train_loss': sum(losses) / len(losses), 'val_nll': metrics['nll'],
                        'val_accuracy': metrics['accuracy'], 'val_macro_f1': metrics['macro_f1'],
                        'learning_rates': {g['name']: g['lr'] for g in optimizer.param_groups}})
        if metrics['nll'] < best:
            best, stale, best_epoch = metrics['nll'], 0, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 15 and stale >= 10:
            break
    model.load_state_dict(best_state, strict=True)
    final_metrics, details = classification_assessment(model, validation, mean, std, torch, args.device, config['batch_size'])
    if not math.isclose(final_metrics['nll'], best, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError('Best-checkpoint validation replay mismatch')
    checkpoint = {'architecture': 'resnet18_imagenet_finetune_geometry_v1', 'state_dict': best_state,
                  'config': config, 'seed': seed, 'epoch': best_epoch, 'size': context['size'],
                  'geometry_mean': mean, 'geometry_std': std, 'class_order': list(CLASSES),
                  'pretrained_sha256': WEIGHTS_SHA256, 'localizer_sha256': context['localizer_sha256'],
                  'selection_subjects': context['selection_subjects'], 'selection_hashes': context['selection_hashes'],
                  'split_sha256': context['split_sha256'], 'input_normalization': 'ImageNet mean/std inside model'}
    torch.save(checkpoint, directory / 'classifier_best.pt')
    result = {'id': config['id'], 'seed': seed, 'best_epoch': best_epoch, 'epochs_completed': len(history),
              'seconds': time.monotonic() - started, 'validation': final_metrics,
              'checkpoint': (directory / 'classifier_best.pt').relative_to(args.output).as_posix(),
              'checkpoint_sha256': sha(directory / 'classifier_best.pt')}
    write(directory / 'history.json', history)
    write(directory / 'validation.json', result)
    write(directory / 'validation_predictions.json', details)
    print(json.dumps({'stage': context['stage'], 'config': config['id'], 'seed': seed,
                     'mode': config['fine_tuning'], 'epoch': best_epoch,
                     'val_nll': final_metrics['nll'], 'val_accuracy': final_metrics['accuracy'],
                     'seconds': result['seconds']}), flush=True)
    del model, optimizer, scheduler, checkpoint, best_state
    torch.cuda.empty_cache()
    return result


def run(args):
    import torch
    args.output = args.output.resolve()
    args.baseline_run = args.baseline_run.resolve()
    if args.output.exists() or args.epochs < 1 or args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Output exists, invalid epoch count or CUDA unavailable')
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    weights_path = args.weights or Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth'
    if sha(weights_path) != WEIGHTS_SHA256:
        raise ValueError('Pretrained weight SHA-256 does not match the recorded ImageNet checkpoint')
    pretrained = torch.load(weights_path, map_location='cpu', weights_only=True)
    baseline = args.baseline_run
    bundle = json.loads((baseline / 'bundle.json').read_text(encoding='utf-8'))
    baseline_config = json.loads((baseline / 'config.json').read_text(encoding='utf-8'))
    split_dir = WORKSPACE / bundle['split']
    summary = json.loads((split_dir / 'summary.json').read_text(encoding='utf-8'))
    for split, expected in summary['split_sha256'].items():
        if sha(split_dir / f'{split}.jsonl') != expected:
            raise ValueError('Frozen split changed')
    rows = [json.loads(line) for line in (split_dir / 'all.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_split(rows)
    train_rows, val_rows = ([r for r in rows if r['split'] == split] for split in ('train', 'val'))
    train = load_inputs(train_rows, baseline / 'train_localizer_predictions.json', baseline_config['size'], torch)
    validation = load_inputs(val_rows, baseline / 'val_localizer_predictions.json', baseline_config['size'], torch)
    mean = torch.stack([e['geometry'] for e in train]).mean(0)
    std = torch.stack([e['geometry'] for e in train]).std(0).clamp_min(.05)
    baseline_checkpoint = torch.load(baseline / bundle['classifier']['path'], map_location='cpu', weights_only=True)
    if not torch.equal(mean, baseline_checkpoint['geometry_mean']) or not torch.equal(std, baseline_checkpoint['geometry_std']):
        raise ValueError('Geometry normalization mismatch')
    guards = {weights_path: WEIGHTS_SHA256}
    for run_name in ('shared_602020_20261122_v1', 'resnet18_602020_20261122_v1', 'resnet50_602020_20261122_v1'):
        old_run = baseline.parent / run_name
        old_bundle = json.loads((old_run / 'bundle.json').read_text(encoding='utf-8'))
        for role in ('localizer', 'classifier'):
            path = (old_run / old_bundle[role]['path']).resolve()
            guards[path] = old_bundle[role]['sha256']
    for path, expected in guards.items():
        if sha(path) != expected:
            raise ValueError('Existing model changed: ' + str(path))
    context = {'size': baseline_config['size'], 'localizer_sha256': bundle['localizer']['sha256'],
               'selection_subjects': sorted({r['subject_id'] for r in train_rows + val_rows}),
               'selection_hashes': sorted({r['image_sha256'] for r in train_rows + val_rows}),
               'split_sha256': summary['split_sha256'], 'stage': 'screening'}
    args.output.mkdir(parents=True)
    configs = search_plan()
    config_lookup = {c['id']: c for c in configs}
    plan = {'configs': configs, 'screening_seed': 42, 'confirmation_seeds': [123, 2026],
            'confirmation_top_k': 3, 'maximum_trials': 33, 'max_epochs_per_trial': args.epochs,
            'configuration_selection': 'lowest mean validation NLL across seeds42/123/2026 among screening top3',
            'final_single_model_seed': 42, 'test_policy': 'only selected configuration; all three seeds after selection',
            'optimizer': 'AdamW', 'scheduler': 'ReduceLROnPlateau',
            'pretrained_path': str(weights_path), 'pretrained_sha256': WEIGHTS_SHA256,
            'pretrained_source': 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
            'imagenet_normalization': True, 'backbone_batchnorm': 'fixed in eval for every mode',
            'dropout_scope': 'same proposed rate applied to both geometry and fusion dropout',
            'class_weighting': 'inverse TRAIN frequency', 'brightness_augmentation': [.85, 1.15],
            'split_sha256': summary['split_sha256'], 'counts': summary['counts'],
            'geometry_matches_baseline': True, 'localizer_retrained': False,
            'runtime_promoted': False, 'independent_clinical_test': False,
            'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None}
    write(args.output / 'search_plan.json', plan)
    for relative in ('research/hirschberg_training/resnet18_finetune_search.py', 'research/hirschberg_training/models.py',
                     'research/hirschberg_training/resnet18_experiment.py', 'research/hirschberg_training/runner.py',
                     'research/hirschberg_localization/resnet_reference.py', 'scripts/tune_hirschberg_resnet18.py'):
        destination = args.output / 'source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORKSPACE / relative, destination)
    results = []
    for config in configs:
        result = run_trial(config, 42, train, validation, mean, std, pretrained, context, args, torch)
        results.append(result)
        leaders = sorted(results, key=lambda r: (r['validation']['nll'], r['id']))[:3]
        leader_ids = {r['id'] for r in leaders}
        for old in results:
            if old['id'] not in leader_ids:
                remove_generated_checkpoint(args.output / old['checkpoint'], args.output)
        write(args.output / 'screening_results.json', results)
    leaders = sorted(results, key=lambda r: (r['validation']['nll'], r['id']))[:3]
    context['stage'] = 'seed_confirmation'
    confirmations = []
    for leader in leaders:
        for seed in (123, 2026):
            confirmations.append(run_trial(config_lookup[leader['id']], seed, train, validation, mean, std, pretrained, context, args, torch))
            write(args.output / 'confirmation_results.json', confirmations)
    ranking = []
    for leader in leaders:
        runs = [leader] + [r for r in confirmations if r['id'] == leader['id']]
        ranking.append({'id': leader['id'], 'mean_val_nll': statistics.mean(r['validation']['nll'] for r in runs),
                        'std_val_nll': statistics.stdev(r['validation']['nll'] for r in runs),
                        'mean_val_accuracy': statistics.mean(r['validation']['accuracy'] for r in runs),
                        'runs': runs})
    ranking.sort(key=lambda r: (r['mean_val_nll'], r['id']))
    winner = ranking[0]
    selection = {'config': config_lookup[winner['id']], 'ranking': ranking, 'selected_single_seed': 42,
                 'selection_metric': 'mean validation NLL across three seeds', 'test_seen_before_selection': False}
    # Persist the decision before loading any TEST prediction features or evaluating TEST.
    write(args.output / 'selection.json', selection)
    print(json.dumps({'stage': 'selected', 'config': winner['id'], 'mean_val_nll': winner['mean_val_nll']}), flush=True)
    for result in leaders + confirmations:
        if result['id'] != winner['id']:
            remove_generated_checkpoint(args.output / result['checkpoint'], args.output)
    testing_rows = [r for r in rows if r['split'] == 'test']
    if any(r['subject_id'] in context['selection_subjects'] or r['image_sha256'] in context['selection_hashes'] for r in testing_rows):
        raise ValueError('TEST exposure in training/selection set')
    testing = load_inputs(testing_rows, baseline / 'test_localizer_predictions.json', baseline_config['size'], torch)
    evaluated = []
    for result in sorted(winner['runs'], key=lambda r: r['seed']):
        path = args.output / result['checkpoint']
        if sha(path) != result['checkpoint_sha256']:
            raise ValueError('Selected checkpoint changed')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = build_model(torch, checkpoint['config']).to(args.device)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        metrics = {}
        for split, examples in (('train', train), ('val', validation), ('test', testing)):
            measured, details = classification_assessment(model, examples, mean, std, torch, args.device, checkpoint['config']['batch_size'])
            metrics[split] = measured
            write(args.output / f'seed{result["seed"]}_{split}_predictions.json', details)
        evaluated.append({'seed': result['seed'], 'best_epoch': result['best_epoch'], 'metrics': metrics,
                          'checkpoint': result['checkpoint'], 'sha256': result['checkpoint_sha256']})
        del model
        torch.cuda.empty_cache()
    aggregate = {split: {metric: {'mean': statistics.mean(r['metrics'][split][metric] for r in evaluated),
                                'std': statistics.stdev(r['metrics'][split][metric] for r in evaluated)}
                        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1', 'nll')}
                 for split in ('train', 'val', 'test')}
    write(args.output / 'selected_seed_metrics.json', evaluated)
    write(args.output / 'aggregate_metrics.json', aggregate)
    final = next(r for r in evaluated if r['seed'] == 42)
    selected_bundle = {'classifier': {'path': final['checkpoint'], 'sha256': final['sha256'],
                       'architecture': 'resnet18_imagenet_finetune_geometry_v1', 'seed': 42,
                       'config': config_lookup[winner['id']]},
                       'localizer': {**bundle['localizer'], 'path': str((baseline / bundle['localizer']['path']).relative_to(WORKSPACE)).replace('\\', '/')},
                       'localizer_path_base': 'workspace', 'classifier_path_base': 'run',
                       'selection': 'configuration by mean validation NLL; single-model seed42 fixed in advance',
                       'runtime_promoted': False, 'calibrated': False, 'requires_human_review': True}
    write(args.output / 'bundle.json', selected_bundle)
    write(args.output / 'checkpoint_retention.json', [
        {'path': result['checkpoint'], 'sha256': result['checkpoint_sha256'],
         'retained': (args.output / result['checkpoint']).is_file()}
        for result in results + confirmations])
    for path, expected in guards.items():
        if sha(path) != expected:
            raise ValueError('Protected model changed during search')
    for row in rows:
        if sha(WORKSPACE / row['relative_path']) != row['image_sha256']:
            raise ValueError('Source image changed during search')
    if any(sha(split_dir / f'{split}.jsonl') != expected for split, expected in summary['split_sha256'].items()):
        raise ValueError('Split changed during search')
    completion = {'complete': True, 'seconds': time.monotonic() - started, 'trials_completed': len(results) + len(confirmations),
                  'selected_config': config_lookup[winner['id']], 'single_model_seed': 42,
                  'single_model_metrics': final['metrics'], 'aggregate_metrics': aggregate,
                  'test_evaluated_only_for_selected_config': True, 'source_images_verified': len(rows),
                  'protected_models_unchanged': True, 'retained_checkpoints': 3, 'runtime_promoted': False}
    write(args.output / 'completion.json', completion)
    print(json.dumps({'complete': True, 'selected': config_lookup[winner['id']], 'seed42_test': final['metrics']['test'],
                     'three_seed_test': aggregate['test']}), flush=True)
