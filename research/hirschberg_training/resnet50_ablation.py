"""Paired-seed branch/feature ablation. No TEST inference or localizer changes."""
import hashlib
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.data import TARGETS, validate_split
from research.hirschberg_training.resnet18_experiment import load_inputs
from research.hirschberg_training.resnet50_finetune_search import (
    SEEDS, WEIGHTS_SHA256, build_model as build_full_model, optimizer_for,
)
from research.hirschberg_training.resnet50_reporting import assessment
from research.hirschberg_training.runner import batches, write
from scripts.prepare_hirschberg_602020 import CLASSES, sha


def study_plan():
    base = dict(fine_tuning='layer3_4', batchnorm='frozen', backbone_lr=1e-4,
                head_lr=.000316, weight_decay=.01, batch_size=4, dropout=0., label_smoothing=.1)
    pupil_reflex = [i * 4 + j for i, name in enumerate(TARGETS)
                    if 'pupil' in name or 'reflex' in name for j in range(4)]
    coordinates = [i for i in range(48) if i % 4 < 2]
    arms = [('A0', 'image_all_geometry', True, list(range(48))),
            ('A1', 'image_only', True, []),
            ('A2', 'geometry_only', False, list(range(48))),
            ('A3', 'image_pupil_reflex', True, pupil_reflex),
            ('A4', 'image_coordinates_only', True, coordinates)]
    return [{**base, 'id': ident, 'arm': name, 'use_image': image,
             'feature_indices': indices} for ident, name, image, indices in arms]


def build_model(torch, config, pretrained=None):
    # Every arm draws the exact same full model first. Subsetting consumes no extra RNG.
    core = build_full_model(torch, config, pretrained)
    indices = config['feature_indices']
    if not config['use_image'] and not indices:
        raise ValueError('At least one branch is required')
    if len(set(indices)) != len(indices) or any(i < 0 or i >= 48 for i in indices):
        raise ValueError('Invalid feature selection')
    if config['use_image'] and indices == list(range(48)):
        return core
    nn = torch.nn

    def sliced_linear(layer, columns):
        with torch.random.fork_rng(devices=[]):
            result = nn.Linear(len(columns), layer.out_features, bias=layer.bias is not None)
        with torch.no_grad():
            result.weight.copy_(layer.weight[:, columns])
            if layer.bias is not None:
                result.bias.copy_(layer.bias)
        return result

    class AblationModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.image = core.image if config['use_image'] else nn.Identity()
            self.geometry = (nn.Sequential(sliced_linear(core.geometry[0], indices),
                                          core.geometry[1], core.geometry[2])
                             if indices else nn.Identity())
            columns = ((list(range(2048)) if config['use_image'] else []) +
                       (list(range(2048, 2080)) if indices else []))
            self.head = nn.Sequential(sliced_linear(core.head[0], columns),
                                      core.head[1], core.head[2], core.head[3])
            self.register_buffer('imagenet_mean', core.imagenet_mean.clone())
            self.register_buffer('imagenet_std', core.imagenet_std.clone())

        def train(self, mode=True):
            super().train(mode)
            self.image.train(mode and config['batchnorm'] == 'trainable')
            return self

        def forward(self, image, geometry):
            branches = []
            if config['use_image']:
                branches.append(self.image((image - self.imagenet_mean) / self.imagenet_std))
            if indices:
                branches.append(self.geometry(geometry[:, indices]))
            return self.head(torch.cat(branches, dim=1))

    return AblationModel()


def model_checks(torch, model, pretrained, config):
    """Assert frozen weights/BN statistics are still equal to ImageNet initialization."""
    frozen = 0
    for name, value in model.image.named_parameters():
        if not value.requires_grad:
            assert torch.equal(value.detach().cpu(), pretrained[name]), name
            frozen += value.numel()
    bn_buffers = 0
    for name, value in model.image.named_buffers():
        if name.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            # This historical ImageNet state predates saved num_batches_tracked buffers.
            expected = pretrained.get(name)
            if expected is None and name.endswith('num_batches_tracked'):
                expected = torch.zeros_like(value.cpu())
            assert expected is not None and torch.equal(value.cpu(), expected), name
            bn_buffers += 1
    model.train()
    assert not any(m.training for m in model.image.modules()
                   if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    return {'frozen_backbone_parameters_verified': frozen, 'bn_buffers_verified': bn_buffers,
            'image_feature_size': 2048 if config['use_image'] else 0,
            'geometry_input_size': len(config['feature_indices']),
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def run_trial(torch, config, seed, train, val, mean, std, pretrained, context, args):
    directory = args.output / 'trials' / f"{config['id']}_seed{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = build_model(torch, config, pretrained).to(args.device)
    technical = model_checks(torch, model, pretrained, config)
    rng_initial = sha_bytes(torch.get_rng_state().numpy().tobytes() +
                            torch.cuda.get_rng_state().cpu().numpy().tobytes())
    optimizer = optimizer_for(torch, model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=.5, patience=3, threshold=1e-4,
        min_lr=[1e-7 if g['name'] == 'backbone' else 1e-6 for g in optimizer.param_groups])
    counts = torch.bincount(torch.tensor([e['class'] for e in train]), minlength=3)
    weights = (len(train) / (3 * counts.float())).to(args.device)
    write(directory / 'config.json', {**config, 'seed': seed, **technical,
          'optimizer_groups': [{'name': g['name'], 'lr': g['lr'],
                                'parameters': sum(p.numel() for p in g['params'])}
                               for g in optimizer.param_groups], 'initial_rng_sha256': rng_initial})
    history, best, stale, best_state, best_epoch = [], float('inf'), 0, None, None
    for epoch in range(1, 61):
        model.train()
        losses, order = [], []
        augmentation = hashlib.sha256()
        rates_before = {g['name']: g['lr'] for g in optimizer.param_groups}
        for batch in batches(train, config['batch_size'], shuffle=True):
            order.extend(e['row']['relative_path'] for e in batch)
            image = torch.stack([e['image'] for e in batch]).to(args.device)
            geometry = ((torch.stack([e['geometry'] for e in batch]) - mean) / std).to(args.device)
            labels = torch.tensor([e['class'] for e in batch], device=args.device)
            brightness = torch.empty(len(batch), 1, 1, 1, device=args.device).uniform_(.85, 1.15)
            augmentation.update(brightness.cpu().numpy().tobytes())
            logits = model((image * brightness).clamp(0, 1), geometry)
            loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights,
                                                      label_smoothing=config['label_smoothing'])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        vm, _ = assessment(model, val, mean, std, torch, args.device, config['batch_size'])
        scheduler.step(vm['nll'])
        history.append({'epoch': epoch, 'train_loss': statistics.mean(losses), 'val_nll': vm['nll'],
                        'val_accuracy': vm['accuracy'], 'val_macro_f1': vm['macro_f1'],
                        'val_balanced_accuracy': vm['balanced_accuracy'],
                        'learning_rates_used': rates_before,
                        'learning_rates_next': {g['name']: g['lr'] for g in optimizer.param_groups},
                        'batch_order_sha256': sha_bytes('\n'.join(order).encode()),
                        'brightness_sha256': augmentation.hexdigest()})
        if vm['nll'] < best:
            best, stale, best_epoch = vm['nll'], 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        write(directory / 'history.json', history)
        if epoch % 10 == 0:
            print(json.dumps({'arm': config['id'], 'seed': seed, 'epoch': epoch,
                              'best_val_nll': best, 'stale': stale}), flush=True)
        if epoch >= 15 and stale >= 12:
            break
    checkpoint = {'architecture': 'resnet50_branch_ablation_v1', 'config': config, 'seed': seed,
                  'state_dict': best_state, 'epoch': best_epoch, 'size': 192,
                  'geometry_mean': mean, 'geometry_std': std, 'class_order': list(CLASSES),
                  'localizer_sha256': context['localizer_sha256'], 'pretrained_sha256': WEIGHTS_SHA256,
                  'split_sha256': context['split_sha256'], 'selection_subjects': context['selection_subjects'],
                  'selection_hashes': context['selection_hashes'],
                  'normalization': 'ImageNet inside image branch; full48 TRAIN-only mean/std then feature selection',
                  'test_used': False}
    torch.save(checkpoint, directory / 'classifier_best.pt')
    del model, optimizer, scheduler, checkpoint, best_state
    torch.cuda.empty_cache()
    # Reload from the actual file, not the in-memory best state, before final metrics.
    saved = torch.load(directory / 'classifier_best.pt', map_location='cpu', weights_only=True)
    model = build_model(torch, saved['config']).to(args.device)
    model.load_state_dict(saved['state_dict'], strict=True)
    technical.update(model_checks(torch, model, pretrained, config))
    metrics = {}
    for split, examples in (('train', train), ('val', val)):
        metrics[split], details = assessment(model, examples, mean, std, torch, args.device, 4)
        write(directory / f'{split}_predictions.json', details)
    assert math.isclose(metrics['val']['nll'], best, rel_tol=1e-5, abs_tol=1e-6)
    result = {'id': config['id'], 'arm': config['arm'], 'seed': seed, 'best_epoch': best_epoch,
              'epochs_completed': len(history), 'optimizer_steps_completed': len(history) * 24,
              'best_checkpoint_updates': best_epoch * 24, 'metrics': metrics, 'technical': technical,
              'initial_rng_sha256': rng_initial, 'checkpoint': (directory/'classifier_best.pt').relative_to(args.output).as_posix(),
              'checkpoint_sha256': sha(directory/'classifier_best.pt'), 'strict_reload_verified': True,
              'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'seconds': time.monotonic()-started}
    write(directory / 'result.json', result)
    print(json.dumps({'trial_complete': config['id'], 'seed': seed, 'val_nll': metrics['val']['nll'],
                      'val_accuracy': metrics['val']['accuracy'], 'seconds': result['seconds']}), flush=True)
    del model, saved
    torch.cuda.empty_cache()
    return result


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def run(args):
    import torch
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError('Refusing to overwrite any existing experiment')
    if args.device != 'cuda' or not torch.cuda.is_available():
        raise ValueError('This controlled run requires the same CUDA device as the reference study')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.monotonic()
    baseline = WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1'
    prior = WORKSPACE/'research/hirschberg_training/runs/resnet50_regularization_20261122_v1'
    previous_plan = json.loads((prior/'experiment_plan.json').read_text())
    guards = json.loads((prior/'integrity_after.json').read_text())
    for path in prior.rglob('*'):
        if path.is_file() and 'source_snapshot' not in path.parts:
            guards[path.relative_to(WORKSPACE).as_posix()] = sha(path)
    splitdir = WORKSPACE/'data/splits/hirschberg_602020_v1'
    rows = [json.loads(line) for line in (splitdir/'all.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_split(rows)
    counts = {s: sum(r['split']==s for r in rows) for s in ('train','val','test')}
    assert counts == {'train':94,'val':31,'test':31}
    for relative, digest in guards.items():
        if sha(WORKSPACE/relative) != digest:
            raise ValueError('Protected file changed: '+relative)
    # Read saved TRAIN/VAL predicted geometry only. TEST files are integrity-hashed, never decoded.
    training_rows = [r for r in rows if r['split']=='train']
    val_rows = [r for r in rows if r['split']=='val']
    train = load_inputs(training_rows, baseline/'train_localizer_predictions.json',192,torch)
    val = load_inputs(val_rows,baseline/'val_localizer_predictions.json',192,torch)
    features = torch.stack([e['geometry'] for e in train])
    mean, std = features.mean(0), features.std(0).clamp_min(.05)
    assert torch.equal(mean,torch.tensor(previous_plan['geometry_mean']))
    assert torch.equal(std,torch.tensor(previous_plan['geometry_std']))
    weights = Path(previous_plan['weights_path'])
    assert sha(weights) == WEIGHTS_SHA256
    pretrained = torch.load(weights,map_location='cpu',weights_only=True)
    bundle = json.loads((baseline/'bundle.json').read_text())
    context = {'localizer_sha256':bundle['localizer']['sha256'],
               'split_sha256':previous_plan['split_sha256'],
               'selection_subjects':sorted(r['subject_id'] for r in training_rows+val_rows),
               'selection_hashes':sorted(r['image_sha256'] for r in training_rows+val_rows)}
    configs = study_plan()
    args.output.mkdir(parents=True)
    plan = {'arms':configs,'seeds':list(SEEDS),'fits':15,'split_counts':counts, **context,
            'epochs':60,'minimum_epochs':15,'early_stopping_patience':12,
            'selection':'mean VAL NLL; seed SD then arm ID tie-break; representative seed42 fixed',
            'test_inference':False,'source_images_added':False,'old_classifier_weights_loaded':False,
            'geometry_source':'frozen localizer saved predictions; never GT landmarks',
            'geometry_mean':mean.tolist(),'geometry_std':std.tolist(),'target_order':list(TARGETS),
            'pretrained_sha256':WEIGHTS_SHA256,'weights_path':str(weights),
            'image_preprocessing':'RGB192 letterbox [0,1], internal ImageNet normalization',
            'paired_initialization':'Draw full control model in every arm, subset shared weights without advancing RNG; unused branches removed.',
            'paired_training':'Identical initial CPU/CUDA RNG and Python seed; compare batch order and brightness hashes over common epochs.',
            'capacity_caveat':'Branch removal changes total/trainable parameters. Fixed hyperparameters are not separately optimized per arm.',
            'scheduler':'ReduceLROnPlateau factor .5 patience3 threshold1e-4',
            'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),
            'limitations':['VAL31 repeatedly exposed to development; results exploratory, not independent validation.',
                           'Seed SD is training variation, not patient-level uncertainty.',
                           'A4 removes confidence and validity jointly; cannot attribute effects separately.',
                           'Coordinates remain normalized image positions, not explicit physical Hirschberg offsets.',
                           'Geometry is decoded on original TRAIN images and reused under brightness augmentation, matching the reference protocol.']}
    write(args.output/'experiment_plan.json',plan)
    write(args.output/'integrity_before.json',guards)
    for folder in ('research/hirschberg_training','scripts','tests'):
        for path in (WORKSPACE/folder).glob('*.py'):
            if folder=='scripts' and path.name not in ('run_resnet50_ablation.py','report_resnet50_ablation.py','hirschberg_localizer.py','prepare_hirschberg_602020.py'):
                continue
            if folder=='tests' and path.name!='test_resnet50_ablation.py':
                continue
            dest=args.output/'source_snapshot'/path.relative_to(WORKSPACE)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    for rel in ('app/workspace_paths.py','research/hirschberg_localization/resnet_reference.py'):
        dest=args.output/'source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(WORKSPACE/rel,dest)
    reference=json.loads((prior/'seed_comparison.json').read_text())['seeds']
    reference={r['seed']:r for r in reference}
    results=[]
    for config in configs:
        for seed in SEEDS:
            result=run_trial(torch,config,seed,train,val,mean,std,pretrained,context,args)
            results.append(result)
            write(args.output/'ablation_results.json',results)
            if config['id']=='A0':
                delta=result['metrics']['val']['nll']-reference[seed]['metrics']['val']['nll']
                result['control_delta_nll_vs_historical']=delta
                write(args.output/'control_reproduction.json',[r for r in results if r['id']=='A0'])
                if abs(delta)>1e-6:
                    raise ValueError('Concurrent control does not reproduce reference; investigate before other arms')
    for relative,digest in guards.items():
        if sha(WORKSPACE/relative)!=digest:
            raise ValueError('Protected input changed after ablation: '+relative)
    write(args.output/'integrity_after.json',{rel:sha(WORKSPACE/rel) for rel in guards})
    write(args.output/'completion.json',{'complete':False,'training_complete':True,'trials':len(results),
          'test_inference':False,'runtime_promoted':False,'old_classifier_weights_loaded':False,
          'seconds':time.monotonic()-started,'protected_hashes_verified':len(guards),
          'gpu_peak_allocated_bytes':max(r['gpu_peak_allocated_bytes'] for r in results),
          'gpu_peak_reserved_bytes':max(r['gpu_peak_reserved_bytes'] for r in results)})
    from research.hirschberg_training.resnet50_ablation_reporting import report
    report(args.output)

