"""Validation-only staged hyperparameter search for ImageNet ResNet50 + geometry."""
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
from research.hirschberg_training.runner import batches, write
from research.hirschberg_training.resnet50_reporting import assessment as classification_assessment
from scripts.prepare_hirschberg_602020 import CLASSES, sha

SEEDS = (42, 123, 2026)
MODES = ('frozen', 'layer4', 'layer3_4')
WEIGHTS_SHA256 = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'


def search_plan():
    """27 predefined balanced trials; no test values or training outcomes are inputs."""
    rng = random.Random(20261122)
    rows = []
    for mode in MODES:
        rates = list(itertools.product((1e-5, 3.16e-5, 1e-4), (1e-4, 3.16e-4, 1e-3)))
        rng.shuffle(rates)
        values = {}
        for name, choices in (('weight_decay', (1e-4, .001, .01)), ('batch_size', (4, 8, 16)),
                              ('dropout', (0., .2, .3)), ('label_smoothing', (0., .05, .1))):
            balanced = list(choices) * 3
            rng.shuffle(balanced)
            values[name] = balanced
        for index, (backbone_lr, head_lr) in enumerate(rates):
            rows.append({'id': f'config_{len(rows)+1:02d}', 'fine_tuning': mode, 'batchnorm': 'frozen' if (index + MODES.index(mode)) % 2 == 0 else 'trainable',
                         'backbone_lr': backbone_lr, 'head_lr': head_lr,
                         **{name: choices[index] for name, choices in values.items()}})
    active = [tuple((k, v) for k, v in row.items() if k != 'id' and not (row['fine_tuning'] == 'frozen' and k == 'backbone_lr')) for row in rows]
    if len(set(active)) != len(rows):
        raise ValueError('Duplicate effective search configuration')
    return rows


def build_model(torch, config, pretrained=None):
    nn = torch.nn
    core = make_classifier(torch, backbone='resnet50')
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
            self.image.train(mode and config['batchnorm'] == 'trainable')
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
    torch.cuda.reset_peak_memory_stats()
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
          'total_parameters': sum(p.numel() for p in model.parameters()), 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad), 'batchnorm': config['batchnorm'], 'optimizer': 'AdamW',
          'scheduler': 'ReduceLROnPlateau factor .5 patience3 threshold1e-4',
          'maximum_epochs': args.epochs, 'minimum_epochs': 15, 'early_stopping_patience': 12})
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
                        'val_accuracy': metrics['accuracy'], 'val_balanced_accuracy': metrics['balanced_accuracy'], 'val_macro_f1': metrics['macro_f1'],
                        'learning_rates': {g['name']: g['lr'] for g in optimizer.param_groups}})
        if metrics['nll'] < best:
            best, stale, best_epoch = metrics['nll'], 0, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 15 and stale >= 12:
            break
    model.load_state_dict(best_state, strict=True)
    final_metrics, details = classification_assessment(model, validation, mean, std, torch, args.device, config['batch_size'])
    if not math.isclose(final_metrics['nll'], best, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError('Best-checkpoint validation replay mismatch')
    checkpoint = {'architecture': 'resnet50_imagenet_finetune_geometry_v1', 'state_dict': best_state,
                  'config': config, 'seed': seed, 'epoch': best_epoch, 'size': context['size'],
                  'geometry_mean': mean, 'geometry_std': std, 'class_order': list(CLASSES),
                  'pretrained_sha256': WEIGHTS_SHA256, 'localizer_sha256': context['localizer_sha256'],
                  'selection_subjects': context['selection_subjects'], 'selection_hashes': context['selection_hashes'],
                  'split_sha256': context['split_sha256'], 'input_normalization': 'ImageNet mean/std inside model'}
    torch.save(checkpoint, directory / 'classifier_best.pt')
    result = {'id': config['id'], 'seed': seed, 'best_epoch': best_epoch, 'epochs_completed': len(history),
              'seconds': time.monotonic() - started, 'validation': final_metrics,
              'checkpoint': (directory / 'classifier_best.pt').relative_to(args.output).as_posix(),
              'checkpoint_sha256': sha(directory / 'classifier_best.pt'), 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved()}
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
    from research.hirschberg_training.resnet50_reporting import aggregate
    args.output=args.output.resolve()
    if args.output.exists(): raise ValueError('Output already exists')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    started=time.monotonic()
    weights_path=WORKSPACE/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth'
    assert sha(weights_path)==WEIGHTS_SHA256
    pretrained=torch.load(weights_path,map_location='cpu',weights_only=True)
    baseline=WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1'
    bundle=json.loads((baseline/'bundle.json').read_text())
    split_dir=WORKSPACE/'data/splits/hirschberg_602020_v1'
    summary=json.loads((split_dir/'summary.json').read_text())
    rows=[json.loads(l) for l in (split_dir/'all.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_split(rows)
    # Only integrity hashes of TEST are accessed. No TEST features/images are fed to a model.
    guards={weights_path:WEIGHTS_SHA256}
    for row in rows: guards[WORKSPACE/row['relative_path']]=row['image_sha256']
    for name,h in summary['split_sha256'].items(): guards[split_dir/f'{name}.jsonl']=h
    for name,h in summary['source_sha256'].items(): guards[WORKSPACE/name]=h
    localizer=(baseline/bundle['localizer']['path']).resolve()
    guards[localizer]=bundle['localizer']['sha256']
    for path in WORKSPACE.glob('research/hirschberg_training/runs/**/bundle.json'):
        guards[path]=sha(path)
        old=json.loads(path.read_text(encoding='utf-8'))
        cp=(path.parent/old['classifier']['path']).resolve()
        if cp.is_file(): guards[cp]=old['classifier']['sha256']
    for s in ('train','val'): guards[baseline/f'{s}_localizer_predictions.json']=sha(baseline/f'{s}_localizer_predictions.json')
    for p,h in guards.items():
        if sha(p)!=h: raise ValueError('Protected input changed: '+str(p))
    train_rows=[r for r in rows if r['split']=='train']; val_rows=[r for r in rows if r['split']=='val']
    train=load_inputs(train_rows,baseline/'train_localizer_predictions.json',192,torch)
    validation=load_inputs(val_rows,baseline/'val_localizer_predictions.json',192,torch)
    features=torch.stack([e['geometry'] for e in train]); mean=features.mean(0); std=features.std(0).clamp_min(.05)
    context={'size':192,'localizer_sha256':bundle['localizer']['sha256'],
             'selection_subjects':sorted({r['subject_id'] for r in train_rows+val_rows}),
             'selection_hashes':sorted({r['image_sha256'] for r in train_rows+val_rows}),
             'split_sha256':summary['split_sha256'],'stage':'screening'}
    args.output.mkdir(parents=True)
    configs=search_plan(); lookup={c['id']:c for c in configs}
    plan={'configs':configs,'max_epochs':60,'early_stopping_patience':12,'screening_seed':42,'confirmation_seeds':[123,2026],
          'selection':'mean validation NLL, then standard deviation, then config ID; representative seed42 fixed',
          'test_policy':'NO current TEST inference; historical metrics are read-only comparisons',
          'bn_design':'14 frozen /13 trainable statistics; assigned alternately within mode; not paired causal controls',
          'pretrained_sha256':WEIGHTS_SHA256,'weights_path':str(weights_path),'source':'ImageNet ResNet50 V1',
          'image_normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},
          'geometry_mean':mean.tolist(),'geometry_std':std.tolist(),'geometry_method':'TRAIN mean/std unbiased, std floor .05; unchanged',
          'split_sha256':summary['split_sha256'],'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__)}
    write(args.output/'experiment_plan.json',plan)
    write(args.output/'integrity_before.json',{str(p.relative_to(WORKSPACE)):h for p,h in guards.items()})
    for path in (WORKSPACE/'research/hirschberg_training').glob('*.py'):
        dst=args.output/'source_snapshot/research/hirschberg_training'/path.name; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,dst)
    for rel in ('scripts/tune_hirschberg_resnet50.py','scripts/report_resnet50_hpo.py','scripts/evaluate_resnet50_independent.py','research/hirschberg_localization/resnet_reference.py'):
        dst=args.output/'source_snapshot'/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(WORKSPACE/rel,dst)
    results=[]
    for config in configs:
        result=run_trial(config,42,train,validation,mean,std,pretrained,context,args,torch); results.append(result)
        leaders=sorted(results,key=lambda r:(r['validation']['nll'],r['id']))[:3]
        for old in results:
            if old['id'] not in {r['id'] for r in leaders}: remove_generated_checkpoint(args.output/old['checkpoint'],args.output)
        write(args.output/'search_results.json',results)
    confirmations=[]; context['stage']='confirmation'
    for leader in leaders:
        for seed in (123,2026):
            confirmations.append(run_trial(lookup[leader['id']],seed,train,validation,mean,std,pretrained,context,args,torch))
            write(args.output/'confirmation_results.json',confirmations)
    ranking=[]
    for leader in leaders:
        runs=[leader]+[r for r in confirmations if r['id']==leader['id']]
        ranking.append({'id':leader['id'],'mean_nll':statistics.mean(r['validation']['nll'] for r in runs),
                        'std_nll':statistics.stdev(r['validation']['nll'] for r in runs),'runs':runs})
    ranking.sort(key=lambda r:(r['mean_nll'],r['std_nll'],r['id'])); winner=ranking[0]
    write(args.output/'selected_config.json',{'config':lookup[winner['id']],'ranking':ranking,'representative_seed':42,'current_test_evaluated':False})
    for old in leaders+confirmations:
        if old['id']!=winner['id']: remove_generated_checkpoint(args.output/old['checkpoint'],args.output)
    evaluated=[]
    for result in winner['runs']:
        path=args.output/result['checkpoint']; assert sha(path)==result['checkpoint_sha256']
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=build_model(torch,checkpoint['config']).to(args.device); model.load_state_dict(checkpoint['state_dict'],strict=True)
        metrics={}
        for split,examples in (('train',train),('val',validation)):
            metrics[split],details=classification_assessment(model,examples,mean,std,torch,args.device,lookup[winner['id']]['batch_size'])
            write(args.output/f'seed{result["seed"]}_{split}_predictions.json',details)
        evaluated.append({'seed':result['seed'],'checkpoint':result['checkpoint'],'sha256':result['checkpoint_sha256'],'epoch':result['best_epoch'],'metrics':metrics})
        del model; torch.cuda.empty_cache()
    write(args.output/'seed_comparison.json',{'seeds':evaluated,'aggregate':aggregate(evaluated)})
    write(args.output/'metrics.json',next(e['metrics'] for e in evaluated if e['seed']==42))
    chosen=next(e for e in evaluated if e['seed']==42)
    # Required top-level artifact is a hard link to the immutable trial checkpoint, not another 95MB copy.
    import os
    try:
        os.link(args.output/chosen['checkpoint'],args.output/'classifier_best.pt')
    except PermissionError:
        shutil.copyfile(args.output/chosen['checkpoint'],args.output/'classifier_best.pt')
    write(args.output/'bundle.json',{'classifier':{'path':'classifier_best.pt','sha256':chosen['sha256'],'config':lookup[winner['id']],'seed':42},
          'localizer':{'path':str(localizer.relative_to(WORKSPACE)),'sha256':bundle['localizer']['sha256']},'runtime_promoted':False,'calibrated':False})
    histories={r['id']+'_seed'+str(r['seed']):json.loads((args.output/r['checkpoint']).parent.joinpath('history.json').read_text()) for r in results+confirmations}
    write(args.output/'training_history.json',histories)
    for p,h in guards.items():
        if sha(p)!=h: raise ValueError('Integrity failed after search: '+str(p))
    write(args.output/'integrity_after.json',{str(p.relative_to(WORKSPACE)):sha(p) for p in guards})
    write(args.output/'completion.json',{'complete':True,'trials':33,'seconds':time.monotonic()-started,'current_test_evaluated':False,
          'old_classifier_checkpoints_deserialized':False,'protected_hashes_verified':len(guards),'gpu_peak_allocated_bytes':max(r['gpu_peak_allocated_bytes'] for r in results+confirmations),
          'gpu_peak_reserved_bytes':max(r['gpu_peak_reserved_bytes'] for r in results+confirmations),'selected':lookup[winner['id']],'runtime_promoted':False})
    print(json.dumps({'complete':True,'selected':lookup[winner['id']],'validation':aggregate(evaluated)['val']}),flush=True)

