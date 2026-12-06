from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = (root/'research/hirschberg_training/resnet18_finetune_search.py').read_text(encoding='utf-8')
prefix = src[:src.index('\ndef run(args):')]
for a,b in [
 ('ImageNet ResNet18','ImageNet ResNet50'), ('resnet18','resnet50'),
 ('f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec','0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'),
 ('math.sqrt(1e-9)','3.16e-5'), ('math.sqrt(1e-7)','3.16e-4'),
 ("'fine_tuning': mode,", "'fine_tuning': mode, 'batchnorm': 'frozen' if (index + MODES.index(mode)) % 2 == 0 else 'trainable',"),
 ('self.image.eval()', "self.image.train(mode and config['batchnorm'] == 'trainable')"),
 ('model = build_model(torch, config, pretrained).to(args.device)', 'torch.cuda.reset_peak_memory_stats()\n    model = build_model(torch, config, pretrained).to(args.device)'),
 ("'batchnorm': 'all backbone BN running statistics fixed'", "'total_parameters': sum(p.numel() for p in model.parameters()), 'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad), 'batchnorm': config['batchnorm']"),
 ("'early_stopping_patience': 10", "'early_stopping_patience': 12"), ('stale >= 10','stale >= 12'),
 ("'val_accuracy': metrics['accuracy'],", "'val_accuracy': metrics['accuracy'], 'val_balanced_accuracy': metrics['balanced_accuracy'],"),
 ("'checkpoint_sha256': sha(directory / 'classifier_best.pt')", "'checkpoint_sha256': sha(directory / 'classifier_best.pt'), 'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved()"),
 ('from research.hirschberg_training.runner import batches, classification_assessment, write','from research.hirschberg_training.runner import batches, write\nfrom research.hirschberg_training.resnet50_reporting import assessment as classification_assessment')]:
    prefix = prefix.replace(a,b)
dst = root/'research/hirschberg_training/resnet50_finetune_search.py'
if dst.exists(): raise ValueError('Engine already exists')
dst.write_text(prefix,encoding='utf-8')
