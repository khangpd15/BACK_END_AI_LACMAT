"""Render a completed pilot report without training or modifying source images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--test-report', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    history = json.loads((args.run/'history.json').read_text(encoding='utf-8'))
    test = json.loads(args.test_report.read_text(encoding='utf-8-sig'))
    config = json.loads((args.run/'config.json').read_text(encoding='utf-8'))
    rows = latest(resolve_workspace_path(ROOT/config['reviews']))
    best = min(history, key=lambda r: r['val_mean_pixel_error'])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot([h['epoch'] for h in history], [h['loss'] for h in history])
    axes[0].set(xlabel='Epoch', ylabel='Training loss', title='Center + visibility supervision')
    axes[1].plot([h['epoch'] for h in history], [h['val_mean_pixel_error'] for h in history])
    axes[1].axvline(best['epoch'], color='green', linestyle='--', label='Selected checkpoint')
    axes[1].set(xlabel='Epoch', ylabel='Mean source pixel error (log scale)', yscale='log', title='Validation only')
    axes[1].legend()
    fig.savefig(args.run/'learning_curve.png', dpi=180)
    plt.close(fig)
    image_errors = {}
    for point in test['points']:
        image_errors.setdefault(point['image'], []).append(point['pixel_error'])
    ordered = sorted(image_errors, key=lambda p: sum(image_errors[p])/len(image_errors[p]))
    chosen = ordered[:2]+ordered[-2:]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, path in zip(axes.flat, chosen):
        with Image.open(resolve_workspace_path(ROOT/path)) as im:
            ax.imshow(im)
        for point in test['points']:
            if point['image'] != path:
                continue
            true = rows[path]['points'][point['point']]['xy']
            pred = point['peak_xy']
            ax.plot([true[0], pred[0]], [true[1], pred[1]], color='yellow', linewidth=.8)
            ax.scatter(*true, facecolors='none', edgecolors='cyan', s=65, linewidths=1.3)
            ax.scatter(*pred, marker='+', color='red', s=60, linewidths=1.3)
        mean = sum(image_errors[path])/len(image_errors[path])
        ax.set_title(f'{Path(path).name}: mean {mean:.2f} px\n'+('Lower-error example' if path in ordered[:2] else 'Higher-error example'), fontsize=9)
        ax.axis('off')
    fig.suptitle('Test examples selected AFTER evaluation: cyan = human, red = CNN\nBest/worst examples are not a representative accuracy sample', fontsize=11)
    fig.savefig(args.run/'test_examples.png', dpi=180)
    plt.close(fig)
    summary = test['localization_summary']
    sources = '\n'.join(f"| {source} | {info['targets']} | {info['mean_pixel_error']:.3f} |"
                        for source, info in test['by_source'].items())
    text = f'''# Hirschberg CNN localization pilot — 2026-10-05

Train completed: {len(history)} epochs on {config['gpu']}; selected epoch {best['epoch']}.
New checkpoint: `best.pt` ({config['architecture']}).
Split: 110 training / 23 validation / 23 test images, each from a different person
according to the owner's explicit confirmation. Subject/image hashes do not cross splits.

Validation selected checkpoint: **{best['val_mean_pixel_error']:.3f} source pixels**.
Test: {test['images']} images, {test['visible_targets']} visible annotated centers.
Mean center error **{test['mean_pixel_error']:.3f} px**; median **{summary['median_pixel_error']:.3f} px**.
Within 5 px: **{summary['within_5px_fraction']:.1%}**; within 10 px: **{summary['within_10px_fraction']:.1%}**.
These percentages measure localization of annotated visible points, not screening accuracy.

| Source | Visible targets | Mean error (source px) |
| --- | ---: | ---: |
{sources}

Raw pixel errors from 224x224 and 855x235 images use different image scales; compare
within each source. No iris radius is annotated, so iris-normalized errors are unavailable.

Visibility confusion: true visible 90 -> predicted visible 90; true occluded 2 ->
predicted visible 2. Test has no not_visible targets. Accuracy {test['visibility_accuracy']:.1%}
is dominated by the visible majority; the model has **not learned reliable occlusion rejection**.
Inference remains HUMAN_REVIEW; no automatic acceptance or clinical classification.

The first pilot (v1) collapsed to background/padding, best validation error ~503 px.
It was rejected using validation alone and never evaluated on test. v2 uses spatial
cross-entropy over Gaussian point targets and position channels to distinguish the
four targets in bilateral crops. All changes are confined to the new localization module;
existing Hirschberg algorithms/checkpoints and annotations are unchanged.
After the v2 checkpoint was selected, test was evaluated without further model tuning.

This checkpoint localizes pupil and reflex centers. It does not classify Normal/Eso/Exo,
estimate calibrated clinical units, validate the new iPhone acquisition protocol,
or replace the existing Hirschberg model. Next steps are iris-scale annotation,
geometry-error evaluation and dedicated occluded/not-visible data before acceptance calibration.

![Learning curve](learning_curve.png)
![Human vs CNN examples](test_examples.png)
'''
    (args.run/'REPORT.md').write_text(text, encoding='utf-8')
    print(str((args.run/'REPORT.md').resolve()))


if __name__ == '__main__':
    main()
