"""Separate v2 numerical-stability experiment; v1 results remain unchanged."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts import hirschberg_iris_geometry_pilot as pilot
from scripts.hirschberg_all_image_review import digest,write_json

V1=pilot.OUT
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_center_width_tightcrop_stable_v2')
ORIGINAL_FACTORY=pilot.model_factory


def stable_model(torch,initializer):
    model=ORIGINAL_FACTORY(torch,initializer)
    nn=torch.nn
    model.head=nn.Sequential(nn.GroupNorm(8,64),nn.AvgPool2d(8),nn.Flatten(),nn.Linear(64*36,128),nn.ReLU(),nn.Linear(128,4))
    # Initial geometry: midpoint at crop center, horizontal edges at25/75%.
    # Zero last-layer logits prevent arbitrary transferred feature magnitudes
    # from saturating sigmoid/tanh before the regression head learns.
    nn.init.zeros_(model.head[-1].weight);nn.init.zeros_(model.head[-1].bias)
    return model


def freeze():
    if OUT.exists():raise ValueError('Refusing overwrite')
    prior=json.loads((V1/'completion.json').read_text(encoding='utf-8'))
    assert prior['default_tool_unchanged']
    OUT.mkdir(parents=True);pilot.protected_snapshot(OUT)
    protected=json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'))
    for path in V1.rglob('*'):
        if path.is_file():protected[str(path.relative_to(ROOT))]=digest(path)
    protected[str((pilot.WORK/'active_proposals.json').relative_to(ROOT))]=digest(pilot.WORK/'active_proposals.json')
    active=json.loads((pilot.WORK/'active_proposals.json').read_text(encoding='utf-8'))
    protected[active['path']]=digest(resolve_workspace_path(ROOT/active['path']));write_json(OUT/'protected_before.json',protected)
    (OUT/'snapshot.json').write_bytes((V1/'snapshot.json').read_bytes())
    config=json.loads((V1/'config.json').read_text(encoding='utf-8'))
    config.update(architecture='iris_center_width_tilt_groupnorm_v2',head_feature_normalization='GroupNorm8 channels64',
                  last_layer_initialization='zero weights/bias -> centered horizontal edges',
                  reason='v1 final output saturates at crop edge;0/109 coordinate-valid training proposals',
                  previous_experiment=str(V1.relative_to(ROOT)))
    write_json(OUT/'config.json',config)
    (OUT/'PROTOCOL.md').write_text('# Frozen v2 numerical-stability pilot\n\n'+json.dumps(config,indent=2)+'\n\n'
        'This is an explicitly separate experiment motivated by v1 head saturation, not a replacement of its reports. '
        'V1 showed0/109 valid proposals and must be reported alongside v2. '
        'Only new head adds GroupNorm and zero last-layer initialization. Same labels109, same detector-only crops, '
        'same seed31415,600steps,batch16,lr0.001,loss/decoder and sampling plan. '
        'Final checkpoint only; no best milestone or hyperparameter search after v2 results. '
        'Training-fit metrics only: no new independent labels or subjects available. '
        'No default tool activation regardless of training-fit gain. Preserve pupil/reflex, active default iris and original data/checkpoints.\n',encoding='utf-8')
    write_json(OUT/'frozen_hashes.json',{n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','train'));args=parser.parse_args()
    if args.mode=='freeze':freeze()
    else:
        pilot.OUT=OUT;pilot.model_factory=stable_model;pilot.train()


if __name__=='__main__':main()
