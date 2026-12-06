"""Run reviewed-label/localizer improvements and paired downstream ResNet50 comparisons."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.hirschberg_training.localizer_improvement import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'research/hirschberg_training/runs/localizer_improvement_20261122_v1')
    p.add_argument('--human-reviews',type=Path,help='Optional explicit TRAIN-only per-target human review JSON')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
