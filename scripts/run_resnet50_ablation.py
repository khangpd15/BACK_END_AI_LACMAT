"""Train the five prespecified ablation arms with three paired seeds; no TEST inference."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.hirschberg_training.resnet50_ablation import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'research/hirschberg_training/runs/resnet50_ablation_20261122_v2')
    p.add_argument('--device',default='cuda')
    run(p.parse_args())
