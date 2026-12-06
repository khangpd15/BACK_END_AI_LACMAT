import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.hirschberg_training.resnet50_regularization import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'research/hirschberg_training/runs/resnet50_regularization_20261122_v1');p.set_defaults(epochs=60,device='cuda');run(p.parse_args())
