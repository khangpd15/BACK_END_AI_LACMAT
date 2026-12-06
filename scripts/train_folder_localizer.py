"""Train fresh pupil/reflex/iris models using verified landmarks in IMAGE_REAL_STRABISMUS."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.hirschberg_training.folder_localizer import run
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('D:/IMAGE_REAL_STRABISMUS'))
    p.add_argument('--output',type=Path,default=ROOT/'research/hirschberg_training/runs/folder_localizer_20261122_v1')
    p.add_argument('--initialization',choices=('fresh','existing'),default='fresh')
    p.add_argument('--human-reviews',type=Path,help='Explicit human JSON; only images reviewed in this file enter TRAIN')
    p.set_defaults(device='cuda')
    run(p.parse_args())
