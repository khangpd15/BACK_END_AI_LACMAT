"""Regenerate reports for a completed ablation; no training or TEST inference."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.hirschberg_training.resnet50_ablation_reporting import report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    report(p.parse_args().run.resolve())
