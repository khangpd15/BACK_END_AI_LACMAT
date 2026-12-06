"""Compare ResNet50 with CNN and ResNet18 using the frozen 60/20/20 split."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.hirschberg_training.resnet18_experiment import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(backbone='resnet50')
    parser.add_argument('--baseline-run', type=Path, default=ROOT / 'research/hirschberg_training/runs/shared_602020_20261122_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/hirschberg_training/runs/resnet50_602020_20261122_v1')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
