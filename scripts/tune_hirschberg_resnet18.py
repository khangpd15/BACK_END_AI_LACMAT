"""Run a 27-configuration validation screen plus six seed-confirmation trials."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.hirschberg_training.resnet18_finetune_search import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', type=Path, default=ROOT / 'research/hirschberg_training/runs/shared_602020_20261122_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/hirschberg_training/runs/resnet18_hpo_602020_20261122_v1')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
