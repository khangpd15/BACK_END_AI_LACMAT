"""Train fresh pupil/reflex/iris and three-class models with a shared frozen split."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.hirschberg_training.runner import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-dir', type=Path, default=ROOT / 'data/splits/hirschberg_602020_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'research/hirschberg_training/runs/shared_602020_20261122_v1')
    parser.add_argument('--localizer-epochs', type=int, default=60)
    parser.add_argument('--classifier-epochs', type=int, default=80)
    parser.add_argument('--size', type=int, default=192)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
