"""Convierte un checkpoint en los pesos de carrera (media precision, ~48 MB).

    python agent/export.py runs/bc/epoch07.pt
"""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('checkpoint')
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'weights' / 'model.pt'))
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    weights = {k: v.half() if v.is_floating_point() else v for k, v in state['model'].items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix('.tmp')
    torch.save({'model': weights, 'window': state['window']}, temporary)
    temporary.replace(out)
    print(f'{out} ({out.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
