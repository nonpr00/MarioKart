"""Entrena solo la salida 'rival a tiro' sobre un modelo congelado: la conduccion no cambia.

    python agent/target.py --init runs/bc/epoch07.pt --out runs/target/model.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import Driver
from train import Clips


@torch.inference_mode()
def features(model, data, samples, device):
    """Entrada de la salida 'target' para un subconjunto al azar."""
    rows = np.random.default_rng(0).permutation(len(data))[:samples].tolist()
    loader = DataLoader(data, sampler=rows, batch_size=96, num_workers=4, pin_memory=True)
    seen, xs, ys = [], [], []
    hook = model.target.register_forward_pre_hook(lambda m, inputs: seen.append(inputs[0].float().cpu()))
    for step, (clips, _, _, _, target) in enumerate(loader):
        seen.clear()
        with torch.autocast('cuda', enabled=device == 'cuda'):
            model(clips.to(device).float() / 255)
        known = target >= 0
        xs.append(seen[0][known])
        ys.append(target[known])
        if step % 100 == 0:
            print(f'  lote {step}/{len(loader)}', flush=True)
    hook.remove()
    return torch.cat(xs), torch.cat(ys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', nargs='+', default=['data/processed'])
    parser.add_argument('--init', required=True)
    parser.add_argument('--out', default='runs/target/model.pt')
    parser.add_argument('--samples', type=int, default=120_000)
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    state = torch.load(args.init, map_location=device, weights_only=True)
    model = Driver().to(device)
    weights = {k: v.float() if v.is_floating_point() else v for k, v in state['model'].items()}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not unexpected and all(k.startswith('target') for k in missing), (missing, unexpected)
    model.eval()

    x, y = features(model, Clips(args.data, 'train', state['window']), args.samples, device)
    vx, vy = features(model, Clips(args.data, 'val', state['window']), 20_000, device)
    head = torch.nn.Linear(x.shape[1], 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=0.01)
    for epoch in range(20):
        for batch in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(head(x[batch])[:, 0], y[batch]).backward()
            optimizer.step()
    with torch.inference_mode():
        probability = head(vx)[:, 0].sigmoid()
    print(f'positivos en validacion: {vy.mean():.3f}')
    for threshold in (0.3, 0.5, 0.7):
        said, truth = probability > threshold, vy > 0.5
        hits = (said & truth).sum().item()
        print(f'umbral {threshold}: precision {hits / max(said.sum().item(), 1):.3f} '
              f'recall {hits / max(truth.sum().item(), 1):.3f}')

    model.target.load_state_dict(head.state_dict())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'window': state['window'], 'epoch': state.get('epoch')}, out)
    print(f'guardado {out}')


if __name__ == '__main__':
    main()
