"""Etiquetas de arma/rival y detector del icono del HUD.

    python agent/items.py --data data/MarioKart --processed data/processed
"""
import argparse
import io
import json
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from stk_agent.dataset import CONTROL_PHASES, discover_episodes

import common
from model import PowerupNet


def label_episode(job):
    """Escribe <id>.extra.npz (powerup, target) y devuelve recortes del icono."""
    path, processed = job
    meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
    name, slot, step = meta['episode_id'], meta['human_slot'], 60 // common.HZ
    with h5py.File(path / 'data.h5', 'r') as f:
        T = len(f['actions/value'])
        phases = f['frames/phase'][:].astype(str)
        rgb_ticks = f['rgb/frame_id'][:]
        offsets = f['privileged/state_offsets'][:]
        blob = f['privileged/state_bytes'][:]
    ticks = rgb_ticks[(rgb_ticks % step == 0) & (rgb_ticks < T) & np.isin(phases[rgb_ticks], CONTROL_PHASES)]
    powerup = np.zeros(len(ticks), np.int8)
    target = np.zeros(len(ticks), np.int8)
    for i, a in enumerate(ticks):
        state = json.loads(blob[offsets[a]:offsets[a + 1]].tobytes())
        kart = next(k for k in state['karts'] if k['id'] == slot)
        powerup[i] = kart['powerup']['type'] if kart['powerup']['num'] > 0 else 0
        target[i] = common.target_ahead(state, slot)
    np.savez(processed / f'{name}.extra.npz', powerup=powerup, target=target)

    with np.load(processed / f'{name}.npz') as z:
        jpg = z['offsets']
    assert len(jpg) - 1 == len(ticks), name
    data = (processed / f'{name}.bin').read_bytes()
    rng = np.random.default_rng(len(ticks))
    crops, labels = [], []
    # Pocos ejemplos "sin arma" y mas de los que si tienen.
    for i in np.flatnonzero((np.arange(len(ticks)) % 10 == 0) & ((powerup > 0) | (rng.random(len(ticks)) < 0.4))):
        image = np.asarray(Image.open(io.BytesIO(data[jpg[i]:jpg[i + 1]])).convert('RGB'))
        crops.append(image[common.ICON])
        labels.append(powerup[i])
    return name, np.stack(crops), np.asarray(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/MarioKart')
    parser.add_argument('--processed', default='data/processed')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', default=str(Path(__file__).resolve().parent / 'weights' / 'items.pt'))
    args = parser.parse_args()
    processed = Path(args.processed)
    wanted = {e['id'] for e in json.loads((processed / 'index.json').read_text(encoding='utf-8'))}
    jobs = []
    for path in discover_episodes(args.data):
        meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        if meta['episode_id'] in wanted and (path / 'data.h5').is_file():
            jobs.append((path, processed))
            wanted.discard(meta['episode_id'])
    print(f'{len(jobs)} episodios', flush=True)
    crops, labels, names = [], [], []
    with mp.Pool(args.workers) as pool:
        for i, (name, c, y) in enumerate(pool.imap_unordered(label_episode, jobs), 1):
            crops.append(c)
            labels.append(y)
            names.append(name)
            if i % 50 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)}', flush=True)

    held = [i % 10 == 0 for i in range(len(names))]
    def stack(flag):
        x = np.concatenate([c for c, h in zip(crops, held) if h == flag])
        y = np.concatenate([c for c, h in zip(labels, held) if h == flag])
        return torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(y).long()
    (x, y), (vx, vy) = stack(False), stack(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    model = PowerupNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    epochs, batch = 8, 256
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=epochs * (len(y) // batch))
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y))
        for k in range(len(y) // batch):
            rows = order[k * batch:(k + 1) * batch]
            images = x[rows].to(device).float() / 255
            images = (images * (0.8 + 0.4 * torch.rand(len(rows), 1, 1, 1, device=device))).clamp(0, 1)
            images = torch.roll(images, shifts=tuple(torch.randint(-1, 2, (2,)).tolist()), dims=(2, 3))
            loss = F.cross_entropy(model(images), y[rows].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        model.eval()
        with torch.inference_mode():
            predicted = torch.cat([model(vx[i:i + 512].to(device).float() / 255).argmax(1).cpu()
                                   for i in range(0, len(vy), 512)])
        recall = {common.POWERUPS[c]: round((predicted[vy == c] == c).float().mean().item(), 3)
                  for c in vy.unique().tolist()}
        print(f'epoca {epoch} acierto {(predicted == vy).float().mean():.4f} {recall}', flush=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    print('guardado', args.out)


if __name__ == '__main__':
    main()
