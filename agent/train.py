"""Behavior cloning. Solo necesita torch, torchvision, numpy y Pillow (sirve en Colab/Kaggle).

    python agent/train.py --data data/processed --out runs/bc
    python agent/train.py --data data/processed data/dagger --out runs/dagger --init runs/bc/last.pt --lr 1e-4
"""
import argparse
import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import common
from model import Driver, HORIZON, STEER_BINS


class Clips(Dataset):
    def __init__(self, roots, split, window, dodge_roots=(), dodge_share=0.08):
        """De dodge_roots solo se usan los momentos en que el experto esquivaba."""
        self.window = window
        only_dodge = []
        self.episodes, index = [], []
        tracks, steer, boost, turbo, dodge = [], [], [], [], []
        for root in map(Path, [*roots, *dodge_roots]):
            restricted = str(root) in {str(Path(r)) for r in dodge_roots}
            for entry in json.loads((root / 'index.json').read_text(encoding='utf-8')):
                held_out = zlib.crc32(entry['id'].encode()) % 12 == 0 and not entry.get('dagger')
                if held_out != (split == 'val'):
                    continue
                with np.load(root / f"{entry['id']}.npz") as z:
                    episode = {k: z[k] for k in ('offsets', 'labels', 'aux', 'valid')}
                episode['bin'] = str(root / f"{entry['id']}.bin")
                # Sin etiqueta de rival (-1) se ignora en la perdida.
                episode['target'] = np.full(len(episode['labels']), -1, np.float32)
                extra = root / f"{entry['id']}.extra.npz"
                if extra.exists():
                    with np.load(extra) as z:
                        episode['target'] = z['target'].astype(np.float32)
                        if 'dodge' in z.files:
                            episode['dodge'] = z['dodge']
                rows = np.flatnonzero(episode['valid'])
                if restricted:
                    rows = rows[episode['dodge'][rows]]
                only_dodge.append(np.full(len(rows), restricted))
                e = len(self.episodes)
                self.episodes.append(episode)
                index.append(np.stack([np.full(len(rows), e), rows], 1))
                tracks += [entry['track']] * len(rows)
                steer.append(np.abs(episode['labels'][rows, 0]))
                # Momentos previos a un aceleron (turbo pad, derrape): se muestrean mas.
                speed = episode['aux'][:, 0] * 25
                padded = np.concatenate([speed, np.repeat(speed[-1:], 22)])
                ahead = np.lib.stride_tricks.sliding_window_view(padded, 23).max(1)
                turbo.append(((ahead > 25.0) & (speed < 24.0))[rows])
                dodge.append(episode.get('dodge', np.zeros(len(speed), bool))[rows])
                boost.append(np.full(len(rows), bool(entry.get('dagger'))))
        self.index = np.concatenate(index)
        _, inverse, counts = np.unique(tracks, return_inverse=True, return_counts=True)
        # Balance parcial por pista y mas peso a las curvas.
        weights = (1.0 / np.sqrt(counts))[inverse] * (1.0 + np.concatenate(steer))
        weights[np.asarray(tracks) == 'lighthouse'] *= 1.3
        weights[np.concatenate(boost)] *= 3.0        # correcciones DAgger
        weights[np.concatenate(turbo)] *= 2.0
        weights[np.concatenate(dodge)] *= 3.0        # esquivar bananas y chicles
        mask = np.concatenate(only_dodge)
        if mask.any():                               # fraccion fija de las muestras
            weights[mask] *= dodge_share / (1 - dodge_share) * weights[~mask].sum() / weights[mask].sum()
        self.weights = weights
        self.files = {}

    def __len__(self):
        return len(self.index)

    def _image(self, episode, i):
        data = self.files.get(episode['bin'])
        if data is None:
            data = self.files[episode['bin']] = np.memmap(episode['bin'], np.uint8, 'r')
        a, b = episode['offsets'][i], episode['offsets'][i + 1]
        return np.array(Image.open(io.BytesIO(data[a:b].tobytes())).convert('RGB'))

    def __getitem__(self, k):
        e, i = self.index[k]
        episode = self.episodes[e]
        frames = [self._image(episode, max(0, i - d)) for d in range(self.window - 1, -1, -1)]
        clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        labels = episode['labels']
        future = labels[np.minimum(np.arange(i, i + HORIZON), len(labels) - 1), 0]
        return (clip, torch.from_numpy(future.copy()), torch.from_numpy(labels[i, 1:].copy()),
                torch.from_numpy(episode['aux'][i].copy()), torch.tensor(episode['target'][i]))


def augment(clips, steer):
    """Color y desplazamiento pequeno (igual para todo el clip). Sin flip: rompe el HUD."""
    b, t, c, h, w = clips.shape
    device = clips.device
    def factor(spread):
        return 1 + spread * (torch.rand(b, 1, 1, 1, 1, device=device) * 2 - 1)
    clips = clips * factor(0.25)
    mean = clips.mean((1, 2, 3, 4), keepdim=True)
    clips = (clips - mean) * factor(0.25) + mean
    gray = clips.mean(2, keepdim=True)
    clips = (gray + (clips - gray) * factor(0.35)).clamp(0, 1)
    dx = torch.randint(-8, 9, (b,), device=device).float()
    dy = torch.randint(-4, 5, (b,), device=device).float()
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2] = -2 * dx / w
    theta[:, 1, 2] = -2 * dy / h
    grid = F.affine_grid(theta, (b, c, h, w), align_corners=False).repeat_interleave(t, 0)
    clips = F.grid_sample(clips.flatten(0, 1), grid, padding_mode='border',
                          align_corners=False).view(b, t, c, h, w)
    # Contenido movido a la derecha = kart girado a la izquierda -> corregir a la derecha.
    steer = (steer + 0.006 * dx[:, None]).clamp(-1, 1)
    return clips, steer


def soft_bins(target):
    """Reparte cada valor entre los dos bins vecinos."""
    x = (target + 1) / 2 * (STEER_BINS - 1)
    low = x.floor().long().clamp(0, STEER_BINS - 2)
    frac = x - low
    out = torch.zeros(*target.shape, STEER_BINS, device=target.device)
    out.scatter_(-1, low.unsqueeze(-1), (1 - frac).unsqueeze(-1))
    out.scatter_(-1, (low + 1).unsqueeze(-1), frac.unsqueeze(-1))
    return out


def run(model, loader, device, optimizer=None, scheduler=None, scaler=None, pos_weight=None):
    training = optimizer is not None
    model.train(training)
    horizon = torch.tensor([1.0] + [0.25] * (HORIZON - 1), device=device)
    totals, count = {}, 0
    counts = torch.zeros(len(common.BINARY), 3, device=device)   # tp, fp, fn
    started = time.time()
    for step, (clips, steer, binary, aux, target) in enumerate(loader):
        target = target.to(device)
        clips = clips.to(device, non_blocking=True).float() / 255
        steer, binary, aux = steer.to(device), binary.to(device), aux.to(device)
        if training:
            clips, steer = augment(clips, steer)
        with torch.set_grad_enabled(training), torch.autocast('cuda', enabled=device == 'cuda'):
            out = model(clips)
            logp = out['steer'].float().log_softmax(-1)
            loss_steer = (-(soft_bins(steer) * logp).sum(-1) * horizon).sum(1).mean() / horizon.sum()
            loss_binary = F.binary_cross_entropy_with_logits(out['binary'].float(), binary, pos_weight=pos_weight)
            loss_aux = F.smooth_l1_loss(out['aux'].float(), aux)
            known = (target >= 0).float()
            loss_target = (F.binary_cross_entropy_with_logits(
                out['target'].float(), target.clamp(0, 1), reduction='none') * known).sum() / known.sum().clamp(min=1)
            loss = loss_steer + loss_binary + loss_aux + 0.5 * loss_target
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        n = len(steer)
        count += n
        mae = (model.expected_steer(out['steer'][:, 0].float().detach()) - steer[:, 0]).abs().mean()
        for key, value in (('loss', loss), ('steer', loss_steer), ('binary', loss_binary),
                           ('aux', loss_aux), ('target', loss_target), ('steer_mae', mae)):
            totals[key] = totals.get(key, 0) + value.item() * n
        predicted, truth = out['binary'].detach() > 0, binary > 0.5
        counts[:, 0] += (predicted & truth).sum(0)
        counts[:, 1] += (predicted & ~truth).sum(0)
        counts[:, 2] += (~predicted & truth).sum(0)
        if training and step % 100 == 0:
            print(f'  paso {step}/{len(loader)} loss {totals["loss"] / count:.3f} '
                  f'mae {totals["steer_mae"] / count:.3f} {count / (time.time() - started):.0f} muestras/s', flush=True)
    result = {k: round(v / count, 4) for k, v in totals.items()}
    f1 = 2 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1] + counts[:, 2]).clamp(min=1)
    result['f1'] = {name: round(v, 3) for name, v in zip(common.BINARY, f1.tolist())}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', nargs='+', default=['data/processed'])
    parser.add_argument('--dodge-data', nargs='+', default=[], help='datos DAgger: solo los momentos de esquivar')
    parser.add_argument('--out', default='runs/bc')
    parser.add_argument('--window', type=int, default=4, help='1 = baseline sin memoria')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--samples', type=int, default=200_000, help='muestras por epoca')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--init', help='pesos iniciales (fine-tuning)')
    parser.add_argument('--resume', action='store_true', help='continuar desde --out/last.pt')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = Clips(args.data, 'train', args.window, args.dodge_data)
    val = Clips(args.data, 'val', args.window)
    print(f'train {len(train)} muestras / {len(train.episodes)} episodios; val {len(val)}', flush=True)
    sampler = WeightedRandomSampler(torch.from_numpy(train.weights), min(args.samples, len(train)))
    options = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                   persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, sampler=sampler, drop_last=True, **options)
    val_sampler = np.linspace(0, len(val) - 1, min(20_000, len(val))).astype(int).tolist()
    val_loader = DataLoader(val, sampler=val_sampler, batch_size=args.batch, pin_memory=True,
                            num_workers=min(args.workers, 2))

    resume = args.resume and (out / 'last.pt').exists()
    model = Driver(pretrained=not (args.init or resume)).to(device)
    if args.init:
        weights = torch.load(args.init, map_location=device, weights_only=True)['model']
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and all(k.startswith('target') for k in missing), (missing, unexpected)

    labels = np.concatenate([e['labels'][e['valid']] for e in train.episodes])[:, 1:]
    rate = labels.mean(0).clip(1e-4, 1 - 1e-4)
    # Peso suave a las clases raras para no disparar falsos positivos.
    pos_weight = torch.tensor(np.clip(np.sqrt((1 - rate) / rate), 1, 5), dtype=torch.float32, device=device)

    head = [p for n, p in model.named_parameters() if not n.startswith('backbone')]
    optimizer = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': args.lr / 3},
                                   {'params': head, 'lr': args.lr}], weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [args.lr / 3, args.lr], total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    start = 0
    if resume:
        state = torch.load(out / 'last.pt', map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start = state['epoch'] + 1

    for epoch in range(start, args.epochs):
        started = time.time()
        a = run(model, train_loader, device, optimizer, scheduler, scaler, pos_weight)
        b = run(model, val_loader, device, pos_weight=pos_weight)
        record = {'epoch': epoch, 'minutes': round((time.time() - started) / 60, 1), 'train': a, 'val': b}
        print(json.dumps(record), flush=True)
        with (out / 'log.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'epoch': epoch, 'window': args.window}, out / 'last.tmp')
        (out / 'last.tmp').replace(out / 'last.pt')
        # Copia ligera por epoca: se elige por conduccion (eval.py), no por loss.
        torch.save({'model': model.state_dict(), 'window': args.window, 'epoch': epoch},
                   out / f'epoch{epoch:02d}.pt')


if __name__ == '__main__':
    main()
