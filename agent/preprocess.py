"""Filtra episodios humanos y genera un dataset compacto (15 Hz, JPEG 224x128).

    python agent/preprocess.py --data data/MarioKart --out data/processed
"""
import argparse
import hashlib
import io
import json
import multiprocessing as mp
import subprocess
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from stk_agent.dataset import CONTROL_PHASES, discover_episodes
from stk_agent.video import _read_exact, ffmpeg_executable

import common


def track_hash(path):
    with np.load(path / 'track.npz') as z:
        return hashlib.md5(np.round(z['path_nodes'], 1).tobytes()).hexdigest()


def scan(root):
    """Episodios completos y terminados, con la pista resuelta."""
    rows, hashes = [], {}
    for path in discover_episodes(root):
        meta = json.loads((path / 'meta.json').read_text(encoding='utf-8'))
        video = path / meta.get('rgb_file', 'rgb.mp4')
        if not ((path / 'data.h5').is_file() and video.is_file() and (path / 'track.npz').is_file()):
            continue
        result, settings = meta.get('result', {}), meta['settings']
        if not result.get('finished') or meta.get('source') != 'human' or meta.get('schema_version') == '1.0.0':
            continue
        key = track_hash(path)
        if settings['track'] != 'random':
            hashes[(key, settings['reverse'])] = settings['track']
        rows.append({'path': str(path), 'video': str(video), 'id': meta['episode_id'],
                     'track': settings['track'], 'reverse': settings['reverse'], 'hash': key,
                     'rgb_hz': settings.get('rgb_hz', 30), 'width': settings['width'],
                     'height': settings['height'], 'group': meta.get('group_id'),
                     'position': result.get('native_position'),
                     'lap_time': result['finish_time'] / settings['laps']})
    for row in rows:
        if row['track'] == 'random':
            row['track'] = hashes.get((row['hash'], row['reverse']), 'unknown_' + row['hash'][:6])
    return list({r['id']: r for r in rows}.values())


def select(rows, fraction, minimum):
    """Los mas rapidos por vuelta dentro de cada pista."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['track'], row['reverse'])].append(row)
    chosen = []
    for items in groups.values():
        items.sort(key=lambda r: r['lap_time'])
        chosen += items[:max(minimum, int(round(len(items) * fraction)))]
    return chosen


def decode(row, wanted):
    """Frames de video con indice en wanted (ordenado)."""
    w, h = row['width'], row['height']
    args = [ffmpeg_executable(), '-hide_banner', '-loglevel', 'error', '-threads', '1',
            '-i', row['video'], '-map', '0:v:0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    wanted = set(int(i) for i in wanted)
    last, index = max(wanted), 0
    try:
        while index <= last:
            data = _read_exact(process.stdout, w * h * 3)
            if data is None:
                break
            if index in wanted:
                yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
            index += 1
    finally:
        process.stdout.close()
        process.kill()
        process.wait()


def process_episode(job):
    row, out = job
    target = out / f"{row['id']}.npz"
    if target.exists():
        return row['id'], None
    try:
        path = Path(row['path'])
        with np.load(path / 'track.npz') as z:
            track = {k: z[k] for k in z.files}
        line = common.Centerline(track)
        step = 60 // common.HZ
        with h5py.File(path / 'data.h5', 'r') as f:
            actions = f['actions/value'][:]
            phases = f['frames/phase'][:].astype(str)
            rgb_ticks = f['rgb/frame_id'][:]
            offsets = f['privileged/state_offsets'][:]
            blob = f['privileged/state_bytes'][:]
            slot = json.loads((path / 'meta.json').read_text(encoding='utf-8'))['human_slot']
        T = len(actions)
        keep = np.flatnonzero((rgb_ticks % step == 0) & (rgb_ticks < T) &
                              np.isin(phases[rgb_ticks], CONTROL_PHASES))
        ticks = rgb_ticks[keep]
        n = len(ticks)
        labels = np.zeros((n, 7), np.float32)
        aux = np.zeros((n, common.AUX_DIM), np.float32)
        for i, a in enumerate(ticks):
            seq = actions[a:a + step]
            labels[i, 0] = seq[:, 0].mean()
            labels[i, 1:5] = seq[:, 1:5].mean(0) >= 0.5      # accel, brake, nitro, drift
            labels[i, 5:7] = seq[:, 5:7].max(0) >= 0.5       # fire, rescue
            state = json.loads(blob[offsets[a]:offsets[a + 1]].tobytes())
            kart = next(k for k in state['karts'] if k['id'] == slot)
            aux[i] = common.aux_features(line, kart)

        # Descartar como etiqueta los tramos parados de mas de 3 s (frames se conservan).
        valid = np.ones(n, bool)
        slow = (np.abs(aux[:, 0]) * 25 < 1.0) & (phases[ticks] == 'RACE_PHASE')
        run = 0
        for i in range(n):
            run = run + 1 if slow[i] else 0
            if run > 3 * common.HZ:
                valid[i] = False

        offsets_jpg = [0]
        temporary = out / f"{row['id']}.bin.tmp"
        count = 0
        with temporary.open('wb') as f:
            for frame in decode(row, keep):
                buffer = io.BytesIO()
                Image.fromarray(common.resize(frame)).save(buffer, 'JPEG', quality=85)
                f.write(buffer.getvalue())
                offsets_jpg.append(offsets_jpg[-1] + buffer.tell())
                count += 1
        if count != n:
            raise IOError(f'video incompleto: {count}/{n}')
        temporary.replace(out / f"{row['id']}.bin")
        partial = out / f"{row['id']}.tmp.npz"
        np.savez(partial, offsets=np.asarray(offsets_jpg, np.int64), labels=labels,
                 aux=aux, valid=valid)
        partial.replace(target)
        return row['id'], None
    except Exception as e:
        return row['id'], f'{type(e).__name__}: {e}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/MarioKart')
    parser.add_argument('--out', default='data/processed')
    parser.add_argument('--fraction', type=float, default=0.55)
    parser.add_argument('--minimum', type=int, default=12)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int, help='solo N episodios (prueba)')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = scan(args.data)
    chosen = select(rows, args.fraction, args.minimum)[:args.limit]
    print(f'{len(rows)} episodios terminados, {len(chosen)} seleccionados', flush=True)
    errors = {}
    with mp.Pool(args.workers) as pool:
        jobs = [(row, out) for row in chosen]
        for i, (episode, error) in enumerate(pool.imap_unordered(process_episode, jobs), 1):
            if error:
                errors[episode] = error
                print('ERROR', episode, error, flush=True)
            if i % 20 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)}', flush=True)
    index = [{k: r[k] for k in ('id', 'track', 'reverse', 'group', 'lap_time', 'position')}
             for r in chosen if r['id'] not in errors]
    (out / 'index.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    print(f'listo: {len(index)} episodios, {len(errors)} errores')


if __name__ == '__main__':
    main()
