"""DAgger: conduce el modelo y el experto etiqueta cada estado visitado.

    python agent/dagger.py --checkpoint runs/bc/last.pt --out data/dagger --tracks lighthouse abyss --beta 0.3
    python agent/train.py --data data/processed data/dagger --init runs/bc/last.pt --out runs/dagger1 --lr 1e-4 --epochs 3
"""
import argparse
import io
import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from stk_agent import Action
from stk_agent.config import RaceSettings
from stk_agent.env import TrainingEnv, kart_state

import common
from agent import Agent
from expert import Expert


def collect(env, agent, track, seed, beta, out):
    rgb, info = env.reset(seed=seed, options={'track': track})
    agent.reset()
    expert = Expert(env.track)
    rng = np.random.default_rng(seed)
    jpegs, labels, aux, targets, dodges = [], [], [], [], []
    step, use_expert = 0, False
    perturb, push = 0, 0.0
    while True:
        kart = kart_state(info['privileged'], 0)
        teacher = expert.act(kart, info['privileged']['items'])
        student = agent.act(rgb)
        if step % (env.settings.policy_hz // common.HZ) == 0:
            buffer = io.BytesIO()
            Image.fromarray(common.resize(rgb)).save(buffer, 'JPEG', quality=85)
            jpegs.append(buffer.getvalue())
            # Direccion y pedales del experto; objetos, nitro y derrape del modelo.
            labels.append((teacher.steer, teacher.acceleration, teacher.brake,
                           student.nitro, student.drift, student.fire, teacher.rescue))
            aux.append(common.aux_features(expert.line, kart))
            targets.append(common.target_ahead(info['privileged'], 0))
            dodges.append(expert.dodging)
        if step % 30 == 0:               # mezcla en tramos de 1 s
            use_expert = rng.random() < beta
        action = teacher if use_expert else student
        # Empujones aleatorios (trompos, salidas) para tener ejemplos de recuperacion.
        if perturb == 0 and step > 300 and rng.random() < 1 / 600:
            perturb, push = int(rng.integers(30, 75)), float(rng.choice((-1.0, 1.0)))
        if perturb:
            perturb -= 1
            action = Action(steer=push, acceleration=1.0, drift=True)
        if teacher.rescue:
            action = Action(rescue=True)
        rgb, _, terminated, truncated, info = env.step(action.as_dict())
        step += 1
        if terminated or truncated:
            break
    name = f'dagger_{uuid.uuid4().hex}'
    (out / f'{name}.bin').write_bytes(b''.join(jpegs))
    np.savez(out / f'{name}.npz', offsets=np.cumsum([0] + [len(j) for j in jpegs]),
             labels=np.asarray(labels, np.float32), aux=np.stack(aux),
             valid=np.ones(len(jpegs), bool))
    np.savez(out / f'{name}.extra.npz', target=np.asarray(targets, np.int8),
             dodge=np.asarray(dodges, bool))
    progress = kart_state(info['privileged'], 0)['overall_distance']
    return {'id': name, 'track': track, 'dagger': True, 'frames': len(jpegs),
            'distance': round(float(progress))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', default='data/dagger')
    parser.add_argument('--tracks', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--beta', type=float, default=0.3, help='fraccion del tiempo que conduce el experto')
    parser.add_argument('--max-seconds', type=float, default=150)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else []
    agent = Agent({'checkpoint': str(Path(args.checkpoint).resolve())})
    settings = RaceSettings(track=args.tracks[0], laps=3, kart='tux', max_seconds=args.max_seconds)
    env = TrainingEnv(settings, reward_fn=lambda c: 0.0, privileged=True)
    try:
        for seed in args.seeds:
            for track in args.tracks:
                entry = collect(env, agent, track, seed + 100 * len(index), args.beta, out)
                index.append(entry)
                index_path.write_text(json.dumps(index, indent=1))
                print(json.dumps(entry), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
