"""Evaluacion en lazo cerrado contra bots. El estado privilegiado solo se usa para medir.

    python agent/eval.py --checkpoint runs/bc/last.pt --tracks lighthouse abyss --laps 1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from stk_agent import Action
from stk_agent.config import RaceSettings
from stk_agent.env import TrainingEnv, kart_state

import common
from agent import Agent


def race(env, agent, track, seed):
    rgb, info = env.reset(seed=seed, options={'track': track})
    agent.reset()
    laps = env.settings.laps
    total = float(np.ravel(env.track['length'])[0]) * laps
    off = steps = rescues = 0
    latency = []
    best, finished = 0.0, False
    fast = hits = 0
    touched = {}                       # id del objeto -> paso del ultimo contacto
    while True:
        started = time.perf_counter()
        action = agent.act(rgb)
        latency.append(time.perf_counter() - started)
        rgb, _, terminated, truncated, info = env.step(action.as_dict())
        kart = kart_state(info['privileged'], 0)
        steps += 1
        off += not kart['is_on_road']
        rescues += action.rescue
        best = max(best, kart['overall_distance'])
        fast += kart['velocity_lc'][2] > 26
        # Bananas y chicles pisados (distancia al kart menor que 1.3 m).
        for item in info['privileged']['items']:
            if item['type'] in common.HAZARDS and np.linalg.norm(
                    np.subtract(item['location'], kart['location'])) < 1.3:
                hits += steps - touched.get(item['id'], -1000) > 90
                touched[item['id']] = steps
        finished = bool(kart['has_finished_race'])
        if terminated or truncated:
            break
    return {'track': track, 'seed': seed, 'finished': finished, 'position': kart['position'],
            'progress': round(1.0 if finished else min(best / total, 1.0), 3),
            'time': round(kart['finish_time'], 1) if finished else None,
            'seconds': round(steps / env.settings.policy_hz, 1), 'off_road': round(off / steps, 3),
            'rescues': rescues, 'hazard_hits': int(hits), 'fast': round(float(fast) / steps, 3), 'fired': dict(agent.fired), 'latency_ms_p95': round(float(np.percentile(latency, 95)) * 1000, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--tracks', nargs='+', default=['lighthouse'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1])
    parser.add_argument('--laps', type=int, default=3)
    parser.add_argument('--max-seconds', type=float, default=400)
    parser.add_argument('--config', default='{}', help='JSON con ajustes del agente (umbrales, ganancia)')
    parser.add_argument('--out', help='guardar resultados en JSON')
    args = parser.parse_args()
    agent = Agent({'checkpoint': str(Path(args.checkpoint).resolve()), **json.loads(args.config)})
    settings = RaceSettings(track=args.tracks[0], laps=args.laps, kart='tux',
                            max_seconds=args.max_seconds)
    env = TrainingEnv(settings, reward_fn=lambda c: 0.0, privileged=True)
    results = []
    try:
        for track in args.tracks:
            for seed in args.seeds:
                result = race(env, agent, track, seed)
                results.append(result)
                print(json.dumps(result), flush=True)
    finally:
        env.close()
    summary = {k: round(float(np.mean([r[k] for r in results])), 3)
               for k in ('finished', 'progress', 'position', 'off_road', 'rescues', 'hazard_hits', 'fast')}
    print('RESUMEN', json.dumps(summary))
    if args.out:
        Path(args.out).write_text(json.dumps({'summary': summary, 'races': results}, indent=1))


if __name__ == '__main__':
    main()
