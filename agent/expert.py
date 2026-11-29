"""Experto con estado privilegiado (pure pursuit). Solo para generar etiquetas.

    python agent/expert.py --tracks lighthouse abyss      # comprueba que completa las pistas
"""
import argparse

import numpy as np

from stk_agent import Action
from stk_agent.config import RaceSettings
from stk_agent.env import TrainingEnv, kart_state

import common


class Expert:
    def __init__(self, track, gain=2.5, base=5.0, per_speed=0.35):
        self.line = common.Centerline(track)
        self.gain, self.base, self.per_speed = gain, base, per_speed
        self.slow = 0
        self.dodging = False
        self.calls = 0

    def avoid(self, point, items, location, forward, right):
        """Desplaza el punto objetivo si hay una banana o un chicle en el camino."""
        self.dodging = False
        near = []
        for item in items:
            if item['type'] in common.HAZARDS:
                lateral, front = common.to_local(np.asarray(item['location']), location, forward, right)
                if 2.0 < front < 22.0:
                    near.append((front, lateral))
        for front, lateral in sorted(near):
            path = point[0] * front / max(point[1], 1.0)     # donde pasaria el kart
            if abs(lateral - path) < 2.0:
                wanted = lateral - 2.6 if lateral >= path else lateral + 2.6
                point = np.array([wanted * point[1] / front, point[1]])
                self.dodging = True
                break
        return point

    def act(self, kart, items=()):
        location, forward, right = common.kart_frame(kart)
        speed = kart['velocity_lc'][2]
        s = self.line.nearest_s(location, kart['distance_down_track'])
        near = common.to_local(self.line.at(s + self.base + self.per_speed * max(speed, 0)),
                               location, forward, right)
        far = common.to_local(self.line.at(s + 25.0), location, forward, right)
        near = self.avoid(near, items, location, forward, right)
        angle = np.arctan2(near[0], near[1])
        steer = float(np.clip(angle * self.gain, -1, 1))
        brake = bool(speed > 18 and abs(np.arctan2(far[0], far[1])) > 0.9)
        self.calls += 1
        # Cuenta como problema estar casi parado o ir en sentido contrario.
        stuck = (abs(speed) < 2 or far[1] < -5) and self.calls > 300
        self.slow = self.slow + 1 if stuck else min(self.slow + 1, 0)
        rescue = self.slow > 60
        if rescue:
            self.slow = -90
        return Action(steer=steer, acceleration=0.0 if brake else 1.0, brake=brake, rescue=rescue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tracks', nargs='+', default=['lighthouse'])
    parser.add_argument('--laps', type=int, default=3)
    parser.add_argument('--gain', type=float, default=2.5)
    args = parser.parse_args()
    settings = RaceSettings(track=args.tracks[0], laps=args.laps, kart='tux', max_seconds=400)
    env = TrainingEnv(settings, reward_fn=lambda c: 0.0, privileged=True)
    try:
        for track in args.tracks:
            _, info = env.reset(seed=1, options={'track': track})
            expert = Expert(env.track, gain=args.gain)
            steps = off = rescues = 0
            while True:
                action = expert.act(kart_state(info['privileged'], 0), info['privileged']['items'])
                _, _, terminated, truncated, info = env.step(action.as_dict())
                kart = kart_state(info['privileged'], 0)
                steps += 1
                off += not kart['is_on_road']
                rescues += action.rescue
                if terminated or truncated:
                    break
            print(f"{track}: terminado={kart['has_finished_race']} puesto={kart['position']} "
                  f"t={steps / 30:.1f}s fuera={off / steps:.2f} rescates={rescues}", flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
