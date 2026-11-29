"""Agente de carrera: solo usa la imagen RGB."""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from model import Driver, PowerupNet
from stk_agent import Action

DEFAULTS = {
    'device': 'cuda',
    'steer_gain': 1.15,
    'thresholds': {'acceleration': 0.4, 'brake': 0.6, 'nitro': 0.35, 'drift': 0.5},
    'icon_calls': 4,          # llamadas (30 Hz) con el mismo icono para creerlo
    'target_threshold': 0.5,  # rival a tiro
    'target_wait': 150,       # si no aparece rival en 5 s, lanzar igual
    'fire_cooldown': 24,      # entre dos lanzamientos
    'stuck_calls': 60,        # imagen casi quieta durante 2 s
    'stuck_threshold': 2.5,
    'grace_calls': 300,       # no actuar contra atascos en los primeros 10 s
    'wrong_way': -0.3,        # prediccion "la pista sigue detras de mi"
    'wrong_calls': 45,        # sostenida 1.5 s
    'rescue_threshold': 0.7,  # cabeza rescue del modelo
}
# Indice en aux de la componente frontal del punto mas lejano de la pista.
FAR_FORWARD = common.AUX_DIM - 1


class Agent:
    def __init__(self, config: dict):
        self.config = {**DEFAULTS, **config}
        self.device = self.config['device'] if torch.cuda.is_available() else 'cpu'
        path = Path(self.config['checkpoint'])
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.window = state['window']
        self.model = Driver().to(self.device).eval()
        missing, unexpected = self.model.load_state_dict(state['model'], strict=False)
        if unexpected or any(not k.startswith('target') for k in missing):
            raise ValueError(f'Pesos incompatibles: {missing} {unexpected}')
        self.has_target = not missing
        self.icons = PowerupNet().to(self.device).eval()
        self.icons.load_state_dict(torch.load(Path(__file__).resolve().parent / 'weights' / 'items.pt', map_location='cpu', weights_only=True))
        self.reset()
        with torch.inference_mode():   # calentamiento
            self._forward(np.zeros((360, 640, 3), np.uint8))
        self.reset()

    def reset(self):
        # Frames a 30 Hz; el modelo usa uno de cada dos (15 Hz).
        self.features = deque(maxlen=2 * self.window - 1)
        self.calls = 0
        self.previous = None
        self.still = 0
        self.wrong = 0
        self.rescue_wait = 0
        self.fire_wait = 0
        self.item, self.item_seen, self.held = 0, 0, 0
        self.fired = {}

    def _forward(self, rgb):
        self.small = common.resize(rgb)
        image = torch.from_numpy(self.small.copy()).to(self.device)
        image = image.permute(2, 0, 1)[None].float() / 255
        with torch.autocast('cuda', enabled=self.device == 'cuda'):
            feature = self.model.encode(image)[0].float()
        self.features.append(feature)
        while len(self.features) < self.features.maxlen:
            self.features.appendleft(feature)
        clip = torch.stack(list(self.features)[::2])[None]
        return self.model.head(clip)

    def _stuck(self, rgb):
        # Zona central sin HUD: el cronometro y el minimapa siempre cambian.
        h, w = rgb.shape[:2]
        view = rgb[h // 5:h * 3 // 4:4, w // 4:w * 3 // 4:4].astype(np.int16)
        if self.previous is not None:
            moving = np.abs(view - self.previous).mean() > self.config['stuck_threshold']
            self.still = 0 if moving else self.still + 1
        self.previous = view
        return self.calls > self.config['grace_calls'] and self.still > self.config['stuck_calls']

    def _fire(self, steer, out):
        """El arma se lee del HUD; las reglas eligen el momento."""
        icon = self.small[common.ICON].copy()
        x = torch.from_numpy(icon).to(self.device).permute(2, 0, 1)[None].float() / 255
        item = int(self.icons(x).argmax(1))
        if item != self.item:
            self.item, self.item_seen, self.held = item, 0, 0
        self.item_seen += 1
        self.fire_wait = max(0, self.fire_wait - 1)
        if item == 0 or self.item_seen < self.config['icon_calls']:
            return False
        self.held += 1
        if self.fire_wait:
            return False
        name = common.POWERUPS[item]
        if name == 'zipper':                       # turbo: ya, salvo en plena curva
            ready = abs(steer) < 0.5 or self.held > 30
        elif name in ('cake', 'plunger', 'bowling'):
            if self.has_target:
                aimed = float(torch.sigmoid(out['target'][0])) > self.config['target_threshold']
            else:
                aimed = self.held > 45
            straight = name != 'bowling' or abs(steer) < 0.3   # la bola va en linea recta
            ready = (aimed and straight) or self.held > self.config['target_wait']
        else:                                      # chicle, cambio, matamoscas, etc.
            ready = self.held > 15
        if ready:
            self.fire_wait, self.held = self.config['fire_cooldown'], 0
            self.fired[name] = self.fired.get(name, 0) + 1
        return ready

    @torch.inference_mode()
    def act(self, rgb) -> Action:
        self.calls += 1
        out = self._forward(rgb)
        steer = float(self.model.expected_steer(out['steer'][0, 0].float()))
        steer = float(np.clip(steer * self.config['steer_gain'], -1, 1))
        probability = dict(zip(common.BINARY, torch.sigmoid(out['binary'][0].float()).tolist()))
        on = {k: probability[k] > v for k, v in self.config['thresholds'].items()}

        fire = self._fire(steer, out)

        rescue = False
        self.rescue_wait = max(0, self.rescue_wait - 1)
        backwards = float(out['aux'][0, FAR_FORWARD]) < self.config['wrong_way']
        self.wrong = self.wrong + 1 if backwards else 0
        stuck = self._stuck(rgb)
        lost = self.calls > self.config['grace_calls'] and (
            self.wrong > self.config['wrong_calls']
            or probability['rescue'] > self.config['rescue_threshold'])
        if (stuck or lost) and self.rescue_wait == 0:
            rescue, self.still, self.wrong, self.rescue_wait = True, 0, 0, 150

        return Action(steer=steer, acceleration=float(on['acceleration'] and not on['brake']),
                      brake=on['brake'], nitro=on['nitro'], drift=on['drift'] and abs(steer) > 0.2,
                      fire=fire, rescue=rescue)
