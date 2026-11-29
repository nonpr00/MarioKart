"""Constantes y funciones compartidas por preprocesado, entrenamiento y agente."""
import numpy as np
from PIL import Image

WIDTH, HEIGHT = 224, 128
HZ = 15                      # frecuencia de las muestras de entrenamiento
BINARY = ('acceleration', 'brake', 'nitro', 'drift', 'fire', 'rescue')
LOOKAHEAD = (5.0, 10.0, 20.0, 35.0)   # metros por delante para la tarea auxiliar
# aux: velocidad, desvio lateral, rumbo (sin), on_road, energia, (lateral, frente) por punto
AUX_DIM = 5 + 2 * len(LOOKAHEAD)

POWERUPS = ('nothing', 'bubblegum', 'cake', 'bowling', 'zipper', 'plunger', 'switch',
            'swatter', 'rubberball', 'parachute', 'anvil')
HAZARDS = (1, 4)             # Item.Type: BANANA, BUBBLEGUM (chicle)
ICON = (slice(0, 28), slice(80, 144))   # zona del icono del arma en el frame reducido


def resize(rgb):
    """RGB uint8 [H,W,3] -> uint8 [HEIGHT,WIDTH,3]. Igual en datos y en carrera."""
    image = Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.BILINEAR)
    return np.asarray(image)


class Centerline:
    """Linea central del circuito principal, construida desde track.npz."""
    def __init__(self, track):
        nodes = track['path_nodes']
        offsets, successors = track['successor_offsets'], track['successor_values']
        order, seen, n = [], set(), 0
        while n not in seen:
            seen.add(n)
            order.append(n)
            n = int(successors[offsets[n]])
        distance = track['path_distance'][order, 0].astype(float)
        keep = np.argsort(distance, kind='stable')
        self.s = distance[keep]
        self.points = nodes[order][keep][:, 0].astype(float)
        self.length = float(np.ravel(track['length'])[0])
        self.width = track['path_width']
        s = np.r_[self.s, self.s[0] + self.length]
        p = np.r_[self.points, self.points[:1]]
        self._s, self._p = s, p

    def at(self, s):
        s = (np.asarray(s, float) - self._s[0]) % self.length + self._s[0]
        return np.stack([np.interp(s, self._s, self._p[:, i]) for i in range(3)], axis=-1)

    def nearest_s(self, location, guess, span=15.0):
        """distance_down_track puede saltar en atajos; se refina alrededor de el."""
        s = guess + np.linspace(-span, span, 61)
        d = np.linalg.norm(self.at(s)[:, [0, 2]] - np.asarray(location)[[0, 2]], axis=1)
        return float(s[np.argmin(d)])


def kart_frame(kart):
    """Origen y ejes (frente, derecha) del kart en el plano XZ."""
    location = np.asarray(kart['location'], float)
    forward = (np.asarray(kart['front'], float) - location)[[0, 2]]
    forward /= np.linalg.norm(forward) + 1e-8
    right = np.array([forward[1], -forward[0]])
    return location, forward, right


def to_local(points, location, forward, right):
    """Puntos del mundo -> columnas (lateral derecha, frente)."""
    delta = np.asarray(points)[..., [0, 2]] - location[[0, 2]]
    return np.stack([delta @ right, delta @ forward], axis=-1)


def aux_features(line, kart):
    """Objetivos auxiliares a partir del estado privilegiado (solo entrenamiento)."""
    location, forward, right = kart_frame(kart)
    s = line.nearest_s(location, kart['distance_down_track'])
    center = to_local(line.at(s), location, forward, right)
    tangent = line.at(s + 4.0) - line.at(s)
    tangent = tangent[[0, 2]] / (np.linalg.norm(tangent[[0, 2]]) + 1e-8)
    ahead = to_local(line.at(s + np.array(LOOKAHEAD)), location, forward, right)
    aux = np.empty(AUX_DIM, np.float32)
    aux[:5] = (kart['velocity_lc'][2] / 25.0, np.clip(center[0] / 8.0, -2, 2),
               tangent @ right, float(bool(kart['is_on_road'])), kart['energy'] / 20.0)
    aux[5:] = np.clip(ahead / np.array(LOOKAHEAD)[:, None], -2, 2).ravel()
    return aux


def target_ahead(state, slot):
    """Hay un rival delante, a tiro (solo para etiquetar)."""
    me = next(k for k in state['karts'] if k['id'] == slot)
    location, forward, right = kart_frame(me)
    for other in state['karts']:
        if other['id'] != slot:
            lateral, front = to_local(np.asarray(other['location']), location, forward, right)
            if 2.0 < front < 35.0 and abs(lateral) < 2.0 + 0.12 * front:
                return True
    return False
