"""Ver al agente conducir en una ventana.

    python ver.py                       # scotland, 3 vueltas
    python ver.py lighthouse --laps 1
    python ver.py abyss --video         # ademas guarda el video
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Ver al agente conducir contra bots.')
    parser.add_argument('track', nargs='?', default='scotland', help='pista (por defecto: scotland)')
    parser.add_argument('--laps', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--video', action='store_true', help='guardar view_0.mp4')
    parser.add_argument('--sin-ventana', action='store_true', help='solo resultados, sin ventana')
    args = parser.parse_args()

    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race

    if not (ROOT / 'agent' / 'weights' / 'model.pt').is_file():
        sys.exit('Faltan los pesos en agent/weights/model.pt')
    settings = RaceSettings.load(ROOT / 'agent' / 'ver.json').updated(
        track=args.track, laps=args.laps, seed=args.seed, max_seconds=180.0 * args.laps)
    out = ROOT / 'runs' / 'ver' / f'{datetime.now():%Y%m%d-%H%M%S}-{args.track}'
    show = not args.sin_ventana
    print('Cargando... (ESC cierra la ventana)')
    report = run_race([ROOT / 'agent' / 'agent.json'], settings, out,
                      show=show, realtime=show, video=args.video)
    for row in report.get('results', []):
        time = f"{row['finish_time']:.1f} s" if row['finished'] else 'sin terminar'
        print(f"{args.track}: puesto {row['native_position']} de {settings.num_karts}, {time}")
    print(f'Resultados en {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
