# Agente autónomo para SuperTuxKart

Conduce usando solo la imagen del juego (con HUD). ResNet-34 por frame y una GRU sobre los últimos 4 frames a 15 Hz, entrenado por imitación de partidas humanas.

## Verlo conducir

Requisitos: Windows x86-64 o Linux x86-64 (glibc 2.34+), Python **3.11** de 64 bits y, de preferencia, una GPU NVIDIA.

Desde la raíz del repositorio:

```text
conda create -n stk python=3.11 -y
conda activate stk
python -m pip install --upgrade pip
python install.py
python -m pip install -r requirements-agent.txt --extra-index-url https://download.pytorch.org/whl/cu124
python ver.py scotland
```

Sin GPU NVIDIA funciona en CPU, bastante más lento.

Opciones de `ver.py`:

```text
python ver.py lighthouse --laps 1
python ver.py abyss --video
python ver.py cocoa_temple --sin-ventana
```

La lista de pistas se obtiene con `python -m stk_agent assets --config configs/collect.json`. ESC cierra la ventana.

## Entrenamiento

Los datos no se incluyen en el repositorio. Con los episodios en `data/MarioKart`:

| Paso | Comando |
|---|---|
| Preprocesar | `python agent/preprocess.py --data data/MarioKart --out data/processed` |
| Detector de armas | `python agent/items.py` (genera `weights/items.pt`) |
| Entrenar | `python agent/train.py --data data/processed --out runs/bc --epochs 8 --samples 160000` |
| Detector de rival a tiro | `python agent/target.py --init runs/bc/epoch07.pt --out runs/target/model.pt` |
| Exportar los pesos de carrera | `python agent/export.py runs/target/model.pt` |
| Evaluar | `python agent/eval.py --checkpoint runs/bc/epoch07.pt --tracks lighthouse scotland --laps 1` |
| Correcciones (DAgger) | `python agent/dagger.py --checkpoint agent/weights/model.pt --out data/dagger1 --tracks lighthouse scotland` |
| Reentrenar | `python agent/train.py --data data/processed data/dagger1 --init runs/bc/epoch07.pt --out runs/dagger1 --epochs 3 --lr 1e-4` |

Las filas de DAgger son experimentales: en las pruebas a 3 vueltas los modelos reentrenados con esos datos quedaron en peores puestos que el entrenado solo con partidas humanas, y los pesos publicados no los usan.

## Archivos

| Archivo | Contenido |
|---|---|
| `agent.py`, `agent.json` | Agente de carrera |
| `model.py`, `common.py` | Red y funciones compartidas |
| `preprocess.py`, `train.py` | Datos y entrenamiento |
| `expert.py`, `dagger.py` | Experto con estado privilegiado (solo para entrenar) |
| `eval.py` | Métricas en el juego |
| `items.py` | Etiquetas y detector del icono del arma |
| `target.py` | Entrena solo la salida de rival a tiro |
| `export.py` | Convierte un checkpoint a `weights/model.pt` |
| `weights/model.pt`, `weights/items.pt` | Pesos de carrera |
