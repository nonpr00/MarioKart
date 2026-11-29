# Cómo ejecutar el agente

Guía paso a paso para ver al agente conducir en SuperTuxKart desde cero.

## Qué necesitas

- Windows de 64 bits, o Linux x86-64 con glibc 2.34 o superior.
- [Miniconda](https://docs.anaconda.com/miniconda/) y [Git](https://git-scm.com/).
- De preferencia una GPU NVIDIA. Sin ella funciona, pero va mucho más lento.
- Unos 5 GB libres en disco.

No hace falta instalar SuperTuxKart ni descargar datos: el motor viene en `native/` y los pesos en `agent/weights/model.pt`.

## 1. Descargar el proyecto

```text
git clone <URL-del-repositorio>
cd <carpeta-del-repositorio>
```

En Windows, usa **Anaconda Prompt** para los siguientes pasos.

## 2. Instalar (solo la primera vez)

```text
conda create -n stk python=3.11 -y
conda activate stk
python -m pip install --upgrade pip
python install.py
python -m pip install -r requirements-agent.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

La descarga de PyTorch pesa unos 2.5 GB.

## 3. Comprobar la instalación

```text
python -c "import torch; print(torch.cuda.is_available())"
python -m stk_agent doctor --engine --look-back --config configs/test_collect.json
```

La primera línea debe imprimir `True` si tienes GPU NVIDIA. La segunda debe terminar mostrando `"valid": true`.

## 4. Ver al agente conducir

```text
conda activate stk
python ver.py scotland
```

Se abre una ventana con una carrera de 3 vueltas contra 7 bots. **ESC** la cierra. Al terminar se imprime el puesto y el tiempo.

| Quiero | Comando |
|---|---|
| Otra pista | `python ver.py lighthouse` |
| Carrera corta de 1 vuelta | `python ver.py scotland --laps 1` |
| Guardar video | `python ver.py scotland --video` |
| Otra carrera distinta | `python ver.py scotland --seed 7` |
| Solo el resultado, sin ventana | `python ver.py scotland --sin-ventana` |

Los resultados y videos quedan en `runs/ver/`.

### Pistas disponibles

`abyss`, `black_forest`, `candela_city`, `cocoa_temple`, `cornfield_crossing`, `fortmagma`, `gran_paradiso_island`, `hacienda`, `lighthouse`, `mines`, `minigolf`, `olivermath`, `ravenbridge_mansion`, `sandtrack`, `scotland`, `snowmountain`, `snowtuxpeak`, `stk_enterprise`, `volcano_island`, `xr591`, `zengarden`

## 5. Correr con el protocolo de competencia

```text
python -m stk_agent play agent/agent.json --config configs/evaluation.json --out runs/competencia --show
```

La carpeta indicada en `--out` no debe existir todavía.

## Problemas comunes

| Mensaje o síntoma | Qué hacer |
|---|---|
| `No hay wheel nativo compatible` | El entorno no es Python 3.11 de 64 bits. Repite el paso 2. |
| `No module named stk_agent` o `torch` | Falta `conda activate stk`. |
| `torch.cuda.is_available()` da `False` | Actualiza el driver de NVIDIA y reinstala con la línea de `requirements-agent.txt` del paso 2. |
| `Faltan los pesos en agent/weights/model.pt` | Comprueba que el archivo se haya subido al repositorio. |
| Va muy lento | Conecta el cargador y cierra otros programas. |
| `El proceso del motor terminó inesperadamente` | Vuelve a ejecutar; si se repite en una sola pista, prueba otra. |

## Para entrenar

El entrenamiento necesita los datos, que no están en el repositorio. Los comandos están en [agent/README.md](agent/README.md).
