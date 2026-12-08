# accelerated_drug_design_core

Pipeline de diseño de fármacos acelerado con IA: generación de backbones (RFdiffusion), diseño de secuencias (ProteinMPNN), validación estructural (AlphaFold/Rosetta) e inferencia surrogate (ptm/iptm).

## Estructura del proyecto

```
/
├── docker/
│   └── Dockerfile
├── pipeline/
│   ├── 1_run_rfdiffusion.py
│   ├── 2_run_mpnn_af.py
│   ├── 3_run_rosetta.py
│   ├── 4_run_inference.py
│   ├── mpnn_diverse_af.py
│   └── esm2_embedder.py
├── api/
│   ├── api.py
│   └── model.pkl
├── common/
│   └── logger.py
├── outputs/
│   └── .gitkeep
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

## Arranque con Docker

```bash
# Build
docker build -f docker/Dockerfile -t drug-accelerator .

# Run
docker run -it --rm --gpus all \
     --shm-size=8g \
     -p 8000:8000 \
     -v $HOME/accelerated_drug_design_core:/workspace/repo \
     -v $HOME/accelerated_drug_design_core/outputs:/workspace/outputs \
     drug-accelerator
```

La API REST queda disponible en `http://localhost:8000`. Comprueba el estado con `GET /health`.

## Métricas del host

`GET /metrics/system` devuelve un snapshot ligero (no bloquea) para que el backend decida carga:

| Campo | Contenido |
|-------|-----------|
| `timestamp`, `hostname` | ISO UTC y nombre del host |
| `cpu` | `percent` (`psutil.cpu_percent(interval=None)`), `count`, `load_avg_1m` |
| `memory` | `total_mb`, `used_mb`, `percent` |
| `gpus` | Por GPU: `index`, `name`, `util_percent`, `mem_used_mb`, `mem_total_mb`, `mem_percent`, `temperature_c`. Lista vacía si NVML no está o no hay GPU |
| `disk` | Uso de `/workspace/outputs`: `total_gb`, `used_gb`, `percent` |
| `network` | `bytes_sent`, `bytes_recv` acumulados y `sent_per_sec`, `recv_per_sec` respecto a la muestra anterior del proceso (0 en la primera llamada) |
| `runs` | `running_count` y `running_run_ids` de `run_status` con status `RUNNING` |

## Predictor por backbone

El paquete `predictor/` define la interfaz `SequencePredictor` y dos drivers: `h2o_automl` (default, necesita JVM) y `flaml_automl` (sin JVM). El `kind` se elige en el body del entrenamiento.

Los artefactos viven en `/workspace/predictors/{predictor_id}/` (`PREDICTOR_DIR` para cambiar la raíz): `manifest.json` más `models/`. No se guardan en MySQL. La imagen declara `VOLUME /workspace/predictors`; en el host conviene un bind mount (`-v /data/predictors:/workspace/predictors`) para que sobrevivan a `docker rm`.

| Variable | Default | Uso |
|----------|---------|-----|
| `PREDICTOR_DIR` | `/workspace/predictors` | Raíz de los artefactos |
| `H2O_NTHREADS` | `-1` | Hilos del cluster H2O |
| `H2O_MAX_MEM` | `4g` | Heap del cluster H2O |
| `PREDICTOR_DEFAULT_KIND` | `h2o_automl` | Driver si el request no manda `kind` |

`GET /health` incluye `predictors_dir_writable`, `java_available`, `java_version` y `available_predictor_kinds`. Si `java_available` es false, esa instancia no puede entrenar ni cargar H2O.

| Método | Path | Qué hace |
|--------|------|----------|
| POST | `/train/predictor` | Encola el entrenamiento (202). Siempre asíncrono. Body: `run_id`, `records` (≥ 50), `kind`, `targets`, `min_rec_at_10`, `automl`, `overwrite` |
| GET | `/train/predictor/status/{run_id}` | Fila de `predictor_jobs`. Si `COMPLETED`, métricas de CV, `selection_score`, `accepted` y el manifest |
| GET | `/predictors` | Lista de manifests |
| GET | `/predictors/{predictor_id}` | Un manifest |
| DELETE | `/predictors/{predictor_id}` | Borra artefactos y la caché en memoria |
| GET | `/predictors/{predictor_id}/export` | `.tar.gz` del directorio |
| POST | `/predictors/import` | Sube ese `.tar.gz` y lo deja en esta instancia |

Para mover un predictor a otra instancia de core: `GET /predictors/{id}/export` en el origen (descarga el `.tar.gz`) y `POST /predictors/import` en el destino. Hace falta porque el modelo es un directorio del filesystem de esa máquina, no una fila de MySQL. La fase filtrada de una campaña queda fija a `backbone_predictors.core_instance_id`: si esa instancia está caída u ocupada, el backend espera y reintenta ahí; no manda el filtro a otra, porque el artefacto no está en las demás.

Intercambiar el motor: mandar `"kind": "flaml_automl"` (o `"h2o_automl"`) en `POST /train/predictor`. La config del driver va en `automl` (`max_runtime_secs`, `max_models`, `time_budget`, `estimator_list`, `seed`).

```bash
curl -s -X POST http://localhost:8000/train/predictor \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"demo_pred","predictor_id":"demo_pred","kind":"flaml_automl","records":[]}'

curl -s http://localhost:8000/train/predictor/status/demo_pred
```

El ejemplo de arriba falla la validación de 50 filas a propósito; un body real lleva al menos 50 `records` con `seq` en formato `target/binder`, `ptm`, `i_ptm`, `mpnn` y `temperature`.

`POST /run/inference` sigue usando el surrogate ESM2 + `api/model.pkl` (umbral `ptm >= 0.2` y `iptm >= 0.2`) cuando no se envía `predictor_id`. Con `predictor_id` carga el modelo del store, puntúa con el rank-average de `ptm` e `i_ptm` y corre AlphaFold solo sobre los que pasan. Campos opcionales: `keep_frac`, `keep_min`, `filter_mode` (`top_frac`, `threshold`, `none`) y `score_threshold`. `filter_mode=none` corre AlphaFold sobre todos (control o fallback si el predictor fue rechazado). Si la `feature_spec_version` o la longitud no coinciden, el job queda `ERROR`.
