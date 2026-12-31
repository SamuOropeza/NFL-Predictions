# NFL-Predictions

Pronósticos de la NFL con estadística y machine learning: resultado de partidos (ganador, spread, total) y estadísticas de jugadores (pases, recepciones, carreras, touchdowns).

El flujo completo, paso a paso, está en [`FLUJO.txt`](FLUJO.txt). Las fuentes de datos y su cobertura están en [`FUENTES_DE_DATOS.md`](FUENTES_DE_DATOS.md).

## Cómo usarlo (lo rápido)

Abre **`notebooks/panel_semanal.ipynb`** en VS Code (extensión Jupyter) o con `jupyter notebook`, elige el entorno `.venv` como kernel y corre las celdas en orden.

| Cuándo | Qué hacer en el notebook |
|---|---|
| Martes (ya hay resultados de la semana anterior) | Celdas 0 → 5: actualizar datos, predecir partidos y props, evaluar |
| Sábado (reporte final de lesiones) | Celdas 0, 1, 2 y 4: actualizar y volver a correr los props |
| Cualquier día | Celda 6 `ver_partido("MIN", "NE")` o celda 7 `ver_jugador("Jefferson")` |

Para un partido ya jugado: `panel.ver_partido("SEA", week=13)` muestra el resultado, el box score y lo que predijimos.
Todas las funciones del panel están en `src/nflpred/panel.py`.

## Progreso del modelo y dashboard local

- **`notebooks/progreso_modelo.ipynb`**: cómo vamos en vivo (contra el mercado), historia 2010–2026, calibración y bitácora de hipótesis.
- **Apuestas simuladas** (en puntos): `panel.apuestas_semana()` y la pestaña *Apuestas* del dashboard muestran apuestas de partido (cuotas reales) y de jugador (casa simulada), parlays sugeridos y la bolsa de puntos. Ver `reports/apuestas.md`.
- **QB titular** (H19): el calendario de nflverse no actualiza lesiones. Si el QB está Out/Doubtful o en reserva, entra su reemplazo automáticamente. Para forzarlo a mano: `config/qb_manual.csv` (game_id, team, qb_name).
- **Clima**: `panel.ver_clima()` muestra el pronóstico de viento por partido (Open-Meteo, sin clave). Los puntos y los props ya lo aplican solos. Ver `reports/clima.md`.
- **Simulación de temporada**: `python -m nflpred.simulate.season` (desde `src/`), o automática en cada ciclo. Son 10,000 temporadas simuladas con Elo+QB. Da la probabilidad de playoffs, de ganar la división, la siembra 1, la conferencia y el Super Bowl. Se guarda en `reports/simulacion_2026.csv`.
- **Dashboard local**: tiene tres pestañas. *Modelo*: cómo vamos, historia, calibración y bitácora. *Temporada*: partidos de la semana, simulación, puntos y ranking por eficiencia. *Partido*: detalle con jugadores, donde *esperado* es lo que espera el modelo y *prom.* es el promedio reciente del jugador.
- **Dashboard local (cómo generarlo)**: `python scripts/generar_dashboard.py --abrir` (o la última celda del notebook). Escribe `dashboard/index.html`, un solo archivo que funciona sin internet. No tiene liga pública y no se sube a GitHub (`.gitignore`).
- **Bitácora de hipótesis**: `reports/bitacora.json`. Cada idea con su prueba, resultado y estado (aceptada, rechazada, ajustada, confirmada, pendiente).

## Automatización (GitHub Actions)

`.github/workflows/predicciones.yml` corre `scripts/ciclo_semanal.py` en GitHub, sin tu compu:

| Cuándo (CDMX) | Para qué |
|---|---|
| Martes 09:17 | Resultados de la semana anterior y predicciones de la nueva |
| Miércoles 16:17 | Props con el reporte final de lesiones del jueves |
| Sábado 09:17 | Props con el reporte final para sábado, domingo y lunes |

Cada corrida actualiza `reports/en_vivo.md` (¿cómo vamos?) y hace commit de las predicciones. La hora del commit prueba que se predijo antes del kickoff. Si nflverse todavía no publica todos los datos, la corrida no predice y espera a la siguiente.

- **Correrlo a mano:** pestaña *Actions* → *Predicciones semanales* → *Run workflow*.
- **Antes de hacer cambios tú:** `git pull`, porque el bot sube commits al repo.

## Idea

Tres capas que se alimentan entre sí:

```
JUGADOR  →  EQUIPO  →  PARTIDO
```

- **Jugador:** valor de cada jugador sobre un reemplazo de su posición, con proyección a futuro (edad, novatos, promesas).
- **Equipo:** fuerza latente (Elo, Filtro de Kalman) ajustada por la plantilla disponible esa semana (lesiones, trades) y por el cuerpo técnico.
- **Partido:** fuerza de cada equipo + contexto (localía, clima, altitud, descanso, viaje), con salida probabilística.

El benchmark a vencer es la línea de cierre del mercado.

## Estructura

```
NFL-Predictions/
├── FLUJO.txt                 # diagrama de flujo del proyecto
├── FUENTES_DE_DATOS.md       # de dónde sale cada dato y qué falta
├── config/settings.yaml      # temporadas train/val/test/live e hiperparámetros
├── data/
│   ├── raw/                  # descargas (no se versionan)
│   └── processed/            # parquet limpio (no se versiona)
├── src/nflpred/
│   ├── ingest/               # nflverse, momios, estadios, clima
│   ├── players/              # valor, proyección, disponibilidad
│   ├── team/                 # elo, kalman, ajuste por plantilla, coaching
│   ├── features/             # contexto del partido y tabla final
│   ├── models/               # partido, props, ensemble
│   ├── simulate/             # Monte Carlo de temporada
│   ├── evaluate/             # backtest walk-forward y métricas
│   └── predict.py            # pipeline semanal
├── predictions/2026/         # predicciones guardadas antes de cada partido
├── scripts/auditar_datos.py  # verifica cobertura y frescura de las fuentes
├── notebooks/
└── tests/
```

## División temporal

| Conjunto | Temporadas | Uso |
|---|---|---|
| Entrenamiento | 2010–2024 | ajustar modelos |
| Validación | 2025 | hiperparámetros y pesos del ensemble |
| Prueba | 2026, semanas 1–13 | evaluación única, sin re-ajustar |
| En vivo | 2026, semana 14 a playoffs | predicciones guardadas antes del kickoff |

## Instalación

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Descargar datos

Desde la raíz del repo (una instrucción por línea, funciona igual en PowerShell):

```
cd src
python -m nflpred.ingest.nflverse --seasons 2010-2026
cd ..
python scripts/auditar_datos.py
```

## Predicción semanal

```
cd src
python -m nflpred.predict --week 15                # modelo principal: Elo + ajuste por QB
python -m nflpred.predict --week 15 --model elo    # Elo base, como referencia
```

Genera `predictions/2026/semana_XX_<modelo>.csv` (no se sobrescribe: es la bitácora en vivo) y el ranking de esa semana. Resultados del backtest: [`reports/elo_baseline.md`](reports/elo_baseline.md) y [`reports/elo_qb.md`](reports/elo_qb.md).

## Segunda opinión por eficiencia (Kalman)

`panel.predecir_kalman(15)` guarda dos modelos más: `kalman` (fuerza ofensiva y defensiva por EPA/jugada, con el QB separado) y `combinado` (Elo+QB + Kalman). La tabla de partidos marca **⚑** cuando el Kalman y Elo+QB discrepan 3 puntos o más. Resultados: [`reports/kalman.md`](reports/kalman.md).

## Puntos: total, TDs y field goals

`panel.predecir_puntos(15)` (celda 3b del notebook). Muestra el total propio contra la línea de over/under y, por equipo: puntos, TDs (pase / carrera / defensa o equipos especiales), FGs, P(≥3 TDs) y P(≥2 FGs). Detalles y resultados: [`reports/puntos.md`](reports/puntos.md).

## Props de jugadores

```
cd src
python -m nflpred.predict_props --week 15
```

Yardas de pase, recepción y carrera, recepciones y probabilidad de anotar, con rangos (p10–p90). Detalles y resultados: [`reports/props.md`](reports/props.md).

**Actualizar solo la temporada actual** (conserva el historial):

```
cd src
python -m nflpred.ingest.nflverse --seasons 2026 --only schedules pbp player_stats injuries rosters_weekly
```
