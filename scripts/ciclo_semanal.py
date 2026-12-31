"""Ciclo semanal automático (lo corre GitHub Actions; también funciona a mano).

    python scripts/ciclo_semanal.py            # semana detectada sola
    python scripts/ciclo_semanal.py --week 15  # forzar semana

Pasos:
  1. Datos: si un archivo no existe se baja completo; si existe, solo la temporada actual.
  2. Revisión: todo partido con resultado debe estar en el play-by-play y en player_stats.
     Si nflverse aún no termina de publicar, NO se predice (la siguiente corrida lo hará).
  3. Predicciones de partidos y de puntos (no se sobrescriben) y props (archivo nuevo con fecha y hora).
     Apuestas simuladas de la semana (predictions/<temporada>/apuestas_semana_XX.csv y parlays_semana_XX.csv;
     las de partidos ya empezados quedan congeladas).
     Simulación de la temporada y playoffs (reports/simulacion_<temporada>.csv, se reemplaza cada vez).
  4. reports/en_vivo.md: evaluación de lo guardado antes de cada kickoff.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import polars as pl  # noqa: E402

from nflpred import panel  # noqa: E402
from nflpred.ingest import nflverse  # noqa: E402

SEASON = panel.TEMPORADA
# Lo que necesitan los modelos: dataset -> temporadas si hay que bajarlo completo
NEEDED = {
    "schedules": list(range(2010, SEASON + 1)),      # el ingest agrega desde 1999 para el Elo
    "pbp": list(range(2010, SEASON + 1)),            # valor de QB
    "player_stats": list(range(2010, SEASON + 1)),   # props
    "injuries": [SEASON],                            # reporte de la semana
    "rosters_weekly": [SEASON],                      # quién está activo
    "teams": [SEASON],                               # conferencias/divisiones (simulación); no va por temporada
}


def ensure_data() -> None:
    for name, full in NEEDED.items():
        f = nflverse.RAW / f"{name}.parquet"
        partial = f.exists()
        nflverse.download(name, [SEASON] if partial else full)
        print(f"ok  {name:15s} ({'solo ' + str(SEASON) if partial else 'completo'})")


def data_complete() -> bool:
    s = pl.read_parquet(nflverse.RAW / "schedules.parquet").filter(
        (pl.col("season") == SEASON) & pl.col("result").is_not_null())
    played = set(s["game_id"].to_list())
    pbp = set(pl.read_parquet(nflverse.RAW / "pbp.parquet", columns=["game_id", "season"])
              .filter(pl.col("season") == SEASON)["game_id"].unique().to_list())
    ps = set(pl.read_parquet(nflverse.RAW / "player_stats.parquet", columns=["game_id", "season"])
             .filter(pl.col("season") == SEASON)["game_id"].unique().to_list())
    missing = sorted((played - pbp) | (played - ps))
    if missing:
        print(f"Datos incompletos: {len(missing)} partidos con resultado aún sin play-by-play/stats: {missing[:5]}")
        return False
    print(f"Datos completos: {len(played)} partidos jugados de {SEASON}")
    return True


def _md(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def write_live_report() -> None:
    ev = panel.evaluar_en_vivo(SEASON)
    now = datetime.now(ZoneInfo("America/Mexico_City")).strftime("%Y-%m-%d %H:%M")
    parts = [f"# Prueba en vivo {SEASON}\n",
             f"Actualizado automáticamente: {now} (hora de CDMX). Solo cuentan predicciones guardadas "
             "**antes** de cada kickoff.\n"]
    if "partidos" in ev:
        parts += ["## Partidos (Elo + QB = principal; Elo = referencia; Kalman = segunda opinión por eficiencia; combinado = Elo+QB + Kalman)\n",
                  "Log loss: menor es mejor. ATS: % contra el spread (rentable desde 52.4%).\n",
                  _md(ev["partidos"]), ""]
    if "puntos" in ev:
        parts += ["## Puntos (total, TDs y FGs)\n",
                  "Error medio del total (propio vs mercado), % de aciertos over/under del modelo propio "
                  "y error medio de TDs por equipo.\n",
                  _md(ev["puntos"]), ""]
    if "props" in ev:
        parts += ["## Props\n",
                  "Error medio en yardas (jugadores con rol) y % de veces que el resultado cayó "
                  "dentro del rango p10–p90 (debería rondar 80%).\n",
                  _md(ev["props"]), ""]
    if not ev:
        parts.append("Todavía no hay partidos jugados con predicción guardada.\n")
    out = ROOT / "reports" / "en_vivo.md"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Reporte: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, default=None)
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()

    if not a.skip_download:
        ensure_data()
    if not data_complete():
        sys.exit(0)
    try:
        week = a.week or panel.semana_actual(SEASON)
    except (TypeError, ValueError):
        print("No quedan partidos por jugar esta temporada.")
        write_live_report()
        sys.exit(0)
    print(f"\nSemana a predecir: {week}")
    # Cada paso es independiente: si uno falla, los demás siguen y se guarda lo que salió bien.
    errores = []
    from nflpred.simulate import season as simulacion
    from nflpred import apuestas
    for nombre, paso in (("partidos", panel.predecir_partidos), ("kalman", panel.predecir_kalman),
                         ("puntos", panel.predecir_puntos), ("props", panel.predecir_props),
                         ("apuestas", lambda w, s: apuestas.generar(s, w)),
                         ("simulación", lambda w, s: simulacion.save(s))):
        try:
            paso(week, SEASON)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            errores.append(f"{nombre}: {type(e).__name__}: {e}")
    try:
        write_live_report()
    except Exception as e:  # noqa: BLE001
        errores.append(f"reporte: {type(e).__name__}: {e}")
    if errores:
        print("\nPASOS CON ERROR:\n  " + "\n  ".join(errores))
        sys.exit(1)   # la corrida se marca en rojo, pero el commit de lo que sí salió se hace igual
