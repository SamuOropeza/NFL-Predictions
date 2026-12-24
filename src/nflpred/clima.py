"""Clima por partido (H20): pronóstico de Open-Meteo (gratis, sin clave) y factores de viento.

Hallazgo (2010-2025, viento medido en el partido):
- El viento baja la EFICIENCIA del pase, no el volumen: ~0.45% menos yardas de pase por mph arriba de 3,
  ~0.40% menos yardas de recepción, TDs de pase similar. La carrera no cambia.
- El mercado casi no ajusta el total por viento: la línea baja 0.07 pts/mph y lo real 0.26.
  Real − línea ≈ −0.2 pts por mph arriba de 5 (validación 2024-25: −0.14).
- Temperatura: sin efecto. Domos y techos retráctiles: viento 0.

Ojo: la calibración usa viento MEDIDO; en vivo usamos PRONÓSTICO (más ruido → efecto real algo menor).

Uso:  clima.cargar(2026, 16)  → DataFrame game_id, viento_mph, rafagas_mph, lluvia_mm, temp_f, techo
      Descarga si hay red y guarda predictions/<temporada>/clima_semana_XX.csv; si no hay red, usa el guardado.
"""
from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")

# Factores calibrados 2011-2023 (props) y 2010-2023 (totales); validados 2024-25.
VIENTO = {"w0_props": 3.0, "pass_yds": 0.0045, "rec_yds": 0.0040, "pass_td": 0.0045,
          "w0_total": 5.0, "total_pts": 0.20}

# stadium_id de nflverse → (lat, lon). Partidos internacionales u otros estadios: sin ajuste.
ESTADIOS = {
    "PHO00": (33.5276, -112.2626), "ATL97": (33.7554, -84.4008), "BAL00": (39.2780, -76.6227),
    "BUF00": (42.7738, -78.7870), "CAR00": (35.2258, -80.8528), "CHI98": (41.8623, -87.6167),
    "CIN00": (39.0955, -84.5161), "CLE00": (41.5061, -81.6995), "DAL00": (32.7473, -97.0945),
    "DEN00": (39.7439, -105.0201), "DET00": (42.3400, -83.0456), "GNB00": (44.5013, -88.0622),
    "HOU00": (29.6847, -95.4107), "IND00": (39.7601, -86.1639), "JAX00": (30.3239, -81.6373),
    "KAN00": (39.0489, -94.4839), "LAX01": (33.9535, -118.3392), "VEG00": (36.0909, -115.1833),
    "MIA00": (25.9580, -80.2389), "MIN01": (44.9737, -93.2577), "BOS00": (42.0909, -71.2643),
    "NOR00": (29.9511, -90.0812), "NYC01": (40.8135, -74.0745), "PHI00": (39.9008, -75.1675),
    "PIT00": (40.4468, -80.0158), "SFO01": (37.4030, -121.9700), "SEA00": (47.5952, -122.3316),
    "TAM00": (27.9759, -82.5033), "NAS00": (36.1665, -86.7713), "WAS00": (38.9078, -76.8645),
}
CUBIERTO = {"dome", "closed", "open", None}   # None en el calendario = techo retráctil (se cierra con mal clima)

URL = ("https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
       "&hourly=wind_speed_10m,wind_gusts_10m,precipitation,temperature_2m"
       "&wind_speed_unit=mph&temperature_unit=fahrenheit&timezone=UTC&forecast_days=16")
COLS = {"game_id": pl.String, "viento_mph": pl.Float64, "rafagas_mph": pl.Float64, "lluvia_mm": pl.Float64,
        "temp_f": pl.Float64, "techo": pl.String, "fuente": pl.String}


def _archivo(season: int, week: int) -> Path:
    return ROOT / "predictions" / str(season) / f"clima_semana_{week:02d}.csv"


def _kickoff_utc(gameday: str, gametime: str) -> datetime:
    return datetime.fromisoformat(f"{gameday}T{gametime}").replace(tzinfo=ET).astimezone(timezone.utc)


def resumen_horas(hourly: dict, kick: datetime, horas: int = 3) -> dict | None:
    """Promedio de viento/temperatura y suma de lluvia en las horas del partido (kickoff → +3 h)."""
    t = [datetime.fromisoformat(x).replace(tzinfo=timezone.utc) for x in hourly["time"]]
    ini = kick.replace(minute=0)
    idx = [i for i, x in enumerate(t) if ini <= x < ini + timedelta(hours=horas)]
    if not idx:
        return None
    pick = lambda k: [hourly[k][i] for i in idx if hourly[k][i] is not None]
    w, g, p, tf = pick("wind_speed_10m"), pick("wind_gusts_10m"), pick("precipitation"), pick("temperature_2m")
    if not w:
        return None
    return {"viento_mph": sum(w) / len(w), "rafagas_mph": max(g) if g else None,
            "lluvia_mm": sum(p) if p else None, "temp_f": sum(tf) / len(tf) if tf else None}


def _bajar(lat: float, lon: float) -> dict:
    with urllib.request.urlopen(URL.format(lat=lat, lon=lon), timeout=20) as r:
        return json.loads(r.read())["hourly"]


def pronostico(season: int, week: int, sched: pl.DataFrame | None = None) -> pl.DataFrame:
    """Descarga el pronóstico de cada partido de la semana (necesita internet)."""
    if sched is None:
        sched = pl.read_parquet(ROOT / "data" / "raw" / "schedules.parquet")
    g = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    rows, cache = [], {}
    for r in g.iter_rows(named=True):
        base = {"game_id": r["game_id"], "techo": r["roof"], "viento_mph": None, "rafagas_mph": None,
                "lluvia_mm": None, "temp_f": None}
        if r["roof"] in CUBIERTO:
            rows.append({**base, "viento_mph": 0.0, "fuente": "techo"})
            continue
        loc = ESTADIOS.get(r["stadium_id"])
        if loc is None:
            rows.append({**base, "fuente": "estadio sin coordenadas"})
            continue
        if loc not in cache:
            cache[loc] = _bajar(*loc)
        s = resumen_horas(cache[loc], _kickoff_utc(r["gameday"], r["gametime"]))
        rows.append({**base, **(s or {}), "fuente": "open-meteo" if s else "fuera de rango (>16 días)"})
    return pl.DataFrame(rows, schema=COLS)


def cargar(season: int, week: int, descargar: bool = True, sched: pl.DataFrame | None = None) -> pl.DataFrame:
    """Pronóstico más reciente: lo descarga (y guarda) si se puede; si no, usa el último guardado."""
    f = _archivo(season, week)
    if descargar:
        try:
            df = pronostico(season, week, sched).with_columns(
                pl.lit(datetime.now(ET).isoformat(timespec="seconds")).alias("generado_et"))
            f.parent.mkdir(parents=True, exist_ok=True)
            df.write_csv(f)
            return df
        except Exception as e:  # sin red, API caída, etc.: el modelo sigue sin ajuste de clima
            print(f"[clima] no se pudo descargar el pronóstico ({type(e).__name__}: {e}); uso el guardado si existe")
    if f.exists():
        return pl.read_csv(f, schema_overrides=COLS)
    return pl.DataFrame(schema=COLS)


def viento_efectivo(clima: pl.DataFrame) -> dict[str, float]:
    """game_id → viento a usar (0 bajo techo). Partidos sin dato no aparecen (factor 1)."""
    return {r["game_id"]: float(r["viento_mph"]) for r in clima.iter_rows(named=True) if r["viento_mph"] is not None}


def factor_props(viento: float | None, stat: str) -> float:
    if viento is None:
        return 1.0
    return max(0.7, 1 - VIENTO[stat] * max(viento - VIENTO["w0_props"], 0.0))


def ajuste_total(viento: float | None) -> float:
    """Puntos a restar al total del partido por viento."""
    if viento is None:
        return 0.0
    return VIENTO["total_pts"] * max(viento - VIENTO["w0_total"], 0.0)
