"""Descarga de datos nflverse vía nflreadpy y guardado en data/raw/ como parquet.

Uso:
    python -m nflpred.ingest.nflverse --seasons 2010-2026
    python -m nflpred.ingest.nflverse --seasons 2026 --only schedules pbp injuries   # actualiza solo 2026
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import nflreadpy as nfl
import polars as pl

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"

# nombre -> (función, primera temporada, ¿acepta temporadas?, argumentos extra)
# Rangos verificados con scripts/auditar_datos.py el 2026-12-09.
LAST_SEASON = {"participation": 2025}
PER_SEASON = {"depth_charts"}
# El Elo necesita historia previa para "calentar" ratings: schedules siempre desde 1999 (archivo pequeño).
FULL_HISTORY = {"schedules"}  # formato cambió en 2025: se baja por temporada y se agrega `season`

DATASETS = {
    # Partidos y contexto
    "schedules":         (nfl.load_schedules,      1999, True, {}),  # resultados, spread, total, moneyline, clima, QBs, HC
    "officials":         (nfl.load_officials,      2015, True, {}),
    # Jugadas
    "pbp":               (nfl.load_pbp,            1999, True, {}),  # EPA, WP, CPOE, success, xpass por jugada
    "participation":     (nfl.load_participation,  2016, True, {}),  # personal en el campo (solo hasta 2025)
    "ftn_charting":      (nfl.load_ftn_charting,   2022, True, {}),  # play-action, RPO, blitz, presión
    # Jugadores
    "player_stats":      (nfl.load_player_stats,   1999, True, {}),  # stats semanales por jugador (props)
    "ngs_passing":       (nfl.load_nextgen_stats,  2016, True, {"stat_type": "passing"}),
    "ngs_receiving":     (nfl.load_nextgen_stats,  2016, True, {"stat_type": "receiving"}),
    "ngs_rushing":       (nfl.load_nextgen_stats,  2016, True, {"stat_type": "rushing"}),
    "pfr_pass":          (nfl.load_pfr_advstats,   2018, True, {"stat_type": "pass"}),
    "pfr_rush":          (nfl.load_pfr_advstats,   2018, True, {"stat_type": "rush"}),
    "pfr_rec":           (nfl.load_pfr_advstats,   2018, True, {"stat_type": "rec"}),
    "pfr_def":           (nfl.load_pfr_advstats,   2018, True, {"stat_type": "def"}),
    "snap_counts":       (nfl.load_snap_counts,    2013, True, {}),  # % de snaps: rol real del jugador
    # Plantilla y disponibilidad
    "rosters_weekly":    (nfl.load_rosters_weekly, 2002, True, {}),
    "depth_charts":      (nfl.load_depth_charts,   2001, True, {}),  # titular vs reemplazo
    "injuries":          (nfl.load_injuries,       2009, True, {}),  # reporte oficial de lesiones
    # Movimientos y proyección a futuro
    "trades":            (nfl.load_trades,         None, False, {}),
    "draft_picks":       (nfl.load_draft_picks,    1980, True, {}),  # prior para novatos
    "combine":           (nfl.load_combine,        2000, True, {}),
    "contracts":         (nfl.load_contracts,      None, False, {}),
    "players":           (nfl.load_players,        None, False, {}),  # tabla maestra: ids, posición, nacimiento
    "teams":             (nfl.load_teams,          None, False, {}),
}


HISTORY_START = 2010  # inicio del historial que usan los modelos


def readable(path: Path) -> bool:
    """¿El parquet está completo? (un archivo cortado no tiene el pie con el esquema)."""
    try:
        pl.read_parquet_schema(path)
        return True
    except Exception:
        return False


def full_range(name: str, until: int) -> list[int]:
    first = DATASETS[name][1] or HISTORY_START
    return list(range(max(first, HISTORY_START), until + 1))


def _atomic_write(df: pl.DataFrame, out: Path) -> None:
    """Escribe a un temporal y lo renombra: si algo interrumpe, el archivo anterior queda intacto.
    En Windows, OneDrive o un antivirus pueden bloquear el archivo un momento: se reintenta."""
    tmp = out.with_name(out.name + ".tmp")
    df.write_parquet(tmp)
    for i in range(10):
        try:
            os.replace(tmp, out)
            return
        except PermissionError:
            time.sleep(1 + i)
    raise PermissionError(f"No se pudo reemplazar {out.name} (¿OneDrive o un antivirus lo tiene bloqueado?)")


def download(name: str, seasons: list[int]) -> Path:
    fn, first, by_season, kw = DATASETS[name]
    out = RAW / f"{name}.parquet"
    if by_season and out.exists() and not readable(out):
        # archivo dañado (descarga interrumpida, sincronización de OneDrive...): se rehace completo
        print(f"  {name}.parquet está dañado: se vuelve a bajar completo")
        out.unlink()
        seasons = full_range(name, max(seasons))
    if by_season:
        if name in FULL_HISTORY:
            seasons = list(range(first, max(seasons) + 1))
        last = LAST_SEASON.get(name, 9999)
        valid = [s for s in seasons if (first is None or s >= first) and s <= last]
        if not valid:
            raise ValueError(f"{name}: sin datos para {seasons} (rango {first}-{last})")
        if name in PER_SEASON:
            df = _per_season(fn, valid, kw)
        else:
            try:
                df = fn(valid, **kw)
            except pl.exceptions.SchemaError:
                # nflreadpy falla al unir temporadas con zonas horarias distintas
                # ("UTC" vs "Etc/UTC"): se baja una por una y se normaliza a UTC.
                df = _per_season(fn, valid, kw)
    else:
        df = fn(**kw)
    RAW.mkdir(parents=True, exist_ok=True)
    # Actualización parcial: solo se reemplazan las temporadas descargadas,
    # el resto del historial se conserva (antes se sobrescribía todo el archivo).
    if by_season and out.exists() and "season" in df.columns:
        old = pl.read_parquet(out)
        if "season" in old.columns:
            new_seasons = df["season"].cast(pl.Int64).unique().to_list()
            old = old.filter(~pl.col("season").cast(pl.Int64).is_in(new_seasons))
            df = pl.concat([_utc(old), _utc(df)], how="diagonal_relaxed")
    _atomic_write(df, out)
    return out


def _per_season(fn, seasons: list[int], kw: dict) -> pl.DataFrame:
    parts = []
    for s in seasons:
        d = _utc(fn([s], **kw))
        if "season" not in d.columns:
            d = d.with_columns(pl.lit(s, dtype=pl.Int32).alias("season"))
        parts.append(d)
    return pl.concat(parts, how="diagonal_relaxed")


def _utc(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col(c).dt.convert_time_zone("UTC")
        for c, t in df.schema.items()
        if isinstance(t, pl.Datetime) and t.time_zone is not None
    )


def _parse_seasons(text: str) -> list[int]:
    if "-" in text:
        a, b = map(int, text.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in text.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=f"2010-{nfl.get_current_season()}")
    p.add_argument("--only", nargs="*", default=list(DATASETS))
    args = p.parse_args()
    seasons = _parse_seasons(args.seasons)
    failed = []
    for name in args.only:
        try:
            path = download(name, seasons)
            print(f"ok     {name:16s} -> {path.name}")
        except Exception as e:  # sigue con el resto y reporta al final
            failed.append(name)
            print(f"ERROR  {name:16s} {type(e).__name__}: {str(e)[:80]}")
    if failed:
        raise SystemExit(f"Fallaron: {', '.join(failed)}")
