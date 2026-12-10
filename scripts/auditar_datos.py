"""Auditoría de fuentes nflverse: confirma la primera temporada disponible y qué tan
al día está la temporada actual (última semana con datos).

    python scripts/auditar_datos.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nflreadpy as nfl
import polars as pl

from nflpred.ingest.nflverse import DATASETS, LAST_SEASON

CUR = nfl.get_current_season()


def last_week(df: pl.DataFrame) -> str:
    for col in ("week", "game_week"):
        if col in df.columns:
            return str(df[col].max())
    return "-"


print(f"Temporada actual: {CUR}, semana {nfl.get_current_week()}\n")
print(f"{'dataset':16s} {'1a temp':>8s} {'filas ' + str(CUR):>12s} {'últ. sem':>9s} {'cols':>5s}  estado")
for name, (fn, first, by_season, kw) in DATASETS.items():
    try:
        if by_season:
            cur = fn([min(CUR, LAST_SEASON.get(name, CUR))], **kw)
            ok_first = "?"
            if first is not None:
                try:
                    ok_first = str(first) if fn([first], **kw).height > 0 else f"!{first}"
                except Exception:
                    ok_first = f"!{first}"
            print(f"{name:16s} {ok_first:>8s} {cur.height:>12d} {last_week(cur):>9s} {cur.width:>5d}  ok")
        else:
            df = fn(**kw)
            print(f"{name:16s} {'-':>8s} {df.height:>12d} {'-':>9s} {df.width:>5d}  ok (tabla completa)")
    except Exception as e:
        print(f"{name:16s} {'':>8s} {'':>12s} {'':>9s} {'':>5s}  ERROR: {type(e).__name__}: {str(e)[:60]}")
