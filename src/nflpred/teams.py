"""Abreviaturas de equipos.

nflverse usa abreviaturas ACTUALES en play-by-play y player_stats (LA, LAC, LV) incluso para
2010-2019, pero el calendario (schedules) usa las HISTÓRICAS (STL, SD, OAK). Todo módulo que
una el calendario con play-by-play o player_stats debe normalizar primero.
"""
from __future__ import annotations

import polars as pl

FRANCHISE = {"STL": "LA", "SD": "LAC", "OAK": "LV"}


def normalize(df: pl.DataFrame, cols: tuple[str, ...] = ("home_team", "away_team")) -> pl.DataFrame:
    present = [c for c in cols if c in df.columns]
    return df.with_columns(pl.col(c).replace(FRANCHISE) for c in present)
