"""Backtest walk-forward del Elo y calibración de parámetros.

El Elo es walk-forward por construcción: cada predicción usa solo partidos anteriores.
Los parámetros se eligen SOLO con la ventana de entrenamiento; validación y prueba
se reportan después, sin volver a tocar nada.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from nflpred.evaluate import metrics
from nflpred.team import elo

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"

WINDOWS = {
    "entrenamiento": (pl.col("season").is_between(2010, 2024)),
    "validacion": (pl.col("season") == 2025),
    "prueba": ((pl.col("season") == 2026) & (pl.col("week") <= 13)),
}

GRID = {
    "k": [12, 16, 20, 24, 28],
    "home": [20, 30, 40, 50, 60],
    "regress": [0.2, 0.3, 0.4, 0.5],
    "rest": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
}


def load_schedules() -> pl.DataFrame:
    return metrics.market_prob_home(pl.read_parquet(RAW / "schedules.parquet"))


def evaluate(sched: pl.DataFrame, p: elo.EloParams) -> pl.DataFrame:
    preds, _ = elo.run(sched, p)
    return sched.join(preds, on="game_id")


def _train_logloss(sched: pl.DataFrame, p: elo.EloParams) -> float:
    d = evaluate(sched, p).filter(WINDOWS["entrenamiento"] & (pl.col("result") != 0))
    y = (d["result"].to_numpy() > 0).astype(float)
    return metrics.log_loss(d["elo_prob_home"].to_numpy(), y)


def fit_elo_per_point(df: pl.DataFrame) -> float:
    """Pendiente de mínimos cuadrados (sin intercepto) de margen real vs diferencia Elo."""
    d = df.filter(WINDOWS["entrenamiento"] & pl.col("result").is_not_null())
    x, y = d["elo_diff"].to_numpy(), d["result"].to_numpy()
    return float((x @ x) / (x @ y))


def tune(sched: pl.DataFrame) -> tuple[elo.EloParams, pl.DataFrame]:
    rows = []
    for k, home, regress, rest in itertools.product(*GRID.values()):
        p = elo.EloParams(k=k, home=home, regress=regress, rest=rest)
        rows.append({"k": k, "home": home, "regress": regress, "rest": rest,
                     "log_loss": _train_logloss(sched, p)})
    grid = pl.DataFrame(rows).sort("log_loss")
    best = grid.row(0, named=True)
    p = elo.EloParams(k=best["k"], home=best["home"], regress=best["regress"], rest=best["rest"])
    p.elo_per_point = fit_elo_per_point(evaluate(sched, p))
    return p, grid


def report(sched: pl.DataFrame, p: elo.EloParams) -> dict:
    df = evaluate(sched, p)
    return {name: metrics.summary(df.filter(w), "elo_prob_home", "elo_spread_home")
            for name, w in WINDOWS.items()}


def save_params(p: elo.EloParams, path: Path = ROOT / "config" / "elo_params.json") -> None:
    path.write_text(json.dumps(p.to_dict(), indent=2))


def load_params(path: Path = ROOT / "config" / "elo_params.json") -> elo.EloParams:
    return elo.EloParams(**json.loads(path.read_text()))
