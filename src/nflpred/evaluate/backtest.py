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
from nflpred.players import qb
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
    from nflpred import qb_titular   # H19: QB real en partidos sin jugar (el historial no cambia)
    return metrics.market_prob_home(qb_titular.corregir(pl.read_parquet(RAW / "schedules.parquet")))


def with_qb_adjustment(sched: pl.DataFrame, qp: qb.QBParams) -> pl.DataFrame:
    """Agrega `adj_home_pts` (ajuste por QB, en puntos) a cada partido."""
    adj = qb.adjustments(sched, qb.qb_games(), qp).rename({"qb_adj_home_pts": "adj_home_pts"})
    return sched.join(adj, on="game_id", how="left")


def evaluate(sched: pl.DataFrame, p: elo.EloParams, qp: qb.QBParams | None = None) -> pl.DataFrame:
    g = with_qb_adjustment(sched, qp) if qp is not None else sched
    preds, _ = elo.run(g, p)
    return g.join(preds, on="game_id")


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


def report(sched: pl.DataFrame, p: elo.EloParams, qp: qb.QBParams | None = None) -> dict:
    df = evaluate(sched, p, qp)
    return {name: metrics.summary(df.filter(w), "elo_prob_home", "elo_spread_home")
            for name, w in WINDOWS.items()}


def save_params(p: elo.EloParams, path: Path = ROOT / "config" / "elo_params.json") -> None:
    path.write_text(json.dumps(p.to_dict(), indent=2))


def load_params(path: Path = ROOT / "config" / "elo_params.json") -> elo.EloParams:
    return elo.EloParams(**json.loads(path.read_text()))


# --- Elo + ajuste por QB -------------------------------------------------------
# Elegidos con log loss de 2010-2024 (búsqueda en 3 rondas; superficie plana cerca del óptimo).
QB_ELO_PARAMS = {"k": 17, "home": 40, "regress": 0.4, "rest": 4.0}
QB_PARAMS = {"prior": -0.10, "m": 300, "decay": 0.98, "team_mem": 0.97, "c": 0.75}


def build_qb_model(sched: pl.DataFrame) -> tuple[elo.EloParams, qb.QBParams]:
    qp = qb.QBParams(**QB_PARAMS)
    p = elo.EloParams(**QB_ELO_PARAMS)
    p.elo_per_point = fit_elo_per_point(evaluate(sched, p, qp))
    return p, qp


def save_qb_model(p: elo.EloParams, qp: qb.QBParams, path: Path = ROOT / "config" / "elo_qb_params.json") -> None:
    path.write_text(json.dumps({"elo": p.to_dict(), "qb": qp.to_dict()}, indent=2))


def load_qb_model(path: Path = ROOT / "config" / "elo_qb_params.json") -> tuple[elo.EloParams, qb.QBParams]:
    d = json.loads(path.read_text())
    return elo.EloParams(**d["elo"]), qb.QBParams(**d["qb"])
