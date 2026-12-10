"""Métricas de evaluación. Todo se compara contra el mercado (moneyline sin comisión)."""
from __future__ import annotations

import numpy as np
import polars as pl


def implied_prob(ml: pl.Expr) -> pl.Expr:
    """Momio americano -> probabilidad implícita (con comisión)."""
    return pl.when(ml < 0).then(-ml / (-ml + 100)).otherwise(100 / (ml + 100))


def market_prob_home(df: pl.DataFrame) -> pl.DataFrame:
    """Probabilidad del mercado para el local, quitando la comisión (normalizando a 1)."""
    ph, pa = implied_prob(pl.col("home_moneyline")), implied_prob(pl.col("away_moneyline"))
    return df.with_columns((ph / (ph + pa)).alias("mkt_prob_home"))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p > 0.5) == (y == 1)))


def ats(model_spread: np.ndarray, line: np.ndarray, result: np.ndarray) -> tuple[float, int]:
    """% de aciertos contra el spread. Se elige local si el modelo lo ve mejor que la línea.
    Se excluyen pushes y partidos donde modelo y línea coinciden. Umbral rentable: 52.4%."""
    pick_home = model_spread > line
    covered_home = result > line
    valid = (model_spread != line) & (result != line)
    hits = (pick_home == covered_home)[valid]
    return float(hits.mean()) if hits.size else float("nan"), int(valid.sum())


def summary(df: pl.DataFrame, prob_col: str, spread_col: str | None = None) -> dict:
    """Resumen de un conjunto de partidos ya jugados (sin empates)."""
    d = df.filter(pl.col("result").is_not_null() & (pl.col("result") != 0))
    y = (d["result"].to_numpy() > 0).astype(float)
    p = d[prob_col].to_numpy()
    out = {
        "partidos": d.height,
        "log_loss": log_loss(p, y),
        "brier": brier(p, y),
        "aciertos": accuracy(p, y),
    }
    if "mkt_prob_home" in d.columns:
        m = d.filter(pl.col("mkt_prob_home").is_not_null())
        ym = (m["result"].to_numpy() > 0).astype(float)
        out["mkt_log_loss"] = log_loss(m["mkt_prob_home"].to_numpy(), ym)
        out["mkt_brier"] = brier(m["mkt_prob_home"].to_numpy(), ym)
        out["mkt_aciertos"] = accuracy(m["mkt_prob_home"].to_numpy(), ym)
    if spread_col is not None:
        s = df.filter(pl.col("result").is_not_null() & pl.col("spread_line").is_not_null())
        out["ats"], out["ats_n"] = ats(s[spread_col].to_numpy(), s["spread_line"].to_numpy(), s["result"].to_numpy())
    return out


def calibration_table(df: pl.DataFrame, prob_col: str, bins: int = 10) -> pl.DataFrame:
    """Probabilidad predicha vs frecuencia real por deciles."""
    d = df.filter(pl.col("result").is_not_null() & (pl.col("result") != 0))
    return (
        d.with_columns(
            (pl.col(prob_col) * bins).floor().clip(0, bins - 1).alias("bin"),
            (pl.col("result") > 0).cast(pl.Float64).alias("y"),
        )
        .group_by("bin")
        .agg(pl.len().alias("n"), pl.col(prob_col).mean().alias("predicha"), pl.col("y").mean().alias("real"))
        .sort("bin")
    )
