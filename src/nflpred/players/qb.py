"""Valor de QB y ajuste por cambio de titular.

Idea:
  1. Cada QB tiene un valor = EPA por dropback, promediado con más peso en lo
     reciente y "encogido" hacia un nivel de reemplazo cuando tiene pocas jugadas
     (un novato con 30 jugadas buenas no es un QB élite todavía).
  2. Cada equipo tiene un "QB habitual" = promedio reciente del valor de sus titulares.
     El Elo del equipo ya absorbió ese nivel.
  3. Ajuste del partido = c · dropbacks_por_partido · (valor del titular de hoy − QB habitual).
     Si juega el titular de siempre, el ajuste ≈ 0; si entra un suplente, el ajuste es negativo.

Todo es walk-forward: el valor antes de cada partido usa solo jugadas anteriores.

    v_q = (S_q + m·prior) / (N_q + m)
    después del partido:  S_q ← λ·S_q + Σ EPA,   N_q ← λ·N_q + #dropbacks
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import polars as pl

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
DROPBACKS_PER_GAME = 37.0  # promedio aproximado por equipo; c se calibra encima


@dataclass
class QBParams:
    prior: float = -0.10   # EPA/dropback de un QB de reemplazo
    m: float = 200.0       # cuántas jugadas "pesa" el prior
    decay: float = 0.97    # λ por partido jugado por ese QB
    team_mem: float = 0.8  # memoria del "QB habitual" del equipo, por partido
    c: float = 1.0         # escala del ajuste (0 = sin ajuste)

    def to_dict(self) -> dict:
        return asdict(self)


def qb_games(pbp: pl.DataFrame | None = None) -> pl.DataFrame:
    """EPA y dropbacks por QB y partido."""
    if pbp is None:
        pbp = pl.read_parquet(RAW / "pbp.parquet",
                              columns=["game_id", "passer_id", "qb_dropback", "qb_epa"])
    return (
        pbp.filter((pl.col("qb_dropback") == 1) & pl.col("passer_id").is_not_null() & pl.col("qb_epa").is_not_null())
        .group_by("game_id", "passer_id")
        .agg(pl.col("qb_epa").sum().alias("epa"), pl.len().alias("n"))
    )


def adjustments(sched: pl.DataFrame, qg: pl.DataFrame, p: QBParams) -> pl.DataFrame:
    """Ajuste en puntos (perspectiva local) para cada partido, con info previa al partido."""
    by_game: dict[str, list[tuple[str, float, int]]] = {}
    for gid, qid, epa, n in qg.iter_rows():
        by_game.setdefault(gid, []).append((qid, epa, n))

    S: dict[str, float] = {}
    N: dict[str, float] = {}
    team_base: dict[str, float] = {}

    def value(q: str | None) -> float:
        if q is None:
            return p.prior
        return (S.get(q, 0.0) + p.m * p.prior) / (N.get(q, 0.0) + p.m)

    rows = []
    g = sched.sort(["season", "gameday", "gametime", "game_id"])
    for r in g.select("game_id", "home_team", "away_team", "home_qb_id", "away_qb_id").iter_rows(named=True):
        vh, va = value(r["home_qb_id"]), value(r["away_qb_id"])
        bh = team_base.get(r["home_team"], vh)
        ba = team_base.get(r["away_team"], va)
        adj_h = p.c * DROPBACKS_PER_GAME * (vh - bh)
        adj_a = p.c * DROPBACKS_PER_GAME * (va - ba)
        rows.append({"game_id": r["game_id"], "qb_val_home": vh, "qb_val_away": va,
                     "qb_adj_home_pts": adj_h - adj_a})

        plays = by_game.get(r["game_id"])
        if plays is None:      # partido futuro o sin play-by-play: no se actualiza nada
            continue
        for q, epa, n in plays:
            S[q] = p.decay * S.get(q, 0.0) + epa
            N[q] = p.decay * N.get(q, 0.0) + n
        # el QB habitual se mueve hacia el valor del titular que jugó
        team_base[r["home_team"]] = p.team_mem * bh + (1 - p.team_mem) * vh
        team_base[r["away_team"]] = p.team_mem * ba + (1 - p.team_mem) * va

    return pl.DataFrame(rows)


def current_values(sched: pl.DataFrame, qg: pl.DataFrame, p: QBParams) -> pl.DataFrame:
    """Valor actual de cada QB (para inspección)."""
    S: dict[str, float] = {}
    N: dict[str, float] = {}
    order = sched.sort(["season", "gameday", "gametime", "game_id"])["game_id"].to_list()
    rank = {g: i for i, g in enumerate(order)}
    for gid, q, epa, n in qg.sort(pl.col("game_id").replace_strict(rank, default=None)).iter_rows():
        S[q] = p.decay * S.get(q, 0.0) + epa
        N[q] = p.decay * N.get(q, 0.0) + n
    return pl.DataFrame({
        "qb_id": list(S),
        "valor": [(S[q] + p.m * p.prior) / (N[q] + p.m) for q in S],
        "jugadas_efectivas": [N[q] for q in S],
    })
