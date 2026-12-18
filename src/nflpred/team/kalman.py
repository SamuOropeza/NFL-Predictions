"""Rating de equipos por eficiencia con Filtro de Kalman.

Idea (modelo de espacio de estados, como Glickman y Stern):
  Cada equipo tiene dos fuerzas ocultas, en EPA por jugada:
      o = qué tan buena es su ofensiva      d = qué tan buena es su defensa (+ = mejor)
  Cada partido da DOS mediciones con ruido:
      EPA/jugada de la ofensiva local  = μ + h + o_local  − d_visita + ruido
      EPA/jugada de la ofensiva visita = μ − h + o_visita − d_local  + ruido
  Entre partidos las fuerzas caminan al azar (cambian poco a poco); entre temporadas
  regresan una fracción hacia 0 y su incertidumbre crece (cambian las plantillas).

  El filtro mantiene la media y la covarianza COMPLETA del estado (64 dimensiones):
  si DET le gana a GB, eso también ajusta lo que creemos de los rivales de GB.

Opcional (`qb_sep`): la ofensiva se mide SIN el QB, restando su aporte (valor del QB
de ese partido × proporción de jugadas de pase). Al predecir se suma el QB de hoy.
Así "QB" y "resto del equipo" quedan separados.

Todo es walk-forward: la predicción de cada partido usa solo partidos anteriores.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import polars as pl

from nflpred.teams import normalize

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"


@dataclass
class KalmanParams:
    q: float = 0.0004         # varianza del paso aleatorio por partido jugado (EPA/jugada)²
    q_season: float = 0.003   # varianza extra al empezar temporada
    regress: float = 0.3      # fracción que regresa a 0 entre temporadas
    r: float = 0.017          # varianza de la medición de un partido (EPA/jugada)²
    p0: float = 0.01          # varianza inicial
    home: float = 0.01        # ventaja de local en EPA/jugada (ofensiva local)
    qb_sep: bool = False      # medir la ofensiva sin el QB
    qb_weight: float = 0.6    # proporción de jugadas que dependen del QB (dropbacks)

    def to_dict(self) -> dict:
        return asdict(self)


def team_game_epa() -> pl.DataFrame:
    """EPA por jugada de cada ofensiva en cada partido (jugadas de pase y carrera)."""
    p = pl.read_parquet(RAW / "pbp.parquet", columns=["game_id", "posteam", "epa", "pass", "rush"])
    return (p.filter(((pl.col("pass") == 1) | (pl.col("rush") == 1)) & pl.col("epa").is_not_null())
            .group_by("game_id", "posteam").agg(pl.col("epa").mean().alias("epa"), pl.len().alias("plays")))


def run(sched: pl.DataFrame, epa: pl.DataFrame, p: KalmanParams = KalmanParams(),
        qb_vals: pl.DataFrame | None = None) -> pl.DataFrame:
    """Recorre los partidos en orden. Devuelve, por partido, la diferencia esperada de
    eficiencia ANTES del partido (perspectiva local) y su incertidumbre.

    `qb_vals` (si qb_sep): game_id, qb_val_home, qb_val_away (valor del QB de ese partido,
    previo al partido) — sale de players.qb.adjustments.
    """
    g = normalize(sched).sort(["season", "gameday", "gametime", "game_id"])
    obs = {(gid, t): e for gid, t, e in epa.select("game_id", "posteam", "epa").iter_rows()}
    mu_lg = float(epa["epa"].mean())
    qbv = {}
    if p.qb_sep and qb_vals is not None:
        qbv = {gid: (h, a) for gid, h, a in qb_vals.select("game_id", "qb_val_home", "qb_val_away").iter_rows()}
        qb_mean = float(np.nanmean([v for pair in qbv.values() for v in pair]))

    teams = sorted(set(g["home_team"].to_list()) | set(g["away_team"].to_list()))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    x = np.zeros(2 * n)                 # [o_0..o_n-1, d_0..d_n-1]
    P = np.eye(2 * n) * p.p0
    season = None
    rows = []
    for gid, ssn, home, away in g.select("game_id", "season", "home_team", "away_team").iter_rows():
        if ssn != season:
            if season is not None:
                x *= (1 - p.regress)
                P = P * (1 - p.regress) ** 2 + np.eye(2 * n) * p.q_season
            season = ssn
        ih, ia = idx[home], idx[away]
        oh, oa, dh, da = ih, ia, n + ih, n + ia
        # ruido de proceso para los dos equipos que juegan
        for k in (oh, oa, dh, da):
            P[k, k] += p.q
        # matriz de observación: [of. local, of. visita]
        H = np.zeros((2, 2 * n))
        H[0, oh], H[0, da] = 1.0, -1.0
        H[1, oa], H[1, dh] = 1.0, -1.0
        pred = H @ x + np.array([mu_lg + p.home, mu_lg - p.home])
        S = H @ P @ H.T + np.eye(2) * p.r
        qh, qa = qbv.get(gid, (None, None)) if p.qb_sep else (None, None)
        qadj = np.array([0.0 if qh is None else p.qb_weight * (qh - qb_mean),
                         0.0 if qa is None else p.qb_weight * (qa - qb_mean)])
        # diferencia esperada de eficiencia (local − visita), incluyendo QB de hoy si aplica
        diff = (pred[0] + qadj[0]) - (pred[1] + qadj[1])
        var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
        rows.append({"game_id": gid, "k_diff": diff, "k_var": var,
                     "k_off_home": x[oh], "k_def_home": x[dh], "k_off_away": x[oa], "k_def_away": x[da]})
        y = (obs.get((gid, home)), obs.get((gid, away)))
        if y[0] is None or y[1] is None:
            continue                     # partido futuro o sin play-by-play
        z = np.array(y) - qadj - pred    # innovación (ofensiva sin QB si qb_sep)
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ z
        P = P - K @ H @ P
    return pl.DataFrame(rows)


# Parámetros elegidos con 2011-2024 (correlación con el margen; meseta plana cerca del óptimo).
PARAMS = KalmanParams(q=0.0001, q_season=0.0005, regress=0.5, qb_sep=True, qb_weight=0.5)
TRAIN = (2011, 2024)


def _logit_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(30):
        pr = 1 / (1 + np.exp(-X @ w))
        W = pr * (1 - pr)
        w += np.linalg.solve((X * W[:, None]).T @ X + 1e-8 * np.eye(len(w)), X.T @ (y - pr))
    return w


def backtest_frame(sched: pl.DataFrame) -> pl.DataFrame:
    """Elo+QB y Kalman walk-forward para todo `sched` (partidos sin resultado: solo predicción)."""
    from nflpred.evaluate import backtest as bt
    from nflpred.players import qb

    p, qp = bt.load_qb_model()
    ev = bt.evaluate(sched, p, qp)
    qv = qb.adjustments(sched, qb.qb_games(), qp).select("game_id", "qb_val_home", "qb_val_away")
    k = run(sched.filter(pl.col("season") >= 2010), team_game_epa(), PARAMS, qv)
    return ev.join(k, on="game_id")


def fit_maps(df: pl.DataFrame) -> dict:
    """Con 2011-2024: dif. de EPA → puntos; P(local) del Kalman; P(local) combinada (Elo+QB + Kalman)."""
    tr = df.filter(pl.col("season").is_between(*TRAIN) & pl.col("result").is_not_null() & (pl.col("result") != 0))
    y = (tr["result"].to_numpy() > 0).astype(float)
    one = np.ones(tr.height)
    b = np.linalg.lstsq(np.column_stack([one, tr["k_diff"].to_numpy()]), tr["result"].to_numpy().astype(float), rcond=None)[0]
    km = b[0] + b[1] * tr["k_diff"].to_numpy()
    w_k = _logit_fit(np.column_stack([one, km]), y)
    w_c = _logit_fit(np.column_stack([one, tr["elo_spread_home"].to_numpy(), km]), y)
    lin = np.linalg.lstsq(np.column_stack([one, tr["elo_spread_home"].to_numpy(), km]),
                          tr["result"].to_numpy().astype(float), rcond=None)[0]
    return {"margin": b, "logit_k": w_k, "logit_c": w_c, "lin_c": lin}


def apply_maps(df: pl.DataFrame, m: dict) -> pl.DataFrame:
    km = m["margin"][0] + m["margin"][1] * df["k_diff"].to_numpy()
    es = df["elo_spread_home"].to_numpy()
    one = np.ones(df.height)
    pk = 1 / (1 + np.exp(-np.column_stack([one, km]) @ m["logit_k"]))
    pc = 1 / (1 + np.exp(-np.column_stack([one, es, km]) @ m["logit_c"]))
    sc = np.column_stack([one, es, km]) @ m["lin_c"]
    return df.with_columns(pl.Series("kalman_spread_home", km), pl.Series("kalman_prob_home", pk),
                           pl.Series("comb_spread_home", sc), pl.Series("comb_prob_home", pc))


def predict_week(season: int, week: int) -> dict[str, pl.DataFrame]:
    """Predicciones de la semana: 'kalman' (segunda opinión) y 'combinado' (Elo+QB + Kalman).
    Mismo formato que los archivos de Elo para que la evaluación en vivo sea la misma."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from nflpred.evaluate import backtest as bt

    et = ZoneInfo("America/New_York")
    sched = bt.load_schedules()
    hist = sched.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") < week)))
    target = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    games = pl.concat([hist, target.with_columns(pl.lit(None).cast(pl.Float64).alias("result"))], how="diagonal_relaxed")
    df = backtest_frame(games)
    df = apply_maps(df, fit_maps(df))
    wk = df.filter((pl.col("season") == season) & (pl.col("week") == week))
    now = datetime.now(et)
    out = {}
    for name, pc, sc in (("kalman", "kalman_prob_home", "kalman_spread_home"), ("combinado", "comb_prob_home", "comb_spread_home")):
        out[name] = (wk.with_columns(
            pl.concat_str([pl.col("gameday"), pl.lit("T"), pl.col("gametime")]).alias("kickoff_et"),
            pl.col(pc).alias("elo_prob_home"), pl.col(sc).alias("elo_spread_home_m"),
        ).with_columns(
            pl.when(pl.col("elo_spread_home_m") > pl.col("spread_line")).then(pl.col("home_team"))
              .otherwise(pl.col("away_team")).alias("pick_ats"),
            pl.col("kickoff_et").map_elements(lambda k: datetime.fromisoformat(k).replace(tzinfo=et) > now,
                                              return_dtype=pl.Boolean).alias("antes_del_kickoff"),
            pl.lit(now.isoformat(timespec="seconds")).alias("generado_et"),
        ).select(
            "game_id", "kickoff_et", "away_team", "home_team", "away_qb_name", "home_qb_name",
            pl.col("elo_prob_home").round(4), pl.col("elo_spread_home_m").round(2).alias("elo_spread_home"),
            pl.col("spread_line").alias("mercado_spread_home"), pl.col("mkt_prob_home").round(4).alias("mercado_prob_home"),
            pl.col("elo_spread_home").round(2).alias("eloqb_spread_home"),
            pl.col("kalman_spread_home").round(2), pl.col("k_off_home").round(4), pl.col("k_def_home").round(4),
            pl.col("k_off_away").round(4), pl.col("k_def_away").round(4),
            "pick_ats", "antes_del_kickoff", "generado_et").sort("kickoff_et"))
    return out


def current_ratings(season: int) -> pl.DataFrame:
    """Fuerza ofensiva y defensiva actual de cada equipo (EPA/jugada, sin QB; + = mejor)."""
    from nflpred.evaluate import backtest as bt
    sched = bt.load_schedules()
    played = sched.filter(pl.col("result").is_not_null() & (pl.col("season") <= season))
    df = backtest_frame(played)
    last = normalize(played).sort(["season", "gameday", "gametime", "game_id"])
    rows = {}
    for gid, h, a in last.select("game_id", "home_team", "away_team").iter_rows():
        rows[h] = gid, "home"
        rows[a] = gid, "away"
    # estado DESPUÉS del último partido: se aproxima con el estado previo al último partido + su efecto;
    # para simplicidad se reporta el estado previo al último partido de cada equipo
    d = df.select("game_id", "k_off_home", "k_def_home", "k_off_away", "k_def_away")
    out = []
    for team, (gid, side) in rows.items():
        r = d.filter(pl.col("game_id") == gid).row(0, named=True)
        out.append({"equipo": team, "ofensiva": r[f"k_off_{side}"], "defensiva": r[f"k_def_{side}"]})
    return (pl.DataFrame(out).with_columns((pl.col("ofensiva") + pl.col("defensiva")).alias("neto"))
            .sort("neto", descending=True).with_row_index("rank", offset=1)
            .with_columns(pl.col("ofensiva", "defensiva", "neto").round(3)))
