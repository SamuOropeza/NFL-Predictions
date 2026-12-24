"""Simulación Monte Carlo del resto de la temporada y los playoffs.

Idea:
  1. Para cada partido que falta, el spread del modelo Elo+QB (calidad de equipos + localía +
     descanso + QB de ese partido). El margen real se sortea ~ Normal(spread, 13.5).
  2. "Simulación caliente": después de cada partido simulado se actualiza el Elo con la misma
     fórmula del modelo; quien gana en la semana 16 llega un poco más fuerte a la 17.
  3. Con la tabla final de cada simulación: campeones de división, comodines y siembras
     (formato NFL: 7 por conferencia; el 1 descansa en comodines).
  4. Playoffs: cada partido con el Elo final de esa simulación (local = mejor siembra,
     Super Bowl neutral, diferencias × 1.2 como en el modelo).
  Repetido N veces → probabilidades de playoffs, división, siembra 1, conferencia y Super Bowl.

Desempates SIMPLIFICADOS (las reglas de la NFL tienen 12 pasos): % de victorias →
enfrentamiento directo (solo empates de 2) → % en la división (si son de la misma) →
% en la conferencia → sorteo. Suficiente para probabilidades; puede fallar en casos raros.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nflpred.evaluate import backtest as bt
from nflpred.players import qb
from nflpred.team import elo
from nflpred.teams import normalize

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
SIGMA = 13.5


def _fill_future_qbs(s: pl.DataFrame, season: int) -> pl.DataFrame:
    """Partidos futuros sin QB titular definido: se asume el titular más reciente del equipo."""
    cur = s.filter((pl.col("season") == season) & pl.col("result").is_not_null()).sort("week")
    last = {}
    for h, a, hq, aq in cur.select("home_team", "away_team", "home_qb_id", "away_qb_id").iter_rows():
        if hq:
            last[h] = hq
        if aq:
            last[a] = aq
    known = s.filter((pl.col("season") == season) & pl.col("result").is_null()).sort("week")
    for h, a, hq, aq in known.select("home_team", "away_team", "home_qb_id", "away_qb_id").iter_rows():
        if hq:
            last[h] = hq
        if aq:
            last[a] = aq
    return s.with_columns(
        pl.when(pl.col("home_qb_id").is_null() & (pl.col("season") == season))
          .then(pl.col("home_team").replace_strict(last, default=None)).otherwise(pl.col("home_qb_id")).alias("home_qb_id"),
        pl.when(pl.col("away_qb_id").is_null() & (pl.col("season") == season))
          .then(pl.col("away_team").replace_strict(last, default=None)).otherwise(pl.col("away_qb_id")).alias("away_qb_id"),
    )


def _setup(season: int):
    sched = bt.load_schedules()
    s = _fill_future_qbs(sched, season)
    p, qp = bt.load_qb_model()
    adj = qb.adjustments(s, qb.qb_games(), qp).select("game_id", pl.col("qb_adj_home_pts").alias("adj_home_pts"))
    g = s.join(adj, on="game_id", how="left")
    _, ratings = elo.run(g.filter(pl.col("result").is_not_null() | (pl.col("season") < season)), p)
    # ratings incluye nombres viejos (STL, SD, OAK) de temporadas pasadas: no importan aquí
    rem = normalize(g.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & pl.col("result").is_null()))
    done = normalize(g.filter((pl.col("season") == season) & (pl.col("game_type") == "REG") & pl.col("result").is_not_null()))
    teams = (pl.read_parquet(RAW / "teams.parquet").select("team_abbr", "team_conf", "team_division")
             .filter(pl.col("team_abbr").is_in(done["home_team"].unique().to_list() + done["away_team"].unique().to_list())))
    return p, ratings, rem.sort("week", "gameday", "gametime"), done, teams


def simulate(season: int = 2026, n: int = 10000, seed: int = 7) -> tuple[pl.DataFrame, dict]:
    p, ratings, rem, done, teams_df = _setup(season)
    rng = np.random.default_rng(seed)
    teams = teams_df["team_abbr"].to_list()
    T = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    conf = dict(zip(teams_df["team_abbr"], teams_df["team_conf"]))
    div = dict(zip(teams_df["team_abbr"], teams_df["team_division"]))

    # --- resultados ya jugados: W, L, T, división, conferencia, enfrentamientos
    W = np.zeros((n, T)); L = np.zeros((n, T)); Tie = np.zeros((n, T))
    DW = np.zeros((n, T)); DG = np.zeros((n, T)); CW = np.zeros((n, T)); CG = np.zeros((n, T))
    H2H = np.zeros((n, T, T))  # puntos (1 = victoria, 0.5 = empate) de i contra j

    def record(hi, ai, hw, tie):
        """hw, tie: arreglos (n,) booleanos o escalares."""
        hw = np.broadcast_to(np.asarray(hw, dtype=float), (n,))
        tie = np.broadcast_to(np.asarray(tie, dtype=float), (n,))
        aw = 1 - hw - tie
        W[:, hi] += hw; W[:, ai] += aw; L[:, hi] += aw; L[:, ai] += hw; Tie[:, hi] += tie; Tie[:, ai] += tie
        H2H[:, hi, ai] += hw + 0.5 * tie; H2H[:, ai, hi] += aw + 0.5 * tie
        h, a = teams[hi], teams[ai]
        if conf[h] == conf[a]:
            CW[:, hi] += hw + 0.5 * tie; CW[:, ai] += aw + 0.5 * tie; CG[:, hi] += 1; CG[:, ai] += 1
        if div[h] == div[a]:
            DW[:, hi] += hw + 0.5 * tie; DW[:, ai] += aw + 0.5 * tie; DG[:, hi] += 1; DG[:, ai] += 1

    for h, a, r in done.select("home_team", "away_team", "result").iter_rows():
        record(ix[h], ix[a], float(r > 0), float(r == 0))
    actual_w = {t: (W[0, ix[t]], L[0, ix[t]], Tie[0, ix[t]]) for t in teams}

    # --- partidos que faltan (simulación caliente)
    E = np.tile(np.array([ratings.get(t, p.mean) for t in teams]), (n, 1))
    for h, a, loc, hr, ar, adjp in rem.select("home_team", "away_team", "location", "home_rest", "away_rest",
                                              "adj_home_pts").iter_rows():
        hi, ai = ix[h], ix[a]
        hfa = 0.0 if loc == "Neutral" else p.home
        rest = p.rest * max(-7, min(7, (hr or 7) - (ar or 7)))
        diff = E[:, hi] - E[:, ai] + hfa + rest + (adjp or 0.0) * p.elo_per_point
        margin = np.round(rng.normal(diff / p.elo_per_point, SIGMA))
        hw, tie = margin > 0, margin == 0
        record(hi, ai, hw, tie)
        prob = 1 / (1 + 10 ** (-diff / 400))
        outcome = np.where(hw, 1.0, np.where(tie, 0.5, 0.0))
        winner_diff = np.where(margin >= 0, diff, -diff)
        mult = np.where(margin == 0, 1.0, np.log(np.abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2))
        shift = p.k * mult * (outcome - prob)
        E[:, hi] += shift; E[:, ai] -= shift

    G = W + L + Tie
    pct = (W + 0.5 * Tie) / np.maximum(G, 1)
    dpct = DW / np.maximum(DG, 1); cpct = CW / np.maximum(CG, 1)
    noise = rng.random((n, T))

    # --- siembras y playoffs, simulación por simulación
    conferences = {c: [ix[t] for t in teams if conf[t] == c] for c in ("AFC", "NFC")}
    divisions = {}
    for t in teams:
        divisions.setdefault(div[t], []).append(ix[t])
    out = {k: np.zeros(T) for k in ("playoffs", "division", "seed1", "conf", "sb")}
    seeds_count = np.zeros((T, 8))

    def rank(k: int, idxs: list[int], same_div: bool) -> list[int]:
        def key(i):
            return (pct[k, i], dpct[k, i] if same_div else 0.0, cpct[k, i], noise[k, i])
        order = sorted(idxs, key=key, reverse=True)
        # enfrentamiento directo para empates de exactamente 2 en % de victorias
        res, j = [], 0
        while j < len(order):
            grp = [order[j]]
            while j + len(grp) < len(order) and pct[k, order[j + len(grp)]] == pct[k, order[j]]:
                grp.append(order[j + len(grp)])
            if len(grp) == 2:
                x, y = grp
                if H2H[k, x, y] != H2H[k, y, x]:
                    grp = [x, y] if H2H[k, x, y] > H2H[k, y, x] else [y, x]
            res += grp
            j += len(grp)
        return res

    def play(k: int, hi: int, ai: int, neutral: bool = False) -> int:
        d = (E[k, hi] - E[k, ai] + (0.0 if neutral else p.home)) * p.playoff_mult
        return hi if rng.random() < 1 / (1 + 10 ** (-d / 400)) else ai

    for k in range(n):
        champs = {}
        for c, idxs in conferences.items():
            winners = [rank(k, d_idx, True)[0] for name, d_idx in divisions.items() if name.startswith(c)]
            for w_ in winners:
                out["division"][w_] += 1
            div_seeds = rank(k, winners, False)
            others = [i for i in idxs if i not in winners]
            wc = rank(k, others, False)[:3]
            seeds = div_seeds + wc                     # posiciones 1..7
            for s_, i in enumerate(seeds, start=1):
                out["playoffs"][i] += 1
                seeds_count[i, s_] += 1
            out["seed1"][seeds[0]] += 1
            # comodines: 2-7, 3-6, 4-5 ; el 1 descansa
            alive = [seeds[0]] + [play(k, seeds[a_ - 1], seeds[b_ - 1]) for a_, b_ in ((2, 7), (3, 6), (4, 5))]
            alive.sort(key=lambda i: seeds.index(i))
            # divisional: 1 vs la peor siembra que queda, las otras dos entre sí
            r1 = play(k, alive[0], alive[3]); r2 = play(k, alive[1], alive[2])
            top, low = sorted([r1, r2], key=lambda i: seeds.index(i))
            champ = play(k, top, low)
            out["conf"][champ] += 1
            champs[c] = champ
        out["sb"][play(k, champs["AFC"], champs["NFC"], neutral=True)] += 1

    rows = []
    for t in teams:
        i = ix[t]
        w0, l0, t0 = actual_w[t]
        rows.append({
            "equipo": t, "conferencia": conf[t], "division": div[t],
            "record_actual": f"{int(w0)}-{int(l0)}" + (f"-{int(t0)}" if t0 else ""),
            "victorias_proy": round(float(W[:, i].mean()), 1),
            "playoffs_%": round(100 * out["playoffs"][i] / n, 1),
            "gana_division_%": round(100 * out["division"][i] / n, 1),
            "siembra_1_%": round(100 * out["seed1"][i] / n, 1),
            "campeon_conf_%": round(100 * out["conf"][i] / n, 1),
            "super_bowl_%": round(100 * out["sb"][i] / n, 1),
        })
    df = pl.DataFrame(rows).sort(["conferencia", "playoffs_%", "super_bowl_%"], descending=[False, True, True])
    meta = {
        "temporada": season, "simulaciones": n, "partidos_restantes": rem.height,
        "generado": datetime.now(ZoneInfo("America/Mexico_City")).strftime("%Y-%m-%d %H:%M"),
        "nota": (f"{n:,} temporadas simuladas con Elo+QB (actualización caliente) para los {rem.height} partidos "
                 "que faltan y los playoffs. Desempates simplificados (sin todas las reglas de la NFL). "
                 "Partidos futuros sin QB definido: se asume el titular más reciente."),
    }
    return df, meta


def save(season: int = 2026, n: int = 10000) -> Path:
    df, meta = simulate(season, n)
    out = ROOT / "reports" / f"simulacion_{season}.csv"
    df.write_csv(out)
    (ROOT / "reports" / f"simulacion_{season}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    f = save()
    print(f"{f} en {time.time() - t:.1f}s")
