"""Props en vivo para una semana.

    cd src
    python -m nflpred.predict_props --week 14

Quién juega (por equipo):
  - roster activo de la semana (rosters_weekly, status ACT)
  - que haya jugado en alguno de los últimos 3 partidos del equipo, o sea el QB titular
  - QBs: solo el titular de nflverse
  - fuera los reportados Out / Doubtful (el reporte final sale el viernes; antes se
    marca la práctica para que se vea el riesgo)

Cada corrida crea un archivo nuevo con fecha y hora (props_semana_XX_AAAAMMDD-HHMM.csv).
Para evaluar en vivo se usa, por partido, la última corrida ANTERIOR a su kickoff.
Así puedes correrlo el miércoles y otra vez el sábado con el reporte final.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nflpred.models import props as P

ET = ZoneInfo("America/New_York")
ROOT = P.RAW.parents[1]


def expected_rosters(season: int, week: int, ps: pl.DataFrame, sched: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    games = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    ros = (pl.read_parquet(P.RAW / "rosters_weekly.parquet")
           .filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("status") == "ACT"))
           .with_columns(pl.col("position").replace({"FB": "RB"}))
           .filter(pl.col("position").is_in(P.SKILL)))
    inj = (pl.read_parquet(P.RAW / "injuries.parquet")
           .filter((pl.col("season") == season) & (pl.col("week") == week))
           .select("gsis_id", "report_status", "practice_status"))
    out_ids = set(inj.filter(pl.col("report_status").is_in(["Out", "Doubtful"]))["gsis_id"].to_list())

    prev = ps.filter((pl.col("season") == season) & (pl.col("week") < week))
    live: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for gid, home, away, hq, aq in games.select("game_id", "home_team", "away_team", "home_qb_id", "away_qb_id").iter_rows():
        for team, starter in ((home, hq), (away, aq)):
            last3 = prev.filter(pl.col("team") == team).select("week").unique().sort("week").tail(3)["week"].to_list()
            recent = set(prev.filter((pl.col("team") == team) & pl.col("week").is_in(last3))["player_id"].to_list())
            r = ros.filter(pl.col("team") == team)
            players = []
            for pid, name, pos in r.select("gsis_id", "full_name", "position").iter_rows():
                if pid in out_ids:
                    continue
                if pos == "QB":
                    if pid == starter:
                        players.append((pid, name, pos))
                elif pid in recent:
                    players.append((pid, name, pos))
            if starter and starter not in {p[0] for p in players}:   # titular sin fila en roster
                nm = ps.filter(pl.col("player_id") == starter)["player_display_name"].head(1).to_list()
                players.append((starter, nm[0] if nm else starter, "QB"))
            live[(gid, team)] = players
    return live, inj


# columna del CSV de props que es la media de cada stat (la calculadora usa media × razón)
COL_MEDIA = {"pass_yds": "pass_yds_media", "rec_yds": "rec_yds_media", "rec": "rec_media", "rush_yds": "rush_yds_media",
             "tgt": "targets_esp", "car": "acarreos_esp", "att": "intentos_esp"}


def guardar_distribuciones(season: int, dists: dict, n: int = 200) -> Path:
    """Distribución de real/esperado por tramo de la media (n cuantiles por tramo) + calibración.
    Es lo que usa la calculadora del dashboard para cualquier línea."""
    import json
    qs = (np.arange(n) + 0.5) / n
    out = {st: {"edges": [round(float(e), 3) for e in d["edges"]],
                "q": [[round(float(v), 4) for v in np.quantile(r, qs)] for r in d["ratios"]],
                "cal": list(P.PROB_CAL[st]), "col": COL_MEDIA[st]} for st, d in dists.items()}
    f = ROOT / "predictions" / str(season) / "props_distribuciones.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out), encoding="utf-8")
    return f


def run(season: int, week: int, descargar_clima: bool = True) -> pl.DataFrame:
    ps, sched = P.load_data()
    live, inj = expected_rosters(season, week, ps, sched)
    hist_sched = sched.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") <= week)))
    hist_ps = ps.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") < week)))
    teams, players = P.build_features(hist_ps, hist_sched, live=live)

    # nivel 1 y distribuciones: ajustados SOLO con 2011-2024
    train_t = teams.filter(pl.col("season").is_between(2011, 2024)).join(P.team_actuals(ps), on=["game_id", "team"])
    coef = P.fit_level1(train_t)
    teams = P.apply_level1(teams, coef)
    means = P.player_means(players, teams).join(
        teams.select("game_id", "team", pl.col("exp_att").alias("_team_att")), on=["game_id", "team"], how="left")
    means = means.with_columns(pl.when(pl.col("is_starter") & (pl.col("position") == "QB"))
                               .then(pl.col("_team_att")).alias("mu_att")).drop("_team_att")
    train_m = means.filter(pl.col("season").is_between(2011, 2024)).join(
        ps.select("game_id", "player_id", "receiving_yards", "receptions", "rushing_yards", "passing_yards",
                  "targets", "carries", "attempts"),
        on=["game_id", "player_id"])
    dists = P.fit_ratio_dists(train_m)
    guardar_distribuciones(season, {**dists, **P.fit_ratio_dists(train_m, spec=P.EXTRA_STATS)})

    wk = means.filter((pl.col("season") == season) & (pl.col("week") == week))
    # clima (H20): el viento baja la eficiencia del pase (yardas de pase/recepción y TDs de pase)
    from nflpred import clima as C
    vto = C.viento_efectivo(C.cargar(season, week, descargar=descargar_clima, sched=sched))
    wk = wk.with_columns(pl.col("game_id").replace_strict(vto, default=None, return_dtype=pl.Float64).alias("viento_mph"))
    fx = lambda stat: pl.col("viento_mph").map_elements(lambda v: C.factor_props(v, stat), return_dtype=pl.Float64).fill_null(1.0)
    wk = wk.with_columns(pl.col("mu_pass_yds") * fx("pass_yds"), pl.col("mu_rec_yds") * fx("rec_yds"),
                         pl.col("lam_pass_td") * fx("pass_td"))
    # líneas "de casa": mediana de los últimos 8 partidos del jugador (antes de esta semana), a .5
    med = (hist_ps.join(sched.select("game_id", "gameday"), on="game_id").sort("player_id", "gameday")
           .group_by("player_id").tail(8).group_by("player_id")
           .agg(*[pl.col(c).median().alias(f"med_{k}") for k, (_, c) in P.YARD_STATS.items()], pl.len().alias("_n"))
           .filter(pl.col("_n") >= 4))
    wk = wk.join(med, on="player_id", how="left")
    cols = {}
    for st, (mu, _) in P.YARD_STATS.items():
        m = wk[mu].to_numpy().astype(float)
        md = wk[f"med_{st}"].to_numpy().astype(float)
        ok = ~np.isnan(m) & (m > 0.5) & ~np.isnan(md) & (md >= P.LINE_MIN[st])
        if st == "pass_yds":
            ok &= wk["is_starter"].fill_null(False).to_numpy()
        line = np.where(ok, np.floor(np.nan_to_num(md)) + 0.5, np.nan)
        po = np.full(len(m), np.nan)
        if ok.any():
            po[ok] = P.calibrar(np.array([P.prob_over(a, b, dists[st]) for a, b in zip(m[ok], line[ok])]), st)
        cols[f"{st}_linea"], cols[f"{st}_p_over"] = line, np.round(po, 3)
    for st, (mu, _) in P.YARD_STATS.items():
        m = wk[mu].to_numpy().astype(float)
        ok = ~np.isnan(m) & (m > 0.5)
        q = np.full((len(m), 3), np.nan)
        if ok.any():
            q[ok] = P.quantiles(m[ok], dists[st])[:, [0, 2, 4]]
        cols[f"{st}_media"] = np.round(m, 1)
        cols[f"{st}_p10"], cols[f"{st}_p50"], cols[f"{st}_p90"] = (np.round(q[:, i], 1) for i in range(3))

    now = datetime.now(ET)
    kick = sched.filter((pl.col("season") == season) & (pl.col("week") == week)).select(
        "game_id", pl.concat_str([pl.col("gameday"), pl.lit("T"), pl.col("gametime")]).alias("kickoff_et"))
    out = (wk.with_columns(**{k: pl.Series(v, nan_to_null=True) for k, v in cols.items()})
           .join(kick, on="game_id")
           .join(inj.select(pl.col("gsis_id").alias("player_id"), "report_status", "practice_status"),
                 on="player_id", how="left")
           .with_columns(
               pl.col("kickoff_et").map_elements(
                   lambda k: datetime.fromisoformat(k).replace(tzinfo=ET) > now, return_dtype=pl.Boolean
               ).alias("antes_del_kickoff"),
               pl.lit(now.isoformat(timespec="seconds")).alias("generado_et"))
           .select("game_id", "kickoff_et", "team", "opp", "nombre", "position", "player_id",
                   pl.col("exp_tgt").round(1).alias("targets_esp"), pl.col("exp_carries").round(1).alias("acarreos_esp"),
                   pl.col("mu_att").round(1).alias("intentos_esp"),
                   *cols.keys(),
                   # promedio reciente del jugador (sin contexto), para comparar con lo esperado
                   *[pl.col(f"naive_{k}").round(1).alias(f"{k}_prom") for k in ("pass_yds", "rec_yds", "rec", "rush_yds")],
                   # TD que ANOTA el jugador (por tierra o recibiendo); en un QB es solo por tierra
                   pl.col("p_anytime_td").round(3),
                   # TDs de PASE que lanza el QB (Poisson): esperados, P(≥1), P(≥2)
                   pl.col("lam_pass_td").round(2).alias("pass_td_esp"),
                   (1 - (-pl.col("lam_pass_td")).exp()).round(3).alias("p_pase_td_1mas"),
                   (1 - (-pl.col("lam_pass_td")).exp() * (1 + pl.col("lam_pass_td"))).round(3).alias("p_pase_td_2mas"),
                   pl.col("viento_mph").round(1),
                   "report_status", "practice_status", "antes_del_kickoff", "generado_et")
           .sort("kickoff_et", "game_id", "team", "position", "nombre"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--week", type=int, required=True)
    a = ap.parse_args()
    out = run(a.season, a.week)
    d = ROOT / "predictions" / str(a.season)
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ET).strftime("%Y%m%d-%H%M")
    f = d / f"props_semana_{a.week:02d}_{stamp}.csv"
    out.write_csv(f)
    print(f"Guardado {f.relative_to(ROOT)}: {out.height} jugadores")
