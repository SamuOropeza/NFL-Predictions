"""Modelo de puntos: TDs, field goals y total por equipo.

Idea:
  TDs esperados de un equipo  = su ofensiva (promedio reciente) + lo que permite la defensa rival
                                + spread del modelo Elo+QB (fuerza relativa, ya incluye al QB de hoy)
                                + localía + ambiente de anotación de la liga
  FGs esperados               = lo mismo, con sus propios coeficientes (regresión lineal 2011-2024)
  puntos = 6.96·TDs + 3·FGs     (6.96 = 6 + extra point/2 puntos promedio por TD)
  TDs por tipo: pase / carrera / defensa-equipos especiales, según la mezcla reciente del equipo

Distribuciones:
  - TDs ~ Binomial(7, λ/7) (menos dispersa que Poisson; calibrada); FGs ~ Poisson
  - P(over línea): logística sobre (total propio − línea), calibrada con 2011-2024

Dos versiones (backtest en reports/puntos.md):
  *_ind  modelo propio, sin mercado. Su total se compara con la línea (over/under).
  *_esp  con los puntos implícitos del mercado como rasgo. Es la más precisa para el
         desglose (TDs, FGs, tipos de TD); si no hay línea, se usa la propia.
Todo walk-forward: cada partido usa solo información previa.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from nflpred.teams import normalize

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
PTS_PER_TD = 6.96
PTS_EXTRA = 0.05      # puntos por equipo-partido fuera de TD+PAT/2pt y FG (safeties); medido 2011-2024
LEAGUE = dict(td=2.5, fg=1.6, pts=22.8, share_pass=0.60, share_rush=0.34)
DECAY = 0.90          # ofensiva/defensa: lo reciente pesa más
LEAGUE_DECAY = 0.995  # ambiente de la liga: cambia lento (por partido de liga)
FEATURES = ["off_td", "off_fg", "def_td", "def_fg", "lg_td", "lg_fg", "spread_team", "home",
            "off_epa", "def_epa", "pace", "opp_pace", "dome"]
LEAGUE.update(epa=0.0, plays=63.0)


def team_games() -> pl.DataFrame:
    """TDs (por tipo), FGs y puntos por equipo y partido."""
    p = pl.read_parquet(RAW / "pbp.parquet", columns=[
        "game_id", "posteam", "td_team", "pass_touchdown", "rush_touchdown", "field_goal_result",
        "epa", "pass", "rush"])
    eff = (p.filter(((pl.col("pass") == 1) | (pl.col("rush") == 1)) & pl.col("epa").is_not_null())
           .group_by("game_id", pl.col("posteam").alias("team"))
           .agg(pl.col("epa").mean().alias("epa_play"), pl.len().alias("plays")))
    td = (p.filter(pl.col("td_team").is_not_null())
          .group_by("game_id", pl.col("td_team").alias("team"))
          .agg(pl.len().alias("td"),
               (pl.col("pass_touchdown") == 1).sum().alias("td_pase"),
               (pl.col("rush_touchdown") == 1).sum().alias("td_carrera")))
    fg = (p.filter(pl.col("field_goal_result") == "made")
          .group_by("game_id", pl.col("posteam").alias("team")).agg(pl.len().alias("fg")))
    s = normalize(pl.read_parquet(RAW / "schedules.parquet")
                  .filter(pl.col("result").is_not_null() & (pl.col("season") >= 2010)))
    t = pl.concat([
        s.select("game_id", pl.col("home_team").alias("team"), pl.col("home_score").alias("pts")),
        s.select("game_id", pl.col("away_team").alias("team"), pl.col("away_score").alias("pts")),
    ])
    played = set(p["game_id"].unique().to_list())
    return (t.filter(pl.col("game_id").is_in(played))
            .join(td, on=["game_id", "team"], how="left").join(fg, on=["game_id", "team"], how="left")
            .join(eff, on=["game_id", "team"], how="left")
            .fill_null(0)
            .with_columns((pl.col("td") - pl.col("td_pase") - pl.col("td_carrera")).alias("td_otro")))


def build_features(sched: pl.DataFrame, tg: pl.DataFrame) -> pl.DataFrame:
    """Una fila por equipo-partido con rasgos previos al partido.

    `sched` debe traer `elo_spread_home` (spread del modelo Elo+QB, perspectiva local).
    Partidos sin datos en `tg` (futuros) reciben rasgos pero no actualizan nada.
    """
    stats = {(g, t): row[2:] for row in
             tg.select("game_id", "team", "td", "fg", "td_pase", "td_carrera", "td_otro", "epa_play", "plays").iter_rows()
             for g, t in [row[:2]]}

    class EW:
        __slots__ = ("n", "d")

        def __init__(self):
            self.n, self.d = 0.0, 0.0

        def add(self, x, lam):
            self.n, self.d = lam * self.n + x, lam * self.d + 1

        def get(self, prior, m=2.0):
            return (self.n + m * prior) / (self.d + m)

    off_td, off_fg, def_td, def_fg = (defaultdict(EW) for _ in range(4))
    off_epa, def_epa, pace = (defaultdict(EW) for _ in range(3))
    mix_p, mix_r, mix_n = defaultdict(EW), defaultdict(EW), defaultdict(EW)
    lg_td, lg_fg = EW(), EW()
    rows = []
    g = normalize(sched).sort(["season", "gameday", "gametime", "game_id"])
    for r in g.iter_rows(named=True):
        gid = r["game_id"]
        sp = r.get("elo_spread_home")
        for team, opp, home in ((r["home_team"], r["away_team"], 1.0), (r["away_team"], r["home_team"], 0.0)):
            spread_team = None if sp is None else (sp if home else -sp)
            rows.append({
                "game_id": gid, "season": r["season"], "week": r["week"], "team": team, "opp": opp, "home": home,
                "off_td": off_td[team].get(LEAGUE["td"]), "off_fg": off_fg[team].get(LEAGUE["fg"]),
                "def_td": def_td[opp].get(LEAGUE["td"]), "def_fg": def_fg[opp].get(LEAGUE["fg"]),
                "lg_td": lg_td.get(LEAGUE["td"], 50), "lg_fg": lg_fg.get(LEAGUE["fg"], 50),
                "spread_team": spread_team,
                "off_epa": off_epa[team].get(0.0, 3.0), "def_epa": def_epa[opp].get(0.0, 3.0),
                "pace": pace[team].get(LEAGUE["plays"]), "opp_pace": pace[opp].get(LEAGUE["plays"]),
                "dome": float(r.get("roof") in ("dome", "closed")),
                "share_pass": (mix_p[team].n + 5 * LEAGUE["share_pass"]) / (mix_n[team].n + 5),
                "share_rush": (mix_r[team].n + 5 * LEAGUE["share_rush"]) / (mix_n[team].n + 5),
            })
        if (gid, r["home_team"]) not in stats:
            continue
        for team, opp in ((r["home_team"], r["away_team"]), (r["away_team"], r["home_team"])):
            td, fg, tp, tr, to, epa, plays = stats[(gid, team)]
            off_epa[team].add(epa, DECAY)
            def_epa[opp].add(epa, DECAY)
            pace[team].add(plays, DECAY)
            off_td[team].add(td, DECAY)
            off_fg[team].add(fg, DECAY)
            def_td[opp].add(td, DECAY)
            def_fg[opp].add(fg, DECAY)
            lg_td.add(td, LEAGUE_DECAY)
            lg_fg.add(fg, LEAGUE_DECAY)
            mix_p[team].add(tp, 0.97)
            mix_r[team].add(tr, 0.97)
            mix_n[team].add(td, 0.97)
    return pl.DataFrame(rows, infer_schema_length=None)


FEATURES_MKT = FEATURES + ["pts_mercado"]
TARGETS = ("td", "fg", "pts")


def add_market(df: pl.DataFrame, sched: pl.DataFrame) -> pl.DataFrame:
    """Puntos implícitos del mercado para cada equipo: (total ± spread) / 2."""
    m = sched.select("game_id", "spread_line", "total_line")
    return df.join(m, on="game_id", how="left").with_columns(
        pl.when(pl.col("home") == 1.0)
          .then((pl.col("total_line") + pl.col("spread_line")) / 2)
          .otherwise((pl.col("total_line") - pl.col("spread_line")) / 2)
          .alias("pts_mercado"))


def _X(df: pl.DataFrame, feats: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(df.height)] + [df[c].fill_null(0.0).to_numpy().astype(float) for c in feats])


def fit(df: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Dos versiones: 'ind' (sin mercado) y 'mkt' (con puntos implícitos del mercado)."""
    out = {}
    for ver, feats in (("ind", FEATURES), ("mkt", FEATURES_MKT)):
        d = df.drop_nulls(feats + list(TARGETS))
        out[ver] = {y: np.linalg.lstsq(_X(d, feats), d[y].to_numpy().astype(float), rcond=None)[0] for y in TARGETS}
    return out


def apply(df: pl.DataFrame, coef: dict) -> pl.DataFrame:
    """Columnas *_ind (modelo propio) y *_esp (con mercado si hay línea; si no, el propio)."""
    has_mkt = df["pts_mercado"].is_not_null().to_numpy()
    res = {}
    for ver, feats in (("ind", FEATURES), ("mkt", FEATURES_MKT)):
        X = _X(df, feats)
        for y in TARGETS:
            res[f"{y}_{ver}"] = np.clip(X @ coef[ver][y], 0.3 if y != "pts" else 3.0, None)
    td = np.where(has_mkt, res["td_mkt"], res["td_ind"])
    fg = np.where(has_mkt, res["fg_mkt"], res["fg_ind"])
    pts = np.where(has_mkt, res["pts_mkt"], res["pts_ind"])
    # Coherencia: TDs y FGs se escalan para que 6.96·TDs + 3·FGs + extras = puntos (exacto).
    # Los puntos de la regresión son los más precisos; escalar no cambia la precisión de TDs/FGs.
    k = np.clip((pts - PTS_EXTRA) / (PTS_PER_TD * td + 3 * fg), 0.5, 1.5)
    cols = [pl.Series(f"{y}_ind", res[f"{y}_ind"]) for y in TARGETS]
    cols += [pl.Series("td_esp", td * k), pl.Series("fg_esp", fg * k), pl.Series("pts_esp", pts)]
    return df.with_columns(cols).with_columns(
        (pl.col("td_esp") * pl.col("share_pass")).alias("td_pase_esp"),
        (pl.col("td_esp") * pl.col("share_rush")).alias("td_carrera_esp"),
        (pl.col("td_esp") * (1 - pl.col("share_pass") - pl.col("share_rush"))).alias("td_otro_esp"),
    )


def game_table(teams: pl.DataFrame) -> pl.DataFrame:
    """Une las dos filas de cada partido: total esperado y desglose por equipo."""
    h = teams.filter(pl.col("home") == 1.0)
    a = teams.filter(pl.col("home") == 0.0)
    keep = ["td_esp", "fg_esp", "pts_esp", "pts_ind", "td_pase_esp", "td_carrera_esp", "td_otro_esp"]
    return (h.select("game_id", "season", "week", pl.col("team").alias("home_team"), *[pl.col(c).alias(c + "_home") for c in keep])
            .join(a.select("game_id", pl.col("team").alias("away_team"), *[pl.col(c).alias(c + "_away") for c in keep]),
                  on="game_id")
            .with_columns((pl.col("pts_ind_home") + pl.col("pts_ind_away")).alias("total_ind"),
                          (pl.col("pts_esp_home") + pl.col("pts_esp_away")).alias("total_esp")))


# --- Distribución del total: errores empíricos (real − esperado) de entrenamiento ---------
def fit_total_errors(games: pl.DataFrame, actual_total: pl.DataFrame, col: str = "total_ind") -> np.ndarray:
    d = games.join(actual_total, on="game_id")
    return np.sort((d["total_real"] - d[col]).to_numpy())


def prob_over(total_esp: np.ndarray, line: np.ndarray, errors: np.ndarray) -> np.ndarray:
    """P(total real > línea) = P(error > línea − esperado)."""
    k = np.searchsorted(errors, line - total_esp, side="right")
    return 1 - k / len(errors)


TD_CHANCES = 7  # TDs ~ Binomial(7, λ/7): menos dispersa que Poisson (hay pocos drives); calibrada 2011-2024


def td_at_least(lam: np.ndarray, k: int) -> np.ndarray:
    from math import comb
    q = np.clip(np.asarray(lam, dtype=float) / TD_CHANCES, 1e-6, 0.999)
    cdf = sum(comb(TD_CHANCES, i) * q**i * (1 - q) ** (TD_CHANCES - i) for i in range(k))
    return 1 - cdf


def fit_over_calibration(diff: np.ndarray, over: np.ndarray) -> tuple[float, float]:
    """Logística P(over) = σ(a + b·(total propio − línea)), ajustada con Newton (sin scipy)."""
    a, b = 0.0, 0.0
    for _ in range(25):
        z = np.clip(a + b * diff, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        w = pr * (1 - pr)
        g = np.array([np.sum(over - pr), np.sum((over - pr) * diff)])
        H = np.array([[np.sum(w), np.sum(w * diff)], [np.sum(w * diff), np.sum(w * diff * diff)]])
        a, b = np.array([a, b]) + np.linalg.solve(H + 1e-9 * np.eye(2), g)
    return float(a), float(b)


def over_prob(diff: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * diff)))


def poisson_at_least(lam: np.ndarray, k: int) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    term, cdf = np.exp(-lam), np.zeros_like(lam)
    for i in range(k):
        cdf += term
        term = term * lam / (i + 1)
    return 1 - cdf


# ---------------------------------------------------------------------------
# Predicción de una semana
# ---------------------------------------------------------------------------
TRAIN = (2011, 2024)


def predict_week(season: int, week: int, descargar_clima: bool = True) -> pl.DataFrame:
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from nflpred.evaluate import backtest as bt

    et = ZoneInfo("America/New_York")
    sched = bt.load_schedules()
    hist = sched.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") < week)))
    target = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    games = pl.concat([hist, target.with_columns(pl.lit(None).cast(pl.Float64).alias("result"))], how="diagonal_relaxed")
    p, qp = bt.load_qb_model()
    ev = bt.evaluate(games, p, qp).filter(pl.col("season") >= 2010)   # spread Elo+QB walk-forward

    tg = team_games()
    feat = add_market(build_features(ev, tg), ev).join(tg, on=["game_id", "team"], how="left")
    train = feat.filter(pl.col("season").is_between(*TRAIN))
    t = apply(feat, fit(train))

    # calibración de P(over) con entrenamiento
    g_all = game_table(t).join(ev.select("game_id", "total_line", "home_score", "away_score"), on="game_id")
    tr = g_all.filter(pl.col("season").is_between(*TRAIN) & pl.col("home_score").is_not_null()
                      & pl.col("total_line").is_not_null())
    real = (tr["home_score"] + tr["away_score"]).to_numpy()
    line = tr["total_line"].to_numpy()
    keep = real != line
    ab = fit_over_calibration((tr["total_ind"].to_numpy() - line)[keep], (real > line)[keep].astype(float))

    # clima (H20): el viento le quita puntos que el mercado no descuenta; se reparte proporcional
    from nflpred import clima as C
    vto = C.viento_efectivo(C.cargar(season, week, descargar=descargar_clima))
    wk0 = t.filter((pl.col("season") == season) & (pl.col("week") == week))
    tot = wk0.group_by("game_id").agg(pl.col("pts_esp").sum().alias("_tot"))
    wk0 = (wk0.join(tot, on="game_id")
           .with_columns(pl.col("game_id").replace_strict(vto, default=None, return_dtype=pl.Float64).alias("viento_mph"))
           .with_columns((1 - pl.col("viento_mph").map_elements(C.ajuste_total, return_dtype=pl.Float64).fill_null(0.0)
                          / pl.col("_tot")).alias("_f"))
           .with_columns([pl.col(c) * pl.col("_f") for c in ("pts_esp", "pts_ind", "td_esp", "fg_esp",
                                                             "td_pase_esp", "td_carrera_esp", "td_otro_esp")]))
    t = pl.concat([t.filter(~((pl.col("season") == season) & (pl.col("week") == week))),
                   wk0.drop("_tot", "_f", "viento_mph")], how="diagonal_relaxed")
    wk = t.filter((pl.col("season") == season) & (pl.col("week") == week)).with_columns(
        pl.Series("p_td_3mas", td_at_least(t.filter((pl.col("season") == season) & (pl.col("week") == week))["td_esp"].to_numpy(), 3)),
    ).with_columns(
        pl.Series("p_fg_2mas", poisson_at_least(
            t.filter((pl.col("season") == season) & (pl.col("week") == week))["fg_esp"].to_numpy(), 2)))
    g = game_table(wk).join(target.select("game_id", "gameday", "gametime", "total_line"), on="game_id")
    g = g.with_columns(pl.col("game_id").replace_strict(vto, default=None, return_dtype=pl.Float64).alias("viento_mph"))
    per_team = ["pts_esp", "td_esp", "td_pase_esp", "td_carrera_esp", "td_otro_esp", "fg_esp", "p_td_3mas", "p_fg_2mas"]
    w_home = wk.filter(pl.col("home") == 1.0).select("game_id", *[pl.col(c).alias(c + "_local") for c in per_team])
    w_away = wk.filter(pl.col("home") == 0.0).select("game_id", *[pl.col(c).alias(c + "_visita") for c in per_team])
    now = datetime.now(et)
    out = (g.select("game_id", "gameday", "gametime", "away_team", "home_team", "total_line", "total_ind", "total_esp",
                    "viento_mph")
           .join(w_away, on="game_id").join(w_home, on="game_id")
           .with_columns(
               pl.concat_str([pl.col("gameday"), pl.lit("T"), pl.col("gametime")]).alias("kickoff_et"),
               pl.Series("p_over_propio", np.full(g.height, np.nan)).alias("p_over_propio"),
           ))
    diff = (out["total_ind"] - out["total_line"]).to_numpy()
    out = out.with_columns(pl.Series("p_over_propio", over_prob(diff, ab), nan_to_null=True))
    out = out.with_columns(
        pl.when(pl.col("total_line").is_null()).then(None)
          .when(pl.col("total_ind") > pl.col("total_line"))
          .then(pl.concat_str([pl.lit("OVER "), pl.col("total_line").cast(pl.String)]))
          .otherwise(pl.concat_str([pl.lit("UNDER "), pl.col("total_line").cast(pl.String)])).alias("lado_total"),
        pl.col("kickoff_et").map_elements(lambda k: datetime.fromisoformat(k).replace(tzinfo=et) > now,
                                          return_dtype=pl.Boolean).alias("antes_del_kickoff"),
        pl.lit(now.isoformat(timespec="seconds")).alias("generado_et"),
    )
    rnd = [c for c in out.columns if out[c].dtype == pl.Float64]
    return (out.with_columns([pl.col(c).round(3 if c.startswith("p_") else 2) for c in rnd])
            .select("game_id", "kickoff_et", "away_team", "home_team",
                    pl.col("total_line").alias("total_mercado"), pl.col("total_ind").alias("total_propio"),
                    "p_over_propio", "lado_total", pl.col("total_esp").alias("total_con_mercado"),
                    *[c + "_visita" for c in per_team], *[c + "_local" for c in per_team],
                    pl.col("viento_mph").round(1), "antes_del_kickoff", "generado_et")
            .sort("kickoff_et"))
