"""Modelo de props en tres niveles.

  NIVEL 1  ¿Cuánto juega el equipo?  intentos de pase y acarreos esperados
           = ritmo del equipo + lo que permite el rival + marcador esperado (spread/total)
             + QB suplente + RB1 fuera × estilo terrestre            (regresión lineal)
  NIVEL 2  ¿Quién recibe el volumen? participación reciente de cada jugador
           (targets / acarreos), renormalizada entre los que juegan hoy
  NIVEL 3  ¿Qué hace con él?          eficiencia propia (encogida a su posición)
           × defensa rival × calidad del QB de hoy vs el habitual

  media de yardas = volumen esperado × eficiencia
  TDs ~ Poisson(λ), λ ajustado por los puntos implícitos del equipo (spread + total)
  Distribución: cuantiles empíricos de real/predicho en entrenamiento, por nivel de media.

Todo walk-forward: los rasgos de cada partido usan solo partidos anteriores.
En el backtest "juegan hoy" = aparecieron en player_stats; en vivo = rotación
reciente menos los reportados Out/Doubtful.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import polars as pl

from nflpred.teams import normalize

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
SKILL = ("QB", "RB", "WR", "TE")

# Referencias de liga (2010-2024, temporada regular). Prior de cada jugador nuevo.
PRIOR = {
    #       yardas/target, recepción/target, TD/target, yardas/acarreo, TD/acarreo
    "WR": dict(ypt=7.85, cr=0.607, tdt=0.048, ypc=5.96, tdc=0.033),
    "TE": dict(ypt=7.26, cr=0.667, tdt=0.054, ypc=4.70, tdc=0.076),
    "RB": dict(ypt=5.88, cr=0.752, tdt=0.028, ypc=4.22, tdc=0.030),
    "QB": dict(ypt=2.86, cr=0.691, tdt=0.107, ypc=4.22, tdc=0.042),
}
LEAGUE = dict(ypa=7.15, tda=0.044, pts=22.8, tgt_per_att=0.974, att=34.5, car=26.8, ypt=7.33, ypc=4.27)
QB_REPL = dict(ypa=6.3, tda=0.030)  # QB de reemplazo (prior de suplentes y novatos)

NAIVE_COLS = {"rec_yds": "receiving_yards", "rec": "receptions", "rush_yds": "rushing_yards",
              "pass_yds": "passing_yards", "anytime_td": None}


@dataclass
class PropsParams:
    share_decay: float = 0.85   # participación en targets: lo reciente pesa mucho (roles cambian)
    car_share_decay: float = 0.65  # acarreos: los roles de RB cambian más rápido (H16, calibrado 2011-2024)
    eff_decay: float = 0.97     # eficiencia: más memoria (es más ruidosa)
    team_decay: float = 0.90    # ritmo del equipo y lo permitido por defensas
    m_tgt: float = 60.0         # targets que pesa el prior de eficiencia
    m_car: float = 80.0         # acarreos que pesa el prior
    m_att: float = 150.0        # intentos que pesa el prior del QB
    m_def: float = 300.0        # jugadas que pesa el promedio de liga en defensas
    new_share: float = 0.02     # participación supuesta de un jugador sin historia
    # Química (H15): el reparto de targets se aplana (participación^γ). Con QB suplente se aplana
    # más: el favorito del titular pierde targets que van a los secundarios. Calibrado 2011-2023.
    share_gamma: float = 0.95
    share_gamma_backup: float = 0.90
    # Coaches (H21): al cambiar de temporada el ritmo del equipo (intentos/acarreos) regresa a la liga.
    # El estilo de pase es del coach: con HC nuevo lo del año anterior vale mucho menos.
    offseason_regress: float = 0.25           # calibrado 2011-2023, validado 2024-26 (mejora pequeña)
    offseason_regress_new_coach: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def load_data() -> tuple[pl.DataFrame, pl.DataFrame]:
    ps = (pl.read_parquet(RAW / "player_stats.parquet")
          .with_columns(pl.col("position").replace({"FB": "RB"}))
          .filter(pl.col("position").is_in(SKILL))
          .select("game_id", "season", "week", "team", "player_id", "player_display_name", "position",
                  "attempts", "passing_yards", "passing_tds", "targets", "receptions", "receiving_yards",
                  "receiving_tds", "carries", "rushing_yards", "rushing_tds")
          .fill_null(0))
    from nflpred import qb_titular   # H19
    sched = normalize(qb_titular.corregir(pl.read_parquet(RAW / "schedules.parquet").filter(pl.col("season") >= 2010)))
    return ps, sched


class _EW:
    """Suma exponencial: x ← λ·x + nuevo. Guarda numerador y denominador."""
    __slots__ = ("num", "den")

    def __init__(self):
        self.num = 0.0
        self.den = 0.0

    def add(self, x: float, w: float, lam: float) -> None:
        self.num = lam * self.num + x
        self.den = lam * self.den + w

    def rate(self, prior: float, m: float) -> float:
        return (self.num + m * prior) / (self.den + m)


# ---------------------------------------------------------------------------
# Rasgos walk-forward
# ---------------------------------------------------------------------------
def build_features(ps: pl.DataFrame, sched: pl.DataFrame, p: PropsParams = PropsParams(),
                   live: dict[tuple[str, str], list[tuple[str, str, str]]] | None = None
                   ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Devuelve (filas de equipo para el nivel 1, filas de jugador para niveles 2-3).

    `live[(game_id, team)]` = [(player_id, nombre, posición)] para partidos futuros.
    """
    by_game: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in ps.iter_rows(named=True):
        by_game[r["game_id"]][r["team"]].append(r)

    # estado de equipo
    t_att, t_car, t_pts = defaultdict(_EW), defaultdict(_EW), defaultdict(_EW)
    d_att, d_car = defaultdict(_EW), defaultdict(_EW)            # lo que enfrenta cada defensa
    d_ypt, d_ypc, d_ypa = defaultdict(_EW), defaultdict(_EW), defaultdict(_EW)
    qb_starts: dict[str, dict[str, float]] = defaultdict(dict)   # equipo -> qb -> inicios (EW)
    team_qb_ypa = defaultdict(_EW)                               # ypa habitual del equipo
    # estado de jugador
    sh_tgt, sh_car = defaultdict(_EW), defaultdict(_EW)
    e_ypt, e_cr, e_tdt, e_ypc, e_tdc = (defaultdict(_EW) for _ in range(5))
    q_ypa, q_tda = defaultdict(_EW), defaultdict(_EW)
    naive: dict[str, dict[str, _EW]] = defaultdict(lambda: defaultdict(_EW))  # baseline ingenuo
    pos_of: dict[str, str] = {}
    name_of: dict[str, str] = {}
    last_team: dict[str, str] = {}

    team_rows, player_rows = [], []
    team_season: dict[str, int] = {}
    team_coach: dict[str, str] = {}
    g = sched.sort(["season", "gameday", "gametime", "game_id"])
    for r in g.iter_rows(named=True):
        gid = r["game_id"]
        played = gid in by_game
        if not played and not (live and ((gid, r["home_team"]) in live or (gid, r["away_team"]) in live)):
            continue
        for side, team, opp in (("home", r["home_team"], r["away_team"]), ("away", r["away_team"], r["home_team"])):
            sign = 1.0 if side == "home" else -1.0
            spread = None if r["spread_line"] is None else sign * r["spread_line"]
            total = r["total_line"]
            implied = None if spread is None or total is None else (total + spread) / 2
            starter = r[f"{side}_qb_id"]

            # --- temporada nueva: el volumen del equipo regresa a la liga (más si cambió el HC)
            coach = r.get(f"{side}_coach")
            if team_season.get(team) not in (None, r["season"]):
                k = p.offseason_regress_new_coach if coach != team_coach.get(team) else p.offseason_regress
                for ew, prior in ((t_att[team], LEAGUE["att"]), (t_car[team], LEAGUE["car"])):
                    ew.num = (1 - k) * ew.num + k * prior * ew.den
            team_season[team] = r["season"]
            team_coach[team] = coach

            if played:
                roster = [(x["player_id"], x["player_display_name"], x["position"]) for x in by_game[gid][team]]
            else:
                roster = live.get((gid, team), [])
            ids = [x[0] for x in roster]
            for pid, nm, pos in roster:
                pos_of.setdefault(pid, pos)
                name_of[pid] = nm

            # --- QB titular y habitual
            starts = qb_starts[team]
            usual_qb = max(starts, key=starts.get) if starts else starter
            backup = starter is not None and usual_qb is not None and starter != usual_qb
            ypa_today = q_ypa[starter].rate(QB_REPL["ypa"], p.m_att) if starter else QB_REPL["ypa"]
            ypa_usual = team_qb_ypa[team].rate(LEAGUE["ypa"], 3.0)
            qb_factor = ypa_today / ypa_usual

            # --- RB1 y estilo
            rbs = [(pid, sh_car[pid].num) for pid, po in pos_of.items()
                   if po == "RB" and last_team.get(pid) == team and sh_car[pid].den > 0]
            rb1 = max(rbs, key=lambda x: x[1])[0] if rbs else None
            rb1_out = rb1 is not None and rb1 not in ids
            att_ew = t_att[team].rate(LEAGUE["att"], 1.0)
            car_ew = t_car[team].rate(LEAGUE["car"], 1.0)
            style = car_ew / (car_ew + att_ew)

            team_rows.append({
                "game_id": gid, "season": r["season"], "week": r["week"], "team": team, "opp": opp,
                "att_ew": att_ew, "car_ew": car_ew,
                "opp_att_allowed": d_att[opp].rate(LEAGUE["att"], 1.0),
                "opp_car_allowed": d_car[opp].rate(LEAGUE["car"], 1.0),
                "spread": spread, "total": total, "implied": implied,
                "backup_qb": float(backup), "rb1_out": float(rb1_out), "rb1_out_x_style": float(rb1_out) * style,
                "starter": starter, "qb_factor": qb_factor, "ypa_today": ypa_today,
                "pts_ew": t_pts[team].rate(LEAGUE["pts"], 1.0),
                "def_ypt": d_ypt[opp].rate(LEAGUE["ypt"], p.m_def), "def_ypc": d_ypc[opp].rate(LEAGUE["ypc"], p.m_def),
                "def_ypa": d_ypa[opp].rate(LEAGUE["ypa"], p.m_def),
                "tda_today": q_tda[starter].rate(QB_REPL["tda"], p.m_att) if starter else QB_REPL["tda"],
            })

            # --- participación renormalizada entre los que juegan hoy
            gam = p.share_gamma_backup if backup else p.share_gamma
            raw_t = {pid: max(sh_tgt[pid].num / sh_tgt[pid].den if sh_tgt[pid].den > 0 else p.new_share, 1e-6) ** gam
                     for pid in ids}
            raw_c = {pid: (sh_car[pid].num / sh_car[pid].den if sh_car[pid].den > 0 else p.new_share) for pid in ids}
            st, sc = sum(raw_t.values()) or 1.0, sum(raw_c.values()) or 1.0
            for pid, nm, pos in roster:
                pr = PRIOR[pos]
                player_rows.append({
                    "game_id": gid, "season": r["season"], "week": r["week"], "team": team, "opp": opp,
                    "player_id": pid, "nombre": nm, "position": pos, "is_starter": pid == starter,
                    "tgt_share": raw_t[pid] / st, "car_share": raw_c[pid] / sc,
                    "ypt": e_ypt[pid].rate(pr["ypt"], p.m_tgt), "cr": e_cr[pid].rate(pr["cr"], p.m_tgt),
                    "tdt": e_tdt[pid].rate(pr["tdt"], p.m_tgt * 3),
                    "ypc": e_ypc[pid].rate(pr["ypc"], p.m_car), "tdc": e_tdc[pid].rate(pr["tdc"], p.m_car * 3),
                    "hist_tgt": sh_tgt[pid].den, "hist_car": sh_car[pid].den,
                    # baseline ingenuo: promedio reciente de la stat (sin contexto)
                    **{f"naive_{k}": (naive[pid][k].num / naive[pid][k].den if naive[pid][k].den > 0 else None)
                       for k in NAIVE_COLS},
                })

        if not played:
            continue
        # ---------------- actualizar estado con lo ocurrido ----------------
        home, away = r["home_team"], r["away_team"]
        for team, opp, side in ((home, away, "home"), (away, home, "away")):
            rows = by_game[gid][team]
            att = sum(x["attempts"] for x in rows)
            car = sum(x["carries"] for x in rows)
            tgt = sum(x["targets"] for x in rows)
            pyds = sum(x["passing_yards"] for x in rows)
            ryds = sum(x["receiving_yards"] for x in rows)
            rush_yds = sum(x["rushing_yards"] for x in rows)
            pts = r[f"{side}_score"] or 0
            t_att[team].add(att, 1, p.team_decay)
            t_car[team].add(car, 1, p.team_decay)
            t_pts[team].add(pts, 1, p.team_decay)
            d_att[opp].add(att, 1, p.team_decay)
            d_car[opp].add(car, 1, p.team_decay)
            d_ypt[opp].add(ryds, tgt, p.team_decay)
            d_ypc[opp].add(rush_yds, car, p.team_decay)
            d_ypa[opp].add(pyds, att, p.team_decay)
            starter = r[f"{side}_qb_id"]
            if starter:
                s = qb_starts[team]
                for q in s:
                    s[q] *= 0.8
                s[starter] = s.get(starter, 0.0) + 1.0
            if att > 0:
                team_qb_ypa[team].add(pyds, att, 0.97)
            for x in rows:
                pid = x["player_id"]
                last_team[pid] = team
                sh_tgt[pid].add(x["targets"] / tgt if tgt else 0.0, 1, p.share_decay)
                sh_car[pid].add(x["carries"] / car if car else 0.0, 1, p.car_share_decay)
                if x["targets"]:
                    e_ypt[pid].add(x["receiving_yards"], x["targets"], p.eff_decay)
                    e_cr[pid].add(x["receptions"], x["targets"], p.eff_decay)
                    e_tdt[pid].add(x["receiving_tds"], x["targets"], p.eff_decay)
                if x["carries"]:
                    e_ypc[pid].add(x["rushing_yards"], x["carries"], p.eff_decay)
                    e_tdc[pid].add(x["rushing_tds"], x["carries"], p.eff_decay)
                for k, col in NAIVE_COLS.items():
                    v = x["rushing_tds"] + x["receiving_tds"] > 0 if k == "anytime_td" else x[col]
                    naive[pid][k].add(float(v), 1, 0.9)
                if x["attempts"]:
                    q_ypa[pid].add(x["passing_yards"], x["attempts"], p.eff_decay)
                    q_tda[pid].add(x["passing_tds"], x["attempts"], p.eff_decay)

    return pl.DataFrame(team_rows, infer_schema_length=None), pl.DataFrame(player_rows, infer_schema_length=None)


# ---------------------------------------------------------------------------
# Nivel 1: volumen del equipo
# ---------------------------------------------------------------------------
L1_FEATURES = ["att_ew", "car_ew", "opp_att_allowed", "opp_car_allowed", "spread", "total",
               "backup_qb", "rb1_out", "rb1_out_x_style"]


def team_actuals(ps: pl.DataFrame) -> pl.DataFrame:
    return ps.group_by("game_id", "team").agg(pl.col("attempts").sum().alias("att"),
                                              pl.col("carries").sum().alias("car"))


def fit_level1(teams: pl.DataFrame) -> dict[str, np.ndarray]:
    d = teams.drop_nulls(L1_FEATURES + ["att", "car"])
    X = np.column_stack([np.ones(d.height)] + [d[c].to_numpy() for c in L1_FEATURES])
    return {y: np.linalg.lstsq(X, d[y].to_numpy().astype(float), rcond=None)[0] for y in ("att", "car")}


def apply_level1(teams: pl.DataFrame, coef: dict[str, np.ndarray]) -> pl.DataFrame:
    filled = teams.with_columns(pl.col("spread").fill_null(0.0), pl.col("total").fill_null(44.0))
    X = np.column_stack([np.ones(filled.height)] + [filled[c].to_numpy() for c in L1_FEATURES])
    return teams.with_columns(pl.Series("exp_att", X @ coef["att"]), pl.Series("exp_car", X @ coef["car"]))


# ---------------------------------------------------------------------------
# Niveles 2-3: medias por jugador
# ---------------------------------------------------------------------------
# Peso del factor defensivo (0 = ignorar la defensa, 1 = aplicarlo completo).
# Calibrado con 2011-2024: lo permitido por una defensa es ruidoso y se encoge.
DEF_ALPHA = {"pass": 0.5, "rush": 0.75}


def _def(col: str, ref: float, alpha: float) -> pl.Expr:
    return 1 + alpha * (pl.col(col) / ref - 1)


def player_means(players: pl.DataFrame, teams: pl.DataFrame, def_alpha: dict | None = None) -> pl.DataFrame:
    a = def_alpha or DEF_ALPHA
    t = teams.select("game_id", "team", "exp_att", "exp_car", "qb_factor", "ypa_today", "tda_today",
                     "def_ypt", "def_ypc", "def_ypa", "implied", "pts_ew")
    pts_factor = (pl.col("implied").fill_null(pl.col("pts_ew")) / LEAGUE["pts"])
    return (
        players.join(t, on=["game_id", "team"])
        .with_columns(
            (pl.col("exp_att") * LEAGUE["tgt_per_att"] * pl.col("tgt_share")).alias("exp_tgt"),
            (pl.col("exp_car") * pl.col("car_share")).alias("exp_carries"),
            pts_factor.alias("pts_factor"),
        )
        .with_columns(
            (pl.col("exp_tgt") * pl.col("ypt") * _def("def_ypt", LEAGUE["ypt"], a["pass"]) * pl.col("qb_factor")).alias("mu_rec_yds"),
            (pl.col("exp_tgt") * pl.col("cr")).alias("mu_rec"),
            (pl.col("exp_carries") * pl.col("ypc") * _def("def_ypc", LEAGUE["ypc"], a["rush"])).alias("mu_rush_yds"),
            ((pl.col("exp_tgt") * pl.col("tdt") * pl.col("qb_factor") + pl.col("exp_carries") * pl.col("tdc"))
             * pl.col("pts_factor")).alias("lam_td"),
            pl.when(pl.col("is_starter"))
              .then(pl.col("exp_att") * pl.col("ypa_today") * _def("def_ypa", LEAGUE["ypa"], a["pass"]))
              .alias("mu_pass_yds"),
            pl.when(pl.col("is_starter"))
              .then(pl.col("exp_att") * pl.col("tda_today") * pl.col("pts_factor"))
              .alias("lam_pass_td"),
        )
        .with_columns((1 - (-pl.col("lam_td")).exp()).alias("p_anytime_td"))
    )


# ---------------------------------------------------------------------------
# Distribuciones: cuantiles empíricos de real/predicho por nivel de media
# ---------------------------------------------------------------------------
YARD_STATS = {"rec_yds": ("mu_rec_yds", "receiving_yards"), "rec": ("mu_rec", "receptions"),
              "rush_yds": ("mu_rush_yds", "rushing_yards"), "pass_yds": ("mu_pass_yds", "passing_yards")}
QS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


# Conteos extra para la calculadora (H24): media predicha → stat real
EXTRA_STATS = {"tgt": ("exp_tgt", "targets"), "car": ("exp_carries", "carries"), "att": ("mu_att", "attempts")}


def fit_ratio_dists(df: pl.DataFrame, bins: int = 6, spec: dict | None = None) -> dict[str, dict]:
    """Para cada stat: cortes de la media predicha y, por tramo, muestras de real/predicho."""
    out = {}
    for stat, (mu, act) in (spec or YARD_STATS).items():
        d = df.filter(pl.col(mu).is_not_null() & (pl.col(mu) > 0.5) & pl.col(act).is_not_null())
        m, a = d[mu].to_numpy(), d[act].to_numpy().astype(float)
        edges = np.quantile(m, np.linspace(0, 1, bins + 1)[1:-1])
        idx = np.searchsorted(edges, m)
        out[stat] = {"edges": edges, "ratios": [np.sort(a[idx == k] / m[idx == k]) for k in range(bins)]}
    return out


def quantiles(mu: np.ndarray, dist: dict) -> np.ndarray:
    idx = np.searchsorted(dist["edges"], mu)
    return np.stack([np.quantile(dist["ratios"][k], QS) * m for k, m in zip(idx, mu)])


# Calibración de P(over) (logística sobre el logit del modelo; ajustada 2016-2023 con línea = mediana
# de los últimos 8 partidos). El modelo crudo es algo sobreconfiado: b < 1 encoge hacia 50%.
PROB_CAL = {k: tuple(round(x, 3) for x in v) for k, v in {"rec_yds": [-0.0672803986474138, 0.8199191098202403], "rec": [-0.07974292395187164, 0.8208933744257831], "rush_yds": [-0.010221521793904823, 0.8448834012767966], "pass_yds": [-0.004217762065514226, 0.9246646454606422],
    **{"tgt": [-0.0938381136901577, 0.8173342053003068], "car": [-0.025557859119993174, 0.814323411014094], "att": [-0.015302044202198335, 0.8469018463486471]}}.items()}
LINE_MIN = {"rec_yds": 15, "rec": 1.5, "rush_yds": 15, "pass_yds": 150}   # sin línea si el jugador produce menos


def calibrar(p: np.ndarray, stat: str) -> np.ndarray:
    a, b = PROB_CAL[stat]
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return 1 / (1 + np.exp(-(a + b * np.log(p / (1 - p)))))


def prob_over(mu: float, line: float, dist: dict) -> float:
    k = int(np.searchsorted(dist["edges"], mu))
    r = dist["ratios"][k]
    return float(1 - np.searchsorted(r, line / mu, side="right") / len(r))
