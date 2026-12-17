"""Valor de WR, TE y RB, y ajuste del equipo cuando faltan.

Idea (misma lógica que qb.py):
  aporte de un jugador = volumen esperado × (eficiencia − reemplazo)
    volumen    = targets y acarreos por partido (promedio reciente)
    eficiencia = EPA por target / por acarreo, encogida hacia el nivel de reemplazo
                 de su posición cuando tiene pocas jugadas
  aporte del equipo hoy = Σ aportes de los WR/TE/RB que juegan
  ajuste = c · (aporte de hoy − aporte habitual del equipo)

Estos mismos dos números (volumen y eficiencia por jugador) son la base de los props.

Niveles de reemplazo: EPA por oportunidad de jugadores con poco volumen en la
temporada (<40 targets, <60 acarreos), medidos SOLO con 2010-2024.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import polars as pl

from nflpred.teams import normalize

RAW = Path(__file__).resolve().parents[3] / "data" / "raw"
POSITIONS = ("WR", "TE", "RB")

REPL_REC = {"WR": 0.052, "TE": 0.115, "RB": -0.016}   # EPA por target
REPL_RUSH = {"WR": 0.05, "TE": 0.05, "RB": -0.093}    # EPA por acarreo (WR/TE: muestra chica, valor conservador)


@dataclass
class SkillParams:
    # Valores calibrados con 2010-2024 (ver reports/skill_players.md)
    m_rec: float = 240.0    # targets que "pesa" el prior de reemplazo
    m_rush: float = 50.0    # acarreos que "pesa" el prior de reemplazo
    decay: float = 0.98     # λ por partido jugado (eficiencia y volumen)
    team_mem: float = 0.95  # memoria del aporte habitual del equipo
    c: float = 0.5          # escala del ajuste (0 = sin ajuste)

    def to_dict(self) -> dict:
        return asdict(self)


def player_games(pbp: pl.DataFrame | None = None) -> pl.DataFrame:
    """Targets, acarreos y EPA por jugador (WR/TE/RB), equipo y partido."""
    if pbp is None:
        pbp = pl.read_parquet(RAW / "pbp.parquet", columns=[
            "game_id", "posteam", "pass_attempt", "rush_attempt", "receiver_player_id",
            "rusher_player_id", "epa", "qb_scramble", "two_point_attempt"])
    pos = (pl.read_parquet(RAW / "players.parquet", columns=["gsis_id", "position"])
           .with_columns(pl.col("position").replace({"FB": "RB"})))
    p = pbp.filter((pl.col("two_point_attempt") == 0) & pl.col("epa").is_not_null())
    rec = (p.filter((pl.col("pass_attempt") == 1) & pl.col("receiver_player_id").is_not_null())
           .group_by("game_id", "posteam", pl.col("receiver_player_id").alias("pid"))
           .agg(pl.len().alias("tgt"), pl.col("epa").sum().alias("rec_epa")))
    rush = (p.filter((pl.col("rush_attempt") == 1) & (pl.col("qb_scramble") == 0) & pl.col("rusher_player_id").is_not_null())
            .group_by("game_id", "posteam", pl.col("rusher_player_id").alias("pid"))
            .agg(pl.len().alias("car"), pl.col("epa").sum().alias("rush_epa")))
    return (rec.join(rush, on=["game_id", "posteam", "pid"], how="full", coalesce=True)
            .fill_null(0)
            .join(pos, left_on="pid", right_on="gsis_id")
            .filter(pl.col("position").is_in(POSITIONS)))


class SkillState:
    """Estado walk-forward por jugador: eficiencia y volumen con decaimiento."""

    def __init__(self, p: SkillParams):
        self.p = p
        self.s: dict[str, list[float]] = {}  # pid -> [S_rec, N_rec, S_rush, N_rush, V_tgt, V_car, G]
        self.pos: dict[str, str] = {}

    def contribution(self, pid: str) -> float:
        st = self.s.get(pid)
        if st is None:
            return 0.0  # jugador nuevo = nivel de reemplazo
        pos, p = self.pos[pid], self.p
        rr, ru = REPL_REC[pos], REPL_RUSH[pos]
        v_rec = (st[0] + p.m_rec * rr) / (st[1] + p.m_rec)
        v_rush = (st[2] + p.m_rush * ru) / (st[3] + p.m_rush)
        tgt_pg, car_pg = st[4] / st[6], st[5] / st[6]
        return tgt_pg * (v_rec - rr) + car_pg * (v_rush - ru)

    def update(self, pid: str, pos: str, tgt: int, rec_epa: float, car: int, rush_epa: float) -> None:
        d = self.p.decay
        st = self.s.setdefault(pid, [0.0] * 7)
        self.pos[pid] = pos
        for i, x in enumerate((rec_epa, tgt, rush_epa, car, tgt, car, 1.0)):
            st[i] = d * st[i] + x


def adjustments(sched: pl.DataFrame, pg: pl.DataFrame, p: SkillParams,
                expected: dict[tuple[str, str], list[str]] | None = None) -> pl.DataFrame:
    """Ajuste en puntos (perspectiva local) por disponibilidad de WR/TE/RB.

    Partidos jugados: cuentan los jugadores que tuvieron al menos un target o acarreo.
    Partidos futuros: `expected[(game_id, team)]` = lista de jugadores esperados
    (rotación reciente menos los reportados Out/Doubtful); sin ella, ajuste 0.
    """
    by_game: dict[str, list[tuple]] = {}
    for r in pg.select("game_id", "posteam", "pid", "position", "tgt", "rec_epa", "car", "rush_epa").iter_rows():
        by_game.setdefault(r[0], []).append(r[1:])

    state = SkillState(p)
    usual: dict[str, float] = {}
    rows = []
    g = normalize(sched).sort(["season", "gameday", "gametime", "game_id"])
    for gid, home, away in g.select("game_id", "home_team", "away_team").iter_rows():
        plays = by_game.get(gid)
        today = {}
        for team in (home, away):
            if plays is not None:
                ids = [r[1] for r in plays if r[0] == team]
            elif expected is not None and (gid, team) in expected:
                ids = expected[(gid, team)]
            else:
                ids = None
            today[team] = None if ids is None else sum(state.contribution(i) for i in ids)

        def adj(team: str) -> float:
            if today[team] is None:
                return 0.0
            return p.c * (today[team] - usual.get(team, today[team]))

        rows.append({"game_id": gid, "skill_home": today[home], "skill_away": today[away],
                     "skill_adj_home_pts": adj(home) - adj(away)})

        if plays is None:
            continue
        for team in (home, away):
            if today[team] is not None:
                usual[team] = p.team_mem * usual.get(team, today[team]) + (1 - p.team_mem) * today[team]
        for team, pid, pos, tgt, rec_epa, car, rush_epa in plays:
            state.update(pid, pos, tgt, rec_epa, car, rush_epa)
    return pl.DataFrame(rows, schema={"game_id": pl.String, "skill_home": pl.Float64,
                                      "skill_away": pl.Float64, "skill_adj_home_pts": pl.Float64})
