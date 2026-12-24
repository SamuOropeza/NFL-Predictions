"""Elo de equipos (baseline).

Idea: cada equipo tiene un número. Antes del partido, la diferencia de números
(+ localía + descanso) da la probabilidad de ganar. Después, el ganador le "quita"
puntos al perdedor: más puntos si la victoria fue sorpresiva o por mucho margen.

    P(local gana) = 1 / (1 + 10^(-d/400)),   d = Elo_local - Elo_visita + localía + descanso
    spread_local  = d / elo_por_punto
    Elo_nuevo     = Elo + K · mult_margen · (resultado - P)

Entre temporadas cada rating regresa una fracción hacia la media (plantillas cambian).
Solo usa información previa a cada partido: la predicción se guarda ANTES de actualizar.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import polars as pl

# Mudanzas de franquicia: el rating viaja con el equipo
FRANCHISE = {"STL": "LA", "SD": "LAC", "OAK": "LV"}
PLAYOFFS = {"WC", "DIV", "CON", "SB"}


@dataclass
class EloParams:
    k: float = 20.0             # velocidad de aprendizaje
    home: float = 48.0          # ventaja de local en puntos Elo
    regress: float = 1 / 3      # fracción que regresa a la media entre temporadas
    rest: float = 0.0           # Elo por día de diferencia de descanso (recortado a ±7)
    playoff_mult: float = 1.2   # en playoffs las diferencias de calidad pesan más
    elo_per_point: float = 25.0 # conversión Elo -> puntos de spread
    mean: float = 1505.0
    regress_new_coach: float | None = None  # H21: regresión distinta si el equipo estrena head coach

    def to_dict(self) -> dict:
        return asdict(self)


def win_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def _mov_mult(margin: float, winner_diff: float) -> float:
    """Multiplicador por margen (FiveThirtyEight): crece con el margen, pero menos
    si ganó el favorito, para no inflar ratings de equipos ya fuertes."""
    if margin == 0:
        return 1.0
    return math.log(abs(margin) + 1.0) * 2.2 / (winner_diff * 0.001 + 2.2)


def run(games: pl.DataFrame, p: EloParams = EloParams()) -> tuple[pl.DataFrame, dict[str, float]]:
    """Recorre los partidos en orden cronológico.

    `games` = schedules de nflverse. Partidos sin resultado se predicen con los
    ratings actuales y no actualizan nada.
    Si `games` trae la columna `adj_home_pts` (p. ej. ajuste por QB), se suma a la
    diferencia en puntos antes de predecir y también cuenta en la actualización:
    perder con un suplente castiga menos el rating del equipo.
    Devuelve (predicciones por partido, ratings finales).
    """
    g = games.sort(["season", "gameday", "gametime", "game_id"])
    has_adj = "adj_home_pts" in g.columns
    ratings: dict[str, float] = {}
    seen_season: dict[str, int] = {}
    seen_coach: dict[str, str | None] = {}
    has_coach = "home_coach" in g.columns
    rows = []

    for r in g.iter_rows(named=True):
        h = FRANCHISE.get(r["home_team"], r["home_team"])
        a = FRANCHISE.get(r["away_team"], r["away_team"])
        # regresión a la media en el primer partido de cada equipo en la temporada
        for t, side in ((h, "home"), (a, "away")):
            coach = r[f"{side}_coach"] if has_coach else None
            if t in ratings and seen_season.get(t) != r["season"]:
                k = p.regress
                if p.regress_new_coach is not None and has_coach and coach != seen_coach.get(t):
                    k = p.regress_new_coach
                ratings[t] = p.mean + (1 - k) * (ratings[t] - p.mean)
            seen_season[t] = r["season"]
            seen_coach[t] = coach
        eh, ea = ratings.get(h, p.mean), ratings.get(a, p.mean)

        hfa = 0.0 if r["location"] == "Neutral" else p.home
        rest = 0.0
        if r["home_rest"] is not None and r["away_rest"] is not None:
            rest = p.rest * max(-7, min(7, r["home_rest"] - r["away_rest"]))
        diff = eh - ea + hfa + rest
        if has_adj and r["adj_home_pts"] is not None:
            diff += r["adj_home_pts"] * p.elo_per_point
        if r["game_type"] in PLAYOFFS:
            diff *= p.playoff_mult

        prob = win_prob(diff)
        rows.append({
            "game_id": r["game_id"],
            "elo_home_pre": eh,
            "elo_away_pre": ea,
            "elo_diff": diff,
            "elo_prob_home": prob,
            "elo_spread_home": diff / p.elo_per_point,
        })

        res = r["result"]  # puntos local - visita
        if res is None:
            continue
        outcome = 1.0 if res > 0 else 0.0 if res < 0 else 0.5
        winner_diff = diff if res > 0 else -diff
        shift = p.k * _mov_mult(res, winner_diff) * (outcome - prob)
        ratings[h] = eh + shift
        ratings[a] = ea - shift

    return pl.DataFrame(rows), ratings
