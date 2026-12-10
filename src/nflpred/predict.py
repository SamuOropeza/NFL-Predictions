"""Pipeline semanal: predice una semana con los ratings actualizados y la guarda
en predictions/<temporada>/semana_XX_elo.csv ANTES del kickoff.

    cd src
    python -m nflpred.predict --week 14

El archivo no se sobrescribe (es la bitácora de la prueba en vivo); usa --force
solo si corriste antes de tiempo por error y ningún partido ha empezado.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl

from nflpred.evaluate import backtest as bt
from nflpred.team import elo

ET = ZoneInfo("America/New_York")  # horarios de nflverse están en hora del Este


def _kickoff(gameday: str, gametime: str) -> datetime:
    return datetime.fromisoformat(f"{gameday}T{gametime}").replace(tzinfo=ET)


def predict_week(season: int, week: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    sched = bt.load_schedules()
    p = bt.load_params()
    # Solo partidos ANTERIORES a la semana a predecir actualizan ratings.
    hist = sched.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") < week)))
    target = sched.filter((pl.col("season") == season) & (pl.col("week") == week))
    if target.filter(pl.col("result").is_not_null()).height and hist.filter(pl.col("result").is_null()).height:
        raise SystemExit("Hay partidos previos sin resultado: actualiza los datos primero.")

    preds, ratings = elo.run(pl.concat([hist, target.with_columns(pl.lit(None).cast(pl.Float64).alias("result"))],
                                       how="diagonal_relaxed"), p)
    now = datetime.now(ET)
    out = (
        target.join(preds, on="game_id")
        .with_columns(
            pl.struct("gameday", "gametime")
              .map_elements(lambda r: _kickoff(r["gameday"], r["gametime"]).isoformat(), return_dtype=pl.String)
              .alias("kickoff_et"),
            (1 - pl.col("elo_prob_home")).alias("elo_prob_away"),
            (pl.col("elo_prob_home") - pl.col("mkt_prob_home")).alias("ventaja_vs_mercado"),
            pl.when(pl.col("elo_spread_home") > pl.col("spread_line"))
              .then(pl.col("home_team")).otherwise(pl.col("away_team")).alias("pick_ats"),
        )
        .with_columns(
            pl.col("kickoff_et").map_elements(lambda k: datetime.fromisoformat(k) > now, return_dtype=pl.Boolean)
              .alias("antes_del_kickoff"),
            pl.lit(now.isoformat(timespec="seconds")).alias("generado_et"),
        )
        .select(
            "game_id", "kickoff_et", "away_team", "home_team",
            pl.col("elo_away_pre").round(1), pl.col("elo_home_pre").round(1),
            pl.col("elo_prob_away").round(4), pl.col("elo_prob_home").round(4),
            pl.col("elo_spread_home").round(2).alias("elo_spread_home"),
            pl.col("spread_line").alias("mercado_spread_home"),
            pl.col("mkt_prob_home").round(4).alias("mercado_prob_home"),
            pl.col("ventaja_vs_mercado").round(4),
            "pick_ats", "antes_del_kickoff", "generado_et",
        )
        .sort("kickoff_et")
    )
    table = (
        pl.DataFrame({"equipo": list(ratings), "elo": list(ratings.values())})
        .sort("elo", descending=True)
        .with_row_index("rank", offset=1)
        .with_columns(pl.col("elo").round(1))
    )
    return out, table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    out, table = predict_week(a.season, a.week)
    d = bt.ROOT / "predictions" / str(a.season)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"semana_{a.week:02d}_elo.csv"
    if f.exists() and not a.force:
        raise SystemExit(f"{f.name} ya existe: no se sobrescribe la bitácora en vivo.")
    out.write_csv(f)
    table.write_csv(d / f"ratings_elo_antes_semana_{a.week:02d}.csv")
    late = out.filter(~pl.col("antes_del_kickoff")).height
    print(f"Guardado {f.relative_to(bt.ROOT)} ({out.height} partidos"
          + (f", {late} ya habían empezado: no cuentan para la prueba en vivo" if late else "") + ")")
    with pl.Config(tbl_rows=20, tbl_cols=12, tbl_width_chars=160):
        print(out.select("away_team", "home_team", "elo_prob_home", "elo_spread_home",
                         "mercado_spread_home", "mercado_prob_home", "pick_ats"))
