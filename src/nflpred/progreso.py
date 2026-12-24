"""Progreso de los modelos: lo usan notebooks/progreso_modelo.ipynb y el dashboard local.

    resumen()                 indicadores de la prueba en vivo
    en_vivo_por_semana()      cada semana: modelos contra el mercado
    backtest_por_temporada()  2010-2026: Elo, Elo+QB y mercado (log loss, aciertos, ATS)
    calibracion()             probabilidad predicha contra frecuencia real
    proxima_semana()          partidos, puntos y props guardados de la semana a jugar
    bitacora()                hipótesis probadas y su estado (reports/bitacora.json)
"""
from __future__ import annotations

import glob
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from nflpred import panel
from nflpred.evaluate import backtest as bt
from nflpred.evaluate import metrics

ROOT = Path(__file__).resolve().parents[2]
TEMPORADA = panel.TEMPORADA


# ---------------------------------------------------------------------------
# Prueba en vivo
# ---------------------------------------------------------------------------
def _vivo_partidos(season: int = TEMPORADA) -> pl.DataFrame:
    """Predicciones de partidos guardadas antes del kickoff, unidas a su resultado."""
    s = pl.read_parquet(panel.RAW / "schedules.parquet").filter(pl.col("season") == season)
    rows = []
    for model in panel.MODELOS_VIVO:
        files = sorted(glob.glob(str(panel._pred_dir(season) / f"semana_*_{model}.csv")))
        if not files:
            continue
        p = pl.concat([pl.read_csv(f) for f in files], how="diagonal_relaxed").filter(pl.col("antes_del_kickoff"))
        rows.append(p.with_columns(pl.lit(model).alias("modelo")).select(
            "modelo", "game_id", "home_team", "away_team", "elo_prob_home", "elo_spread_home",
            "mercado_prob_home", "mercado_spread_home", "pick_ats"))
    if not rows:
        return pl.DataFrame()
    return (pl.concat(rows).join(s.select("game_id", "week", "result"), on="game_id")
            .filter(pl.col("result").is_not_null()))


def en_vivo_por_semana(season: int = TEMPORADA) -> pl.DataFrame:
    """Una fila por semana y modelo (incluye 'mercado'): partidos, aciertos, log loss, ATS."""
    d = _vivo_partidos(season)
    if d.is_empty():
        return pl.DataFrame()
    out = []
    for (model, wk), x in d.filter(pl.col("result") != 0).group_by("modelo", "week"):
        y = (x["result"].to_numpy() > 0).astype(float)
        ats = x.filter(pl.col("result") != pl.col("mercado_spread_home"))
        out.append({"semana": wk, "modelo": model, "partidos": x.height,
                    "aciertos": int(((x["elo_prob_home"].to_numpy() > 0.5) == (y == 1)).sum()),
                    "log_loss": metrics.log_loss(x["elo_prob_home"].to_numpy(), y),
                    "ats_aciertos": int(((ats["pick_ats"] == ats["home_team"]) ==
                                         (ats["result"] > ats["mercado_spread_home"])).sum()) if ats.height else 0,
                    "ats_partidos": ats.height})
        if model == "elo_qb":
            out.append({"semana": wk, "modelo": "mercado", "partidos": x.height,
                        "aciertos": int(((x["mercado_prob_home"].to_numpy() > 0.5) == (y == 1)).sum()),
                        "log_loss": metrics.log_loss(x["mercado_prob_home"].to_numpy(), y),
                        "ats_aciertos": None, "ats_partidos": None})
    return pl.DataFrame(out).sort("semana", "modelo")


def resumen(season: int = TEMPORADA) -> dict:
    """Indicadores de la temporada en vivo (lo guardado antes de cada kickoff)."""
    ev = panel.evaluar_en_vivo(season)
    r: dict = {"semana_actual": panel.semana_actual(season)}
    w = en_vivo_por_semana(season)
    if not w.is_empty():
        def tot(m):
            x = w.filter(pl.col("modelo") == m)
            n = int(x["partidos"].sum())
            return {"partidos": n, "aciertos": int(x["aciertos"].sum()),
                    "log_loss": float((x["log_loss"] * x["partidos"]).sum() / n),
                    "ats_aciertos": int(x["ats_aciertos"].fill_null(0).sum()),
                    "ats_partidos": int(x["ats_partidos"].fill_null(0).sum())}
        mods = set(w["modelo"].to_list())
        r.update({"modelo": tot("elo_qb"), "elo_base": tot("elo"), "mercado": tot("mercado"),
                  **{m: tot(m) for m in ("kalman", "combinado") if m in mods},
                  "semanas_evaluadas": sorted(w["semana"].unique().to_list())})
    if "puntos" in ev:
        t = ev["puntos"].filter(pl.col("semana") == "total").row(0, named=True)
        r["puntos"] = t
    if "props" in ev:
        r["props"] = ev["props"].to_dicts()
    return r


# ---------------------------------------------------------------------------
# Backtest histórico
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _backtest_juegos() -> pl.DataFrame:
    s = bt.load_schedules()
    p0 = bt.load_params()
    p, qp = bt.load_qb_model()
    a = bt.evaluate(s, p0).select("game_id", pl.col("elo_prob_home").alias("p_elo"),
                                  pl.col("elo_spread_home").alias("s_elo"))
    b = bt.evaluate(s, p, qp).select("game_id", "season", "week", "game_type", "result", "spread_line",
                                     "mkt_prob_home", pl.col("elo_prob_home").alias("p_qb"),
                                     pl.col("elo_spread_home").alias("s_qb"))
    return b.join(a, on="game_id").filter((pl.col("season") >= 2010) & pl.col("result").is_not_null())


def backtest_por_temporada() -> pl.DataFrame:
    """Por temporada: log loss, % aciertos y % contra el spread de Elo, Elo+QB y mercado.
    Parámetros elegidos con 2010-2024; 2025 = validación; 2026 = prueba + vivo."""
    d = _backtest_juegos().filter(pl.col("result") != 0)
    rows = []
    for (season,), x in d.group_by("season"):
        y = (x["result"].to_numpy() > 0).astype(float)
        m = x.filter(pl.col("mkt_prob_home").is_not_null())
        ym = (m["result"].to_numpy() > 0).astype(float)
        a = x.filter(pl.col("spread_line").is_not_null() & (pl.col("result") != pl.col("spread_line")))
        row = {"temporada": season, "partidos": x.height,
               "ventana": "entrenamiento" if season <= 2024 else "validación" if season == 2025 else "prueba/vivo"}
        for name, pc, sc in (("elo", "p_elo", "s_elo"), ("elo_qb", "p_qb", "s_qb")):
            row[f"log_loss_{name}"] = metrics.log_loss(x[pc].to_numpy(), y)
            row[f"aciertos_{name}"] = metrics.accuracy(x[pc].to_numpy(), y)
            row[f"ats_{name}"] = float(((a[sc] > a["spread_line"]) == (a["result"] > a["spread_line"])).mean())
        row["log_loss_mercado"] = metrics.log_loss(m["mkt_prob_home"].to_numpy(), ym)
        row["aciertos_mercado"] = metrics.accuracy(m["mkt_prob_home"].to_numpy(), ym)
        rows.append(row)
    return pl.DataFrame(rows).sort("temporada")


def calibracion(desde: int = 2010, hasta: int = 2025, bins: int = 10) -> pl.DataFrame:
    """Por tramo de probabilidad predicha para el local: promedio predicho y frecuencia real."""
    d = _backtest_juegos().filter(pl.col("season").is_between(desde, hasta) & (pl.col("result") != 0))
    out = []
    for name, col in (("elo_qb", "p_qb"), ("mercado", "mkt_prob_home")):
        x = d.filter(pl.col(col).is_not_null()).with_columns(
            (pl.col(col) * bins).floor().clip(0, bins - 1).alias("b"), (pl.col("result") > 0).cast(pl.Float64).alias("y"))
        g = x.group_by("b").agg(pl.len().alias("n"), pl.col(col).mean().alias("predicha"),
                                pl.col("y").mean().alias("real")).sort("b")
        out.append(g.with_columns(pl.lit(name).alias("modelo")))
    return pl.concat(out).select("modelo", "b", "n", "predicha", "real")


# ---------------------------------------------------------------------------
# Próxima semana y bitácora
# ---------------------------------------------------------------------------
def proxima_semana(season: int = TEMPORADA, top_props: int = 3) -> dict:
    wk = panel.semana_actual(season)
    out: dict = {"semana": wk}
    d = panel._pred_dir(season)
    f = d / f"semana_{wk:02d}_elo_qb.csv"
    if f.exists():
        out["partidos"] = panel.tabla_partidos(pl.read_csv(f), season, wk)
    fp = d / f"semana_{wk:02d}_puntos.csv"
    if fp.exists():
        out["puntos"] = panel.tabla_puntos(pl.read_csv(fp))
    props = panel._ultimos_props(wk, season, antes_de_kickoff=False)
    if props is not None:
        c = panel._c
        qbs = props.filter(pl.col("position") == "QB").select(
            "team", "opp", "nombre", c(props, "pass_yds_media", "yds_pase_esperado"), c(props, "pass_yds_prom", "yds_pase_prom"),
            c(props, "pass_yds_p10", "yds_pase_p10"), c(props, "pass_yds_p90", "yds_pase_p90"),
            c(props, "pass_td_esp", "td_pase_esperado"), c(props, "p_pase_td_2mas", "p_2mas_td_pase"),
            c(props, "rush_yds_media", "yds_tierra_esperado"), c(props, "p_anytime_td", "p_anota_td"))
        rec = (props.filter(pl.col("position").is_in(["WR", "TE"])).sort("rec_yds_media", descending=True)
               .group_by("team", maintain_order=True).head(top_props)
               .select("team", "opp", "nombre", "position", "targets_esp",
                       c(props, "rec_yds_media", "yds_rec_esperado"), c(props, "rec_yds_prom", "yds_rec_prom"),
                       c(props, "rec_yds_p10", "yds_rec_p10"), c(props, "rec_yds_p90", "yds_rec_p90"),
                       c(props, "rec_media", "recepciones_esperado"), c(props, "rec_prom", "recepciones_prom"),
                       c(props, "p_anytime_td", "p_anota_td"), "practice_status")
               .sort("team"))
        rbs = (props.filter(pl.col("position") == "RB").sort("acarreos_esp", descending=True)
               .group_by("team", maintain_order=True).head(2)
               .select("team", "opp", "nombre", "acarreos_esp",
                       c(props, "rush_yds_media", "yds_tierra_esperado"), c(props, "rush_yds_prom", "yds_tierra_prom"),
                       c(props, "rush_yds_p10", "yds_tierra_p10"), c(props, "rush_yds_p90", "yds_tierra_p90"),
                       c(props, "rec_yds_media", "yds_rec_esperado"), c(props, "rec_media", "recepciones_esperado"),
                       c(props, "p_anytime_td", "p_anota_td"), "practice_status")
               .sort("team"))
        out["props_qb"], out["props_receptores"], out["props_corredores"] = qbs.sort("team"), rec, rbs
    return out


def eficiencia(season: int = TEMPORADA) -> pl.DataFrame:
    """Ranking por eficiencia (Kalman): ofensiva sin QB y defensiva, EPA/jugada (+ = mejor)."""
    from nflpred.team import kalman
    return kalman.current_ratings(season)


def simulacion(season: int = TEMPORADA) -> dict | None:
    """Última simulación guardada (reports/simulacion_<temporada>.csv), si existe."""
    f = ROOT / "reports" / f"simulacion_{season}.csv"
    if not f.exists():
        return None
    df = pl.read_csv(f)
    nota = ""
    meta = ROOT / "reports" / f"simulacion_{season}.json"
    if meta.exists():
        nota = json.loads(meta.read_text(encoding="utf-8")).get("nota", "")
    gen = json.loads(meta.read_text(encoding="utf-8")).get("generado", "") if meta.exists() else ""
    return {"cols": df.columns, "rows": [list(r) for r in df.iter_rows()], "nota": nota, "generado": gen}


def bitacora() -> pl.DataFrame:
    data = json.loads((ROOT / "reports" / "bitacora.json").read_text(encoding="utf-8"))
    return pl.DataFrame([{k: e.get(k, "") for k in
                          ("id", "fecha", "area", "hipotesis", "prueba", "resultado", "estado", "nota")} for e in data])
