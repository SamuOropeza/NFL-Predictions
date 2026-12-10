"""Funciones del panel semanal (las usa notebooks/panel_semanal.ipynb).

Flujo típico de una semana:
    actualizar_datos()          # baja lo nuevo de 2026 (conserva el historial)
    semana = semana_actual()     # primera semana con partidos sin jugar
    predecir_partidos(semana)    # ganador / spread, guardado antes del kickoff
    predecir_props(semana)       # props de jugadores
    ver_partido("MIN", "NE")     # todo de un partido: predicción, props y, si ya se jugó, resultado
    ver_jugador("Jefferson")     # últimos partidos y próximos props de un jugador
    evaluar_en_vivo()            # cómo vamos contra el resultado y el mercado
"""
from __future__ import annotations

import glob
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nflpred import predict, predict_props
from nflpred.evaluate import metrics
from nflpred.ingest import nflverse

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ET = ZoneInfo("America/New_York")
TEMPORADA = 2026
ACTUALIZABLES = ["schedules", "pbp", "player_stats", "injuries", "rosters_weekly", "depth_charts"]


def _pred_dir(season: int) -> Path:
    return ROOT / "predictions" / str(season)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def actualizar_datos(season: int = TEMPORADA, datasets: list[str] = ACTUALIZABLES) -> None:
    """Descarga solo la temporada indicada y la mezcla con el historial."""
    for name in datasets:
        nflverse.download(name, [season])
        print(f"ok  {name}")
    s = pl.read_parquet(RAW / "schedules.parquet").filter(pl.col("season") == season)
    jugados = s.filter(pl.col("result").is_not_null())
    print(f"\nÚltimo partido con resultado: semana {jugados['week'].max()} "
          f"({jugados.height} de {s.height} partidos de {season} jugados)")


def semana_actual(season: int = TEMPORADA) -> int:
    """Primera semana con algún partido sin resultado."""
    s = pl.read_parquet(RAW / "schedules.parquet").filter(
        (pl.col("season") == season) & pl.col("result").is_null())
    return int(s["week"].min())


def calendario(week: int, season: int = TEMPORADA) -> pl.DataFrame:
    return (pl.read_parquet(RAW / "schedules.parquet")
            .filter((pl.col("season") == season) & (pl.col("week") == week))
            .select("game_id", "gameday", "gametime", "away_team", "home_team", "away_qb_name", "home_qb_name",
                    "spread_line", "total_line", "away_score", "home_score")
            .sort("gameday", "gametime"))


# ---------------------------------------------------------------------------
# Predicciones
# ---------------------------------------------------------------------------
def predecir_partidos(week: int, season: int = TEMPORADA, guardar: bool = True) -> pl.DataFrame:
    """Elo + QB (principal) y Elo base. Si ya existe el archivo de esa semana no se
    sobrescribe (es la bitácora en vivo): se muestra lo que ya estaba guardado."""
    out = {}
    for model in predict.MODELS:
        f = _pred_dir(season) / f"semana_{week:02d}_{model}.csv"
        if f.exists():
            df = pl.read_csv(f)
            print(f"{f.name}: ya existía (guardado {df['generado_et'][0]}), se muestra sin cambios")
        else:
            df, table = predict.predict_week(season, week, model)
            if guardar:
                f.parent.mkdir(parents=True, exist_ok=True)
                df.write_csv(f)
                table.write_csv(f.parent / f"ratings_{model}_antes_semana_{week:02d}.csv")
                print(f"{f.name}: guardado")
        out[model] = df
    m = out["elo_qb"]
    return m.select(
        "kickoff_et", "away_team", "home_team", "away_qb_name", "home_qb_name",
        (pl.col("elo_prob_home") * 100).round(1).alias("modelo_%_local"),
        (pl.col("mercado_prob_home") * 100).round(1).alias("mercado_%_local"),
        pl.col("elo_spread_home").alias("modelo_spread_local"),
        pl.col("mercado_spread_home").alias("mercado_spread_local"),
        "ajuste_qb_pts_local", "pick_ats",
    )


def predecir_props(week: int, season: int = TEMPORADA, guardar: bool = True) -> pl.DataFrame:
    """Corre los props con el roster y reporte de lesiones más recientes.
    Cada corrida se guarda aparte con fecha y hora."""
    df = predict_props.run(season, week)
    if guardar:
        stamp = datetime.now(ET).strftime("%Y%m%d-%H%M")
        f = _pred_dir(season) / f"props_semana_{week:02d}_{stamp}.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        df.write_csv(f)
        print(f"{f.name}: {df.height} jugadores")
    return df


def _ultimos_props(week: int, season: int, antes_de_kickoff: bool) -> pl.DataFrame | None:
    """Une las corridas de props de una semana: por partido, la última corrida
    (si `antes_de_kickoff`, la última anterior a su kickoff)."""
    files = sorted(glob.glob(str(_pred_dir(season) / f"props_semana_{week:02d}_*.csv")))
    if not files:
        return None
    df = pl.concat([pl.read_csv(f, infer_schema_length=None) for f in files], how="diagonal_relaxed")
    # archivos viejos traen NaN en vez de vacío (NaN pasa cualquier filtro ">=" en polars)
    df = df.with_columns(pl.col(pl.Float64).fill_nan(None))
    if antes_de_kickoff:
        df = df.filter(pl.col("antes_del_kickoff"))
    if df.is_empty():
        return None
    last = df.group_by("game_id").agg(pl.col("generado_et").max())
    return df.join(last, on=["game_id", "generado_et"])


# ---------------------------------------------------------------------------
# Consultas
# ---------------------------------------------------------------------------
def _buscar_partido(eq1: str, eq2: str | None, week: int | None, season: int) -> dict:
    s = pl.read_parquet(RAW / "schedules.parquet").filter(pl.col("season") == season)
    eq1 = eq1.upper()
    f = (pl.col("home_team") == eq1) | (pl.col("away_team") == eq1)
    if eq2:
        eq2 = eq2.upper()
        f = f & ((pl.col("home_team") == eq2) | (pl.col("away_team") == eq2))
    s = s.filter(f)
    if week is not None:
        s = s.filter(pl.col("week") == week)
    elif s.filter(pl.col("result").is_null()).height:
        s = s.filter(pl.col("result").is_null()).sort("week").head(1)   # el próximo
    else:
        s = s.sort("week").tail(1)                                     # el último
    if s.is_empty():
        raise ValueError("No encontré ese partido. Usa abreviaturas: MIN, NE, KC, LA, LAC...")
    return s.row(0, named=True)


def ver_partido(eq1: str, eq2: str | None = None, week: int | None = None,
                season: int = TEMPORADA, top: int = 6) -> dict[str, pl.DataFrame]:
    """Todo de un partido. Sin `week`, toma el próximo partido de esos equipos.

    Devuelve tablas: 'partido' (predicción y mercado), 'props' (jugadores principales)
    y, si ya se jugó, 'resultado' y 'box_score' (real vs predicho)."""
    g = _buscar_partido(eq1, eq2, week, season)
    gid, wk = g["game_id"], g["week"]
    print(f"{g['away_team']} @ {g['home_team']} · semana {wk} · {g['gameday']} {g['gametime']} ET · {g['stadium']}")
    print(f"QBs: {g['away_qb_name']} vs {g['home_qb_name']} · spread local {g['spread_line']} · total {g['total_line']}")
    out: dict[str, pl.DataFrame] = {}

    f = _pred_dir(season) / f"semana_{wk:02d}_elo_qb.csv"
    if f.exists():
        p = pl.read_csv(f).filter(pl.col("game_id") == gid)
        out["partido"] = p.select(
            "away_team", "home_team",
            (pl.col("elo_prob_away") * 100).round(1).alias("modelo_%_visita"),
            (pl.col("elo_prob_home") * 100).round(1).alias("modelo_%_local"),
            (pl.col("mercado_prob_home") * 100).round(1).alias("mercado_%_local"),
            "elo_spread_home", "mercado_spread_home", "ajuste_qb_pts_local", "pick_ats", "generado_et")
    else:
        print(f"(sin predicción de partido guardada para la semana {wk}: corre predecir_partidos({wk}))")

    played = g["result"] is not None
    props = _ultimos_props(wk, season, antes_de_kickoff=played)
    if props is not None:
        props = props.filter(pl.col("game_id") == gid)
        out["props"] = (props.with_columns((pl.col("targets_esp") + pl.col("acarreos_esp")).alias("_vol"))
                        .sort("team", "_vol", descending=[False, True])
                        .group_by("team", maintain_order=True).head(top)
                        .select("team", "nombre", "position", "targets_esp", "acarreos_esp",
                                "pass_yds_media", "rec_yds_media", "rec_yds_p10", "rec_yds_p90", "rec_media",
                                "rush_yds_media", "p_anytime_td", "report_status", "practice_status"))
    else:
        print(f"(sin props guardados para la semana {wk}: corre predecir_props({wk}))")

    if played:
        out["resultado"] = pl.DataFrame({
            "equipo": [g["away_team"], g["home_team"]],
            "puntos": [g["away_score"], g["home_score"]],
        })
        box = (pl.read_parquet(RAW / "player_stats.parquet")
               .filter((pl.col("game_id") == gid) & pl.col("position").is_in(["QB", "RB", "WR", "TE", "FB"]))
               .filter((pl.col("attempts") + pl.col("targets") + pl.col("carries")) > 0)
               .select("team", pl.col("player_display_name").alias("nombre"), "position",
                       "completions", "attempts", "passing_yards", "passing_tds", "targets", "receptions",
                       "receiving_yards", "carries", "rushing_yards",
                       (pl.col("rushing_tds") + pl.col("receiving_tds")).alias("tds"), "player_id")
               .sort(pl.col("team"), pl.col("passing_yards") + pl.col("receiving_yards") + pl.col("rushing_yards"),
                     descending=[False, True]))
        if props is not None:
            box = box.join(props.select("player_id", pl.col("rec_yds_media").alias("rec_yds_pred"),
                                        pl.col("rush_yds_media").alias("rush_yds_pred"),
                                        pl.col("pass_yds_media").alias("pass_yds_pred"),
                                        pl.col("p_anytime_td").alias("p_td_pred")),
                           on="player_id", how="left")
        out["box_score"] = box.drop("player_id")
    return out


def ver_jugador(nombre: str, season: int = TEMPORADA, ultimos: int = 6) -> dict[str, pl.DataFrame]:
    """Últimos partidos de un jugador (búsqueda por parte del nombre) y su próximo prop."""
    ps = pl.read_parquet(RAW / "player_stats.parquet")
    m = ps.filter(pl.col("player_display_name").str.to_lowercase().str.contains(nombre.lower())
                  & pl.col("position").is_in(["QB", "RB", "WR", "TE", "FB"]))
    if m.is_empty():
        raise ValueError(f"No encontré a '{nombre}' entre QB/RB/WR/TE")
    # el más reciente y, a igualdad, el de más volumen
    ids = (m.group_by("player_id", "player_display_name")
           .agg(pl.col("season").max(), (pl.col("targets") + pl.col("carries") + pl.col("attempts")).sum().alias("vol"))
           .sort("season", "vol", descending=True))
    if ids.height > 1:
        print("Varios coinciden (usa más del nombre para elegir otro):", ids["player_display_name"].to_list()[:5])
    pid, name = ids["player_id"][0], ids["player_display_name"][0]
    hist = (ps.filter(pl.col("player_id") == pid).sort("season", "week").tail(ultimos)
            .select("season", "week", "team", "opponent_team", "attempts", "passing_yards", "targets", "receptions",
                    "receiving_yards", "carries", "rushing_yards",
                    (pl.col("rushing_tds") + pl.col("receiving_tds") + pl.col("passing_tds")).alias("tds")))
    print(name)
    out = {"ultimos_partidos": hist}
    wk = semana_actual(season)
    props = _ultimos_props(wk, season, antes_de_kickoff=False)
    if props is not None:
        out["proximo_prop"] = props.filter(pl.col("player_id") == pid).select(
            "game_id", "team", "opp", "targets_esp", "acarreos_esp", "pass_yds_media", "rec_yds_media",
            "rec_yds_p10", "rec_yds_p90", "rec_media", "rush_yds_media", "p_anytime_td", "practice_status")
    return out


# ---------------------------------------------------------------------------
# Evaluación en vivo
# ---------------------------------------------------------------------------
def evaluar_en_vivo(season: int = TEMPORADA) -> dict[str, pl.DataFrame]:
    """Compara lo guardado ANTES del kickoff contra lo que pasó."""
    s = metrics.market_prob_home(pl.read_parquet(RAW / "schedules.parquet").filter(pl.col("season") == season))
    out = {}
    rows = []
    for model in predict.MODELS:
        files = sorted(glob.glob(str(_pred_dir(season) / f"semana_*_{model}.csv")))
        if not files:
            continue
        p = pl.concat([pl.read_csv(f) for f in files], how="diagonal_relaxed").filter(pl.col("antes_del_kickoff"))
        d = p.join(s.select("game_id", "week", "result"), on="game_id").filter(
            pl.col("result").is_not_null() & (pl.col("result") != 0))
        if d.is_empty():
            continue
        y = (d["result"].to_numpy() > 0).astype(float)
        for wk in [None] + sorted(d["week"].unique().to_list()):
            dd = d if wk is None else d.filter(pl.col("week") == wk)
            yy = (dd["result"].to_numpy() > 0).astype(float)
            ats = dd.filter(pl.col("result") != pl.col("mercado_spread_home"))
            rows.append({
                "modelo": model, "semana": "total" if wk is None else str(wk), "partidos": dd.height,
                "aciertos_%": round(100 * metrics.accuracy(dd["elo_prob_home"].to_numpy(), yy), 1),
                "mercado_aciertos_%": round(100 * metrics.accuracy(dd["mercado_prob_home"].to_numpy(), yy), 1),
                "log_loss": round(metrics.log_loss(dd["elo_prob_home"].to_numpy(), yy), 4),
                "mercado_log_loss": round(metrics.log_loss(dd["mercado_prob_home"].to_numpy(), yy), 4),
                "ats_%": round(100 * float(((ats["pick_ats"] == ats["home_team"]) ==
                                            (ats["result"] > ats["mercado_spread_home"])).mean()), 1),
            })
    if rows:
        out["partidos"] = pl.DataFrame(rows)

    ps = pl.read_parquet(RAW / "player_stats.parquet").filter(pl.col("season") == season)
    prop_rows = []
    for wk in sorted({int(Path(f).name.split("_")[2]) for f in glob.glob(str(_pred_dir(season) / "props_semana_*.csv"))}):
        p = _ultimos_props(wk, season, antes_de_kickoff=True)
        if p is None:
            continue
        d = p.join(ps.select("player_id", "game_id", "receiving_yards", "rushing_yards", "passing_yards",
                             ((pl.col("rushing_tds") + pl.col("receiving_tds")) > 0).alias("td")),
                   on=["player_id", "game_id"])
        if d.is_empty():
            continue
        r = {"semana": wk, "jugadores": d.height}
        for st, act, thr in (("rec_yds", "receiving_yards", 15), ("rush_yds", "rushing_yards", 15),
                             ("pass_yds", "passing_yards", 100)):
            x = d.filter(pl.col(f"{st}_media") >= thr)
            if x.height:
                r[f"{st}_error_medio"] = round(float((x[f"{st}_media"] - x[act]).abs().mean()), 1)
                r[f"{st}_dentro_p10_p90_%"] = round(100 * float(((x[act] >= x[f"{st}_p10"]) &
                                                                  (x[act] <= x[f"{st}_p90"])).mean()), 1)
        t = d.filter(pl.col("position") != "QB")
        r["td_log_loss"] = round(metrics.log_loss(t["p_anytime_td"].to_numpy(), t["td"].cast(pl.Float64).to_numpy()), 4)
        prop_rows.append(r)
    if prop_rows:
        out["props"] = pl.DataFrame(prop_rows)
    if not out:
        print("Todavía no hay partidos jugados con predicción guardada antes del kickoff.")
    return out
