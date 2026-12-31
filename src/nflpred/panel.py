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
from nflpred.models import scoring

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
ET = ZoneInfo("America/New_York")
TEMPORADA = 2026
# Modelos de partidos que se guardan y evalúan en vivo
MODELOS_VIVO = ("elo_qb", "elo", "kalman", "combinado")
ACTUALIZABLES = ["schedules", "pbp", "player_stats", "injuries", "rosters_weekly", "depth_charts"]


def _pred_dir(season: int) -> Path:
    return ROOT / "predictions" / str(season)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def verificar_datos(reparar: bool = True) -> list[str]:
    """Revisa que cada archivo de data/raw esté completo; si `reparar`, rehace los dañados."""
    malos = [f.stem for f in sorted(RAW.glob("*.parquet")) if not nflverse.readable(f)]
    for f in RAW.glob("*.parquet.tmp"):   # restos de una escritura interrumpida
        f.unlink()
    if not malos:
        print("Datos: todos los archivos están completos.")
        return []
    print("Archivos dañados:", ", ".join(malos))
    if reparar:
        for name in malos:
            if name in nflverse.DATASETS:
                (RAW / f"{name}.parquet").unlink()
                by_season = nflverse.DATASETS[name][2]
                nflverse.download(name, nflverse.full_range(name, TEMPORADA) if by_season else [TEMPORADA])
                print(f"  reparado: {name}")
    return malos


def actualizar_datos(season: int = TEMPORADA, datasets: list[str] = ACTUALIZABLES) -> None:
    """Descarga solo la temporada indicada y la mezcla con el historial.
    Antes revisa que los archivos estén completos y repara los dañados."""
    verificar_datos()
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
def _empezo(k) -> bool:
    from nflpred.apuestas import _empezo as e
    return e(str(k), datetime.now(ET))


def _guardar_congelando(f, nuevo: pl.DataFrame) -> pl.DataFrame:
    """Guarda las predicciones de la semana. Los partidos que YA empezaron quedan congelados tal como
    se guardaron antes del kickoff; los que no han empezado se rehacen (QB que se lesiona, roster, etc.)."""
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        nuevo.write_csv(f)
        print(f"{f.name}: guardado")
        return nuevo
    viejo = pl.read_csv(f, infer_schema_length=None)
    cong = viejo.filter(pl.col("kickoff_et").map_elements(_empezo, return_dtype=pl.Boolean))
    ids = set(cong["game_id"].to_list())
    df = pl.concat([cong, nuevo.filter(~pl.col("game_id").is_in(list(ids)))], how="diagonal_relaxed")
    df = df.sort("kickoff_et", "game_id")
    df.write_csv(f)
    print(f"{f.name}: {df.height - len(ids)} partidos actualizados antes del kickoff, {len(ids)} congelados (ya empezaron)")
    return df


def _todos_empezaron(f) -> bool:
    return f.exists() and bool(pl.read_csv(f, infer_schema_length=None)["kickoff_et"].map_elements(_empezo, return_dtype=pl.Boolean).all())


def predecir_partidos(week: int, season: int = TEMPORADA, guardar: bool = True) -> pl.DataFrame:
    """Elo + QB (principal) y Elo base. Bitácora en vivo: lo que ya empezó queda congelado como se
    guardó antes del kickoff; lo que no ha empezado se rehace (p. ej. si cambió el QB titular)."""
    out = {}
    for model in predict.MODELS:
        f = _pred_dir(season) / f"semana_{week:02d}_{model}.csv"
        if _todos_empezaron(f) or not guardar and f.exists():
            df = pl.read_csv(f, infer_schema_length=None)
            print(f"{f.name}: todos los partidos ya empezaron, se muestra sin cambios")
        else:
            df, table = predict.predict_week(season, week, model)
            if guardar:
                df = _guardar_congelando(f, df)
                rf = f.parent / f"ratings_{model}_antes_semana_{week:02d}.csv"
                if not rf.exists():
                    table.write_csv(rf)
        out[model] = df
    return tabla_partidos(out["elo_qb"], season, week)


COMPONENTES = ["equipos_pts", "localia_pts", "descanso_pts", "qb_cambio_local_pts", "qb_cambio_visita_pts"]


def _linea(team: str, pts: float) -> str:
    return f"{team} {pts:+.1f}"


def alertas_qb(season: int, week: int) -> dict[str, str]:
    """Por partido: aviso si un QB titular aparece en el reporte de lesiones de la semana
    (no practicó, práctica limitada o con estatus). El modelo NO lo sabe: usa al titular de nflverse."""
    s = pl.read_parquet(RAW / "schedules.parquet").filter((pl.col("season") == season) & (pl.col("week") == week))
    f = RAW / "injuries.parquet"
    if not f.exists():
        return {}
    inj = pl.read_parquet(f).filter((pl.col("season") == season) & (pl.col("week") == week))
    # nflverse no siempre trae date_modified (2026 ya no): si está, se usa el reporte más reciente
    if "date_modified" in inj.columns:
        inj = inj.sort("date_modified")
    inj = inj.unique(subset="gsis_id", keep="last", maintain_order=True)
    out: dict[str, str] = {}
    for gid, hq, aq, hn, an, ht, at in s.select("game_id", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
                                              "home_team", "away_team").iter_rows():
        msgs = []
        for qid, name, team in ((aq, an, at), (hq, hn, ht)):
            x = inj.filter(pl.col("gsis_id") == qid)
            if x.height:
                r = x.row(0, named=True)
                estado = r.get("report_status") or ""
                prac = (r.get("practice_status") or "").replace("Did Not Participate In Practice", "no practicó") \
                    .replace("Limited Participation in Practice", "práctica limitada") \
                    .replace("Full Participation in Practice", "práctica completa")
                if estado or "no practicó" in prac or "limitada" in prac:
                    msgs.append(f"{team}: {name} ({', '.join(t for t in (estado, prac) if t)})")
        if msgs:
            out[gid] = "; ".join(msgs)
    return out


def tabla_partidos(m: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    """Tabla legible. Todas las columnas de puntos: + favorece al LOCAL.

    spread_modelo / spread_mercado: el favorito y por cuántos (formato de casa: 'DET -13.0').
    equipos:       diferencia de calidad de los equipos completos (Elo), INCLUYE a sus QBs habituales.
    localia, descanso: ventaja de jugar en casa y de días de descanso.
    cambio_qb_*:   solo si el QB de hoy es mejor/peor que el QB HABITUAL de ese equipo
                   (≈ 0 si juega el titular de siempre). No es "Goff vs Ward".
    lado_vs_spread: el lado que el modelo ve mejor que la línea del mercado. No es el ganador:
                   'WAS +3.0' = el modelo cree que WAS pierde por menos de 3 (o gana).
    spread_kalman: segunda opinión por eficiencia (EPA por jugada, QB separado del resto del equipo).
    discrepa_kalman: marca si Kalman y Elo+QB difieren 3+ pts (partidos tipo ARI: récord vs juego real).
    alerta_qb:     el QB titular aparece en el reporte de lesiones. El modelo no lo sabe y el
                   mercado sí: desconfía de la predicción hasta el reporte final del viernes.
    """
    if not set(COMPONENTES) <= set(m.columns):   # archivos guardados antes del desglose
        comp, _ = predict.predict_week(season, week, "elo_qb")
        m = m.join(comp.select("game_id", *COMPONENTES, pl.col("elo_spread_home").alias("_chk")), on="game_id")
        changed = m.filter((pl.col("_chk") - pl.col("elo_spread_home")).abs() > 0.05).height
        if changed:
            print(f"Aviso: en {changed} partidos el desglose recalculado no coincide con lo guardado "
                  "(cambió el QB titular o los datos desde entonces).")
    alert = alertas_qb(season, week)
    fk = _pred_dir(season) / f"semana_{week:02d}_kalman.csv"
    kal = {}
    if fk.exists():
        kal = {g: v for g, v in pl.read_csv(fk).select("game_id", "kalman_spread_home").iter_rows()}
    rows = []
    for r in m.sort("kickoff_et").iter_rows(named=True):
        h, a, ph = r["home_team"], r["away_team"], r["elo_prob_home"]
        win, pwin = (h, ph) if ph >= 0.5 else (a, 1 - ph)
        mk = r["mercado_prob_home"]
        mk_win = None if mk is None else (mk if win == h else 1 - mk)
        sm, sl = r["elo_spread_home"], r["mercado_spread_home"]
        fav = lambda x: "pick'em" if x is None or abs(x) < 0.05 else (f"{h} {-x:.1f}" if x > 0 else f"{a} {x:.1f}")
        lado = None if sl is None else (_linea(h, -sl) if r["pick_ats"] == h else _linea(a, sl))
        rows.append({
            "partido": f"{a} @ {h}", "QBs (visita vs local)": f"{r['away_qb_name']} vs {r['home_qb_name']}",
            "gana_modelo": win, "prob_modelo_%": round(100 * pwin, 1),
            "prob_mercado_%": None if mk_win is None else round(100 * mk_win, 1),
            "spread_modelo": fav(sm), "spread_mercado": fav(sl),
            "equipos": r["equipos_pts"], "localia": r["localia_pts"], "descanso": r["descanso_pts"],
            "cambio_qb_local": r["qb_cambio_local_pts"], "cambio_qb_visita": r["qb_cambio_visita_pts"],
            "lado_vs_spread": lado,
            "spread_kalman": fav(kal.get(r["game_id"])) if r["game_id"] in kal else None,
            "discrepa_kalman": (None if r["game_id"] not in kal or abs(kal[r["game_id"]] - sm) < 3
                                else f"⚑ {kal[r['game_id']] - sm:+.1f} pts"),
            "alerta_qb": alert.get(r["game_id"]),
        })
    return pl.DataFrame(rows).with_columns(
        pl.col("equipos", "localia", "descanso", "cambio_qb_local", "cambio_qb_visita").round(1))


def predecir_kalman(week: int, season: int = TEMPORADA, guardar: bool = True) -> pl.DataFrame:
    """Segunda opinión por eficiencia (Kalman) y combinación Elo+QB + Kalman. No se sobrescriben."""
    from nflpred.team import kalman
    out = None
    files = {m: _pred_dir(season) / f"semana_{week:02d}_{m}.csv" for m in ("kalman", "combinado")}
    if all(_todos_empezaron(f) for f in files.values()) or (not guardar and all(f.exists() for f in files.values())):
        print("kalman/combinado: todos los partidos ya empezaron, se muestran sin cambios")
        res = {m: pl.read_csv(f, infer_schema_length=None) for m, f in files.items()}
    else:
        res = kalman.predict_week(season, week)
        if guardar:
            res = {m: _guardar_congelando(f, res[m]) for m, f in files.items()}
            res = {m: d.sort("kickoff_et", "game_id") for m, d in res.items()}
    k, c = res["kalman"], res["combinado"]
    return (k.select("away_team", "home_team", pl.col("eloqb_spread_home").alias("eloqb"),
                     pl.col("kalman_spread_home").alias("kalman"), "mercado_spread_home",
                     (pl.col("elo_prob_home") * 100).round(1).alias("kalman_%_local"))
             .with_columns(c["elo_spread_home"].alias("combinado"), (c["elo_prob_home"] * 100).round(1).alias("combinado_%_local"))
             .with_columns((pl.col("kalman") - pl.col("eloqb")).round(1).alias("discrepancia")))


def predecir_puntos(week: int, season: int = TEMPORADA, guardar: bool = True) -> dict[str, pl.DataFrame]:
    """Total del partido, TDs (por tipo) y FGs por equipo. Lo ya empezado queda congelado."""
    f = _pred_dir(season) / f"semana_{week:02d}_puntos.csv"
    if _todos_empezaron(f) or (not guardar and f.exists()):
        df = pl.read_csv(f, infer_schema_length=None)
        print(f"{f.name}: todos los partidos ya empezaron, se muestra sin cambios")
    else:
        df = scoring.predict_week(season, week)
        if guardar:
            df = _guardar_congelando(f, df)
    return tabla_puntos(df)


def tabla_puntos(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Dos tablas.

    'totales': total_mercado (línea de over/under), total_propio (nuestro modelo, sin mercado),
               p_over_propio (calibrada: ≈50% = no hay ventaja clara), lado_total.
    'equipos': desglose con el mercado como referencia (lo más preciso): puntos, TDs
               (pase / carrera / defensa-equipos especiales), FGs, P(≥3 TDs), P(≥2 FGs).
    """
    tot = df.select(
        pl.concat_str([pl.col("away_team"), pl.lit(" @ "), pl.col("home_team")]).alias("partido"),
        "total_mercado", "total_propio", (pl.col("p_over_propio") * 100).round(1).alias("p_over_%"),
        "lado_total", "total_con_mercado")
    rows = []
    for r in df.iter_rows(named=True):
        for lado, team, opp in (("visita", r["away_team"], r["home_team"]), ("local", r["home_team"], r["away_team"])):
            rows.append({
                "equipo": team, "rival": opp, "lado": lado,
                "puntos": r[f"pts_esp_{lado}"], "TDs": r[f"td_esp_{lado}"],
                "TD_pase": r[f"td_pase_esp_{lado}"], "TD_carrera": r[f"td_carrera_esp_{lado}"],
                "TD_def_st": r[f"td_otro_esp_{lado}"], "FGs": r[f"fg_esp_{lado}"],
                "p_3mas_TDs_%": round(100 * r[f"p_td_3mas_{lado}"], 1),
                "p_2mas_FGs_%": round(100 * r[f"p_fg_2mas_{lado}"], 1),
            })
    eq = pl.DataFrame(rows).with_columns(
        pl.col("puntos").round(1), pl.col("TDs", "TD_pase", "TD_carrera", "TD_def_st", "FGs").round(2))
    return {"totales": tot, "equipos": eq}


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


def _cols_td_pase(df: pl.DataFrame) -> list[str]:
    """Columnas de TDs de pase (las corridas viejas solo traen el esperado)."""
    return [c for c in ("pass_td_esp", "p_pase_td_1mas", "p_pase_td_2mas") if c in df.columns]


def _c(df: pl.DataFrame, name: str, alias: str) -> pl.Expr:
    """Columna con nombre legible; vacía si el archivo es de una versión que no la tenía."""
    return pl.col(name).alias(alias) if name in df.columns else pl.lit(None, dtype=pl.Float64).alias(alias)


def tabla_props(props: pl.DataFrame, equipo: str | None = None) -> pl.DataFrame:
    """Vista de props para el notebook.

    *_esperado = lo que el MODELO espera para este partido: su promedio reciente ajustado por
                 rival, marcador esperado, QB de hoy y lesiones. Es la media de su distribución.
    *_prom     = su promedio reciente, sin contexto (para ver cuánto ajusta el modelo).
    p10 / p90  = el 80% de las veces el resultado cae entre estos dos números.
    p_anota_td = P(el jugador ANOTA él mismo, por tierra o recibiendo). En un QB: solo por tierra.
    td_pase_*  = TDs de PASE que lanza el QB (esperados, P(≥1), P(≥2)).
    """
    v = props if equipo is None else props.filter(pl.col("team") == equipo.upper())
    return (v.filter((pl.col("targets_esp") >= 3) | (pl.col("acarreos_esp") >= 5) | (pl.col("position") == "QB"))
             .select("team", "opp", "nombre", "position", "targets_esp", "acarreos_esp",
                     _c(v, "pass_yds_media", "yds_pase_esperado"), _c(v, "pass_yds_prom", "yds_pase_prom"),
                     _c(v, "pass_td_esp", "td_pase_esperado"), _c(v, "p_pase_td_2mas", "p_2mas_td_pase"),
                     _c(v, "rec_yds_media", "yds_rec_esperado"), _c(v, "rec_yds_prom", "yds_rec_prom"),
                     _c(v, "rec_yds_p10", "yds_rec_p10"), _c(v, "rec_yds_p90", "yds_rec_p90"),
                     _c(v, "rec_media", "recepciones_esperado"), _c(v, "rec_prom", "recepciones_prom"),
                     _c(v, "rush_yds_media", "yds_tierra_esperado"), _c(v, "rush_yds_prom", "yds_tierra_prom"),
                     _c(v, "p_anytime_td", "p_anota_td"), "practice_status"))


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

    fp = _pred_dir(season) / f"semana_{wk:02d}_puntos.csv"
    if fp.exists():
        tp = tabla_puntos(pl.read_csv(fp).filter(pl.col("game_id") == gid))
        out["puntos_total"], out["puntos_equipos"] = tp["totales"], tp["equipos"]

    played = g["result"] is not None
    props = _ultimos_props(wk, season, antes_de_kickoff=played)
    if props is not None:
        props = props.filter(pl.col("game_id") == gid)
        out["props"] = (props.with_columns((pl.col("targets_esp") + pl.col("acarreos_esp")).alias("_vol"))
                        .sort("team", "_vol", descending=[False, True])
                        .group_by("team", maintain_order=True).head(top)
                        .select("team", "nombre", "position", "targets_esp", "acarreos_esp",
                                "pass_yds_media", *_cols_td_pase(props), "rec_yds_media", "rec_yds_p10",
                                "rec_yds_p90", "rec_media", "rush_yds_media",
                                pl.col("p_anytime_td").alias("p_anota_td"), "report_status", "practice_status"))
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
                       "completions", "attempts", "passing_yards", pl.col("passing_tds").alias("td_pase"),
                       "targets", "receptions", "receiving_yards", pl.col("receiving_tds").alias("td_recepcion"),
                       "carries", "rushing_yards", pl.col("rushing_tds").alias("td_carrera"), "player_id")
               .sort(pl.col("team"), pl.col("passing_yards") + pl.col("receiving_yards") + pl.col("rushing_yards"),
                     descending=[False, True]))
        if props is not None:
            box = box.join(props.select("player_id", pl.col("rec_yds_media").alias("rec_yds_pred"),
                                        pl.col("rush_yds_media").alias("rush_yds_pred"),
                                        pl.col("pass_yds_media").alias("pass_yds_pred"),
                                        pl.col("p_anytime_td").alias("p_anota_td_pred"),
                                        pl.col("pass_td_esp").alias("td_pase_esp_pred")),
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
                    pl.col("passing_tds").alias("td_pase"), pl.col("rushing_tds").alias("td_carrera"),
                    pl.col("receiving_tds").alias("td_recepcion")))
    print(name)
    out = {"ultimos_partidos": hist}
    wk = semana_actual(season)
    props = _ultimos_props(wk, season, antes_de_kickoff=False)
    if props is not None:
        out["proximo_prop"] = props.filter(pl.col("player_id") == pid).select(
            "game_id", "team", "opp", "targets_esp", "acarreos_esp", "pass_yds_media", "rec_yds_media",
            "rec_yds_p10", "rec_yds_p90", "rec_media", "rush_yds_media",
            pl.col("p_anytime_td").alias("p_anota_td"), *_cols_td_pase(props), "practice_status")
    return out


# ---------------------------------------------------------------------------
# Evaluación en vivo
# ---------------------------------------------------------------------------
def evaluar_en_vivo(season: int = TEMPORADA) -> dict[str, pl.DataFrame]:
    """Compara lo guardado ANTES del kickoff contra lo que pasó."""
    s = metrics.market_prob_home(pl.read_parquet(RAW / "schedules.parquet").filter(pl.col("season") == season))
    out = {}
    rows = []
    for model in MODELOS_VIVO:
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
                # sin partidos contra el spread (p. ej. solo hubo un push) → vacío, no error
                "ats_%": None if ats.is_empty() else round(100 * float(((ats["pick_ats"] == ats["home_team"]) ==
                                            (ats["result"] > ats["mercado_spread_home"])).mean()), 1),
            })
    if rows:
        out["partidos"] = pl.DataFrame(rows)

    files = sorted(glob.glob(str(_pred_dir(season) / "semana_*_puntos.csv")))
    if files:
        pts = pl.concat([pl.read_csv(f) for f in files], how="diagonal_relaxed").filter(pl.col("antes_del_kickoff"))
        tg = scoring.team_games()
        d = (pts.join(s.select("game_id", "week", "home_score", "away_score"), on="game_id")
             .filter(pl.col("home_score").is_not_null())
             .join(tg.select("game_id", pl.col("team").alias("home_team"), pl.col("td").alias("td_real_local"),
                             pl.col("fg").alias("fg_real_local")), on=["game_id", "home_team"], how="left")
             .join(tg.select("game_id", pl.col("team").alias("away_team"), pl.col("td").alias("td_real_visita"),
                             pl.col("fg").alias("fg_real_visita")), on=["game_id", "away_team"], how="left")
             .with_columns((pl.col("home_score") + pl.col("away_score")).alias("total_real")))
        if d.height:
            trows = []
            for wk in [None] + sorted(d["week"].unique().to_list()):
                x = d if wk is None else d.filter(pl.col("week") == wk)
                ou = x.filter(pl.col("total_real") != pl.col("total_mercado"))
                td_err = pl.concat([(x["td_esp_local"] - x["td_real_local"]).abs(),
                                    (x["td_esp_visita"] - x["td_real_visita"]).abs()]).mean()
                trows.append({
                    "semana": "total" if wk is None else str(wk), "partidos": x.height,
                    "error_total_propio": round(float((x["total_propio"] - x["total_real"]).abs().mean()), 2),
                    "error_total_mercado": round(float((x["total_mercado"] - x["total_real"]).abs().mean()), 2),
                    "over_under_acierto_%": None if ou.is_empty() else round(100 * float(((ou["total_propio"] > ou["total_mercado"]) ==
                                                               (ou["total_real"] > ou["total_mercado"])).mean()), 1),
                    "error_TDs_por_equipo": None if td_err is None else round(float(td_err), 3),
                })
            out["puntos"] = pl.DataFrame(trows)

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


def ver_clima(week: int | None = None, descargar: bool = True) -> pl.DataFrame:
    """Pronóstico por partido (viento promedio durante el juego, ráfagas, lluvia, temperatura).
    Bajo techo el viento es 0. Viento > 12 mph ya mueve yardas de pase y el total (H20)."""
    from nflpred import clima
    week = week or semana_actual()
    return clima.cargar(TEMPORADA, week, descargar=descargar).sort("viento_mph", descending=True, nulls_last=True)


def apuestas_semana(week: int | None = None, generar: bool = True):
    """Apuestas simuladas y parlays de la semana (también en la pestaña Apuestas del dashboard).
    Devuelve (apuestas, parlays). Con generar=False solo lee lo guardado."""
    from nflpred import apuestas
    week = week or semana_actual()
    if generar:
        return apuestas.generar(TEMPORADA, week)
    f = ROOT / "predictions" / str(TEMPORADA)
    a, p = f / f"apuestas_semana_{week:02d}.csv", f / f"parlays_semana_{week:02d}.csv"
    return (pl.read_csv(a, infer_schema_length=None) if a.exists() else pl.DataFrame(),
            pl.read_csv(p, infer_schema_length=None) if p.exists() else pl.DataFrame())


def bolsa():
    """Resultados liquidados y bolsa de puntos por semana."""
    from nflpred import apuestas
    return apuestas.liquidar(TEMPORADA)["bolsa"]
