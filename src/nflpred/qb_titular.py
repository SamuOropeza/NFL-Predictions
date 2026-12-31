"""QB que realmente va a jugar (H19).

El calendario de nflverse NO actualiza al QB titular cuando se lesiona: en 2026, los 3 QBs con alerta
"Out" (Lawrence s15, Milton y Slovis s16) no jugaron, y el modelo predijo con ellos.
Aquí se corrige, SOLO en partidos sin resultado:
  1. config/qb_manual.csv (game_id, team, qb_name): lo que tú fijes a mano manda (noticias antes del reporte).
  2. Si el QB programado está "Out" o "Doubtful" en el reporte de lesiones de esa semana, o el roster de esa
     semana ya no lo tiene activo (reserva/IR, cortado...), entra el QB ACTIVO del roster con más intentos
     de pase recientes con ese equipo.
"Questionable"/práctica limitada NO se cambia: en 2026 esos QBs jugaron (Burrow ×2, DeVito ×2).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANUAL = ROOT / "config" / "qb_manual.csv"
FUERA = ("Out", "Doubtful")
NO_DISPONIBLE = ("RES", "CUT", "RET", "TRD", "TRC", "TRT", "EXE")   # reserva/IR, cortado, retirado, traspasado
# DEV (practice squad) NO cuenta como baja: a los QBs de practice squad los suben para el partido


def _read(name: str) -> pl.DataFrame | None:
    f = RAW / f"{name}.parquet"
    return pl.read_parquet(f) if f.exists() else None


def cambios(sched: pl.DataFrame) -> pl.DataFrame:
    """Tabla de sustituciones para partidos sin resultado: game_id, lado, equipo, programado, entra, motivo."""
    pend = sched.filter(pl.col("result").is_null())
    cols = {"game_id": pl.String, "lado": pl.String, "equipo": pl.String, "programado": pl.String,
            "entra": pl.String, "entra_id": pl.String, "motivo": pl.String}
    if pend.is_empty():
        return pl.DataFrame(schema=cols)
    seasons = pend["season"].unique().to_list()
    inj, ros, ps = _read("injuries"), _read("rosters_weekly"), _read("player_stats")
    manual = pl.read_csv(MANUAL) if MANUAL.exists() else None
    rows = []
    for r in pend.iter_rows(named=True):
        for lado in ("home", "away"):
            team, qid, qn = r[f"{lado}_team"], r[f"{lado}_qb_id"], r[f"{lado}_qb_name"]
            nuevo, motivo = None, None
            if manual is not None:
                m = manual.filter((pl.col("game_id") == r["game_id"]) & (pl.col("team") == team))
                if m.height:
                    nm = m["qb_name"][0]
                    pid = None
                    if ros is not None:
                        x = ros.filter((pl.col("season") == r["season"]) & (pl.col("full_name") == nm))
                        pid = x["gsis_id"][0] if x.height else None
                    if pid is None and ps is not None:
                        x = ps.filter(pl.col("player_display_name") == nm)
                        pid = x["player_id"][0] if x.height else None
                    nuevo, motivo = (pid, nm), "manual (config/qb_manual.csv)"
            if nuevo is None and qid is not None:
                razon = None
                if inj is not None:
                    st = inj.filter((pl.col("season") == r["season"]) & (pl.col("week") == r["week"])
                                    & (pl.col("gsis_id") == qid))
                    if st.height and st["report_status"][-1] in FUERA:
                        razon = f"{qn} {st['report_status'][-1]} en el reporte"
                if razon is None and ros is not None:
                    me = ros.filter((pl.col("season") == r["season"]) & (pl.col("week") == r["week"])
                                    & (pl.col("gsis_id") == qid))
                    if me.height and me["status"][-1] in NO_DISPONIBLE:
                        razon = f"{qn} con estatus {me['status'][-1]} en el roster (reserva/IR)"
                if razon is not None:
                    out_ids = set(inj.filter((pl.col("season") == r["season"]) & (pl.col("week") == r["week"])
                                             & pl.col("report_status").is_in(FUERA))["gsis_id"].to_list())
                    cands = []
                    if ros is not None:
                        rw = ros.filter((pl.col("season") == r["season"]) & (pl.col("team") == team)
                                        & (pl.col("position") == "QB"))
                        wk = rw.filter(pl.col("week") == r["week"])
                        rw = wk if wk.height else rw.filter(pl.col("week") == rw["week"].max())
                        rw = rw.filter(pl.col("status").is_in(["ACT", "DEV"]))
                        cands = [(x["gsis_id"], x["full_name"]) for x in rw.iter_rows(named=True)
                                 if x["gsis_id"] != qid and x["gsis_id"] not in out_ids]
                    if cands and ps is not None:
                        # gana quien inició (10+ intentos) el partido más reciente con el equipo; luego, más intentos
                        h = (ps.filter(pl.col("player_id").is_in([c[0] for c in cands]) & (pl.col("team") == team))
                             .with_columns((pl.col("season") * 100 + pl.col("week")).alias("_t")))
                        last = dict(h.filter(pl.col("attempts") >= 10).group_by("player_id").agg(pl.col("_t").max()).iter_rows())
                        att = dict(h.sort("_t").group_by("player_id").tail(8).group_by("player_id")
                                   .agg(pl.col("attempts").sum()).iter_rows())
                        cands.sort(key=lambda c: (-(last.get(c[0]) or 0), -(att.get(c[0]) or 0)))
                    if cands:
                        nuevo, motivo = cands[0], razon
            if nuevo is not None and nuevo[0] != qid:
                rows.append({"game_id": r["game_id"], "lado": lado, "equipo": team, "programado": qn,
                             "entra": nuevo[1], "entra_id": nuevo[0], "motivo": motivo})
    return pl.DataFrame(rows, schema=cols)


def corregir(sched: pl.DataFrame, verbose: bool = False) -> pl.DataFrame:
    """Devuelve el calendario con el QB corregido en partidos sin resultado (el historial no se toca)."""
    if "home_qb_id" not in sched.columns:
        return sched
    try:
        ch = cambios(sched)
    except Exception as e:  # nunca romper una predicción por esto
        print(f"[qb_titular] no se pudo revisar ({type(e).__name__}: {e})")
        return sched
    if ch.is_empty():
        return sched
    if verbose:
        for r in ch.iter_rows(named=True):
            print(f"[qb_titular] {r['game_id']} {r['equipo']}: {r['programado']} → {r['entra']} ({r['motivo']})")
    out = sched
    for lado in ("home", "away"):
        c = ch.filter(pl.col("lado") == lado).select("game_id", pl.col("entra_id").alias("_id"), pl.col("entra").alias("_n"))
        out = (out.join(c, on="game_id", how="left")
               .with_columns(pl.coalesce("_id", f"{lado}_qb_id").alias(f"{lado}_qb_id"),
                             pl.coalesce("_n", f"{lado}_qb_name").alias(f"{lado}_qb_name"))
               .drop("_id", "_n"))
    return out
