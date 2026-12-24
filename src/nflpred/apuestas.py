"""Casa de apuestas simulada (con puntos, sin dinero).

- Partidos (ganador, spread, total): cuotas REALES de nflverse; "valor" = prob·cuota − 1 contra la casa real.
- Jugadores: línea "de casa" = mediana de sus últimos 8 partidos (a .5); probabilidad calibrada del modelo;
  la cuota la "crea" la casa simulada a partir de esa probabilidad con 5% de margen.
  Por construcción, apostar ahí pierde ~5% si las probabilidades están bien: la bolsa mide calibración.
- Parlays: piernas de partidos DISTINTOS (independientes). prob = producto, cuota = producto.

Prueba histórica (2024-2026): contra cuotas reales de partidos, el modelo no tiene ventaja
(ROI ≈ −2% apostando al lado con valor). Las líneas simuladas de props NO sirven para medir ventaja.

    from nflpred import apuestas
    apuestas.generar(2026, 16)        # guarda predictions/2026/apuestas_semana_16.csv y parlays_semana_16.csv
    apuestas.liquidar(2026)           # resultados de todas las semanas guardadas
"""
from __future__ import annotations

import glob
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
PRED = ROOT / "predictions"
ET = ZoneInfo("America/New_York")
MARGEN = 0.05                       # margen de la casa simulada
SPREAD_CAL = (-0.046, 0.0103)       # P(local cubre) = logit(a + b·(spread_modelo − línea)), ajustado 2011-2023
# P(gana) = logit(a + b·logit(modelo) + c·logit(mercado sin margen)), ajustado 2011-2023.
# Log loss 2024-26: modelo 0.610, mercado 0.602, mezcla 0.600 → el modelo aporta poco pero algo.
ML_MEZCLA = (-0.037, 0.143, 0.942)
N_SELECCION_PROPS = 10
BOLSA_INICIAL = 100.0
PROP_TIPOS = {"pass_yds": ("Yardas de pase", "passing_yards"), "rec_yds": ("Yardas de recepción", "receiving_yards"),
              "rec": ("Recepciones", "receptions"), "rush_yds": ("Yardas por tierra", "rushing_yards")}


# ---------------------------------------------------------------- utilidades
def decimal(american: float | None) -> float | None:
    if american is None or (isinstance(american, float) and math.isnan(american)):
        return None
    return 1 + american / 100 if american > 0 else 1 + 100 / abs(american)


def americana(dec: float) -> str:
    if dec >= 2:
        return f"+{round((dec - 1) * 100)}"
    return f"{round(-100 / (dec - 1))}"


def cuota_simulada(p: float) -> float:
    """La casa simulada cobra MARGEN: paga como si la probabilidad fuera p·(1+margen)."""
    return round(1 / min(0.97, p * (1 + MARGEN)), 2)


def _f(path: str) -> Path | None:
    hits = sorted(glob.glob(str(PRED / "**" / path), recursive=True))
    return Path(hits[-1]) if hits else None


def _latest_props(season: int, week: int) -> pl.DataFrame | None:
    hits = sorted(glob.glob(str(PRED / str(season) / f"props_semana_{week:02d}_*.csv")))
    hits = [h for h in hits if "p_over" in open(h, encoding="utf-8").readline()]
    return pl.read_csv(hits[-1], infer_schema_length=None) if hits else None


# ---------------------------------------------------------------- generar
def _partidos(season: int, week: int) -> list[dict]:
    sched = pl.read_parquet(ROOT / "data" / "raw" / "schedules.parquet").filter(
        (pl.col("season") == season) & (pl.col("week") == week))
    elo_f = PRED / str(season) / f"semana_{week:02d}_elo_qb.csv"
    pts_f = PRED / str(season) / f"semana_{week:02d}_puntos.csv"
    if not elo_f.exists():
        return []
    elo = pl.read_csv(elo_f, infer_schema_length=None)
    pts = pl.read_csv(pts_f, infer_schema_length=None) if pts_f.exists() else None
    g = sched.join(elo.select("game_id", "kickoff_et", "elo_prob_home", "elo_spread_home"), on="game_id")
    if pts is not None:
        g = g.join(pts.select("game_id", "p_over_propio"), on="game_id", how="left")
    rows = []
    for r in g.iter_rows(named=True):
        base = {"game_id": r["game_id"], "kickoff_et": r["kickoff_et"], "partido": f"{r['away_team']} @ {r['home_team']}",
                "categoria": "Partido", "jugador": None, "player_id": None, "fuente": "casa real"}
        ph = r["elo_prob_home"]
        oh, oa = decimal(r["home_moneyline"]), decimal(r["away_moneyline"])
        if oh and oa:
            mh = (1 / oh) / (1 / oh + 1 / oa)   # prob. del mercado sin margen
            lg = lambda x: math.log(min(max(x, 0.01), 0.99) / (1 - min(max(x, 0.01), 0.99)))
            a, b_, c = ML_MEZCLA
            pb = 1 / (1 + math.exp(-(a + b_ * lg(ph) + c * lg(mh))))
            for lado, eq, p, o, pm, pmod in (("local", r["home_team"], pb, oh, mh, ph),
                                             ("visita", r["away_team"], 1 - pb, oa, 1 - mh, 1 - ph)):
                rows.append({**base, "tipo": "Ganador", "seleccion": f"{eq} gana", "equipo": eq, "lado": lado,
                             "linea": None, "prob": p, "cuota": round(o, 2), "prob_mercado": pm, "prob_modelo": pmod})
        sl = r["spread_line"]
        sh, sa = decimal(r["home_spread_odds"]), decimal(r["away_spread_odds"])
        if sl is not None and sh and sa:
            pc = 1 / (1 + math.exp(-(SPREAD_CAL[0] + SPREAD_CAL[1] * (r["elo_spread_home"] - sl))))
            mk = (1 / sh) / (1 / sh + 1 / sa)
            for lado, eq, p, o, ln, pm in (("local", r["home_team"], pc, sh, -sl, mk), ("visita", r["away_team"], 1 - pc, sa, sl, 1 - mk)):
                rows.append({**base, "tipo": "Spread", "seleccion": f"{eq} {ln:+g}", "equipo": eq, "lado": lado,
                             "linea": sl, "prob": p, "cuota": round(o, 2), "prob_mercado": pm})
        tl = r["total_line"]
        oo, ou = decimal(r["over_odds"]), decimal(r["under_odds"])
        po = r.get("p_over_propio")
        if tl is not None and oo and ou and po is not None:
            mk = (1 / oo) / (1 / oo + 1 / ou)
            for lado, p, o, pm in (("over", po, oo, mk), ("under", 1 - po, ou, 1 - mk)):
                rows.append({**base, "tipo": "Total", "seleccion": f"{'Más' if lado == 'over' else 'Menos'} de {tl:g} pts",
                             "equipo": None, "lado": lado, "linea": tl, "prob": p, "cuota": round(o, 2), "prob_mercado": pm})
    return rows


def _jugadores(season: int, week: int) -> list[dict]:
    pr = _latest_props(season, week)
    if pr is None:
        return []
    out = (pr.filter(pl.col("report_status").is_null() | ~pl.col("report_status").is_in(["Out", "Doubtful"])))
    rows = []
    for r in out.iter_rows(named=True):
        base = {"game_id": r["game_id"], "kickoff_et": r["kickoff_et"],
                "partido": None, "categoria": "Jugador", "jugador": r["nombre"], "player_id": r["player_id"],
                "equipo": r["team"], "fuente": "casa simulada", "prob_mercado": None}
        for st, (nombre, _) in PROP_TIPOS.items():
            ln, po = r.get(f"{st}_linea"), r.get(f"{st}_p_over")
            if ln is None or po is None:
                continue
            lado, p = ("over", po) if po >= 0.5 else ("under", 1 - po)
            unidad = "rec." if st == "rec" else "yds"
            rows.append({**base, "tipo": nombre, "lado": lado, "linea": ln, "prob": p, "cuota": cuota_simulada(p),
                         "seleccion": f"{r['nombre']} {'más' if lado == 'over' else 'menos'} de {ln:g} {unidad}"})
        if r["position"] != "QB" and (r.get("p_anytime_td") or 0) >= 0.15:
            p = r["p_anytime_td"]
            rows.append({**base, "tipo": "Anota TD", "lado": "si", "linea": None, "prob": p, "cuota": cuota_simulada(p),
                         "seleccion": f"{r['nombre']} anota TD"})
        if r["position"] == "QB" and r.get("p_pase_td_2mas") is not None:
            p = r["p_pase_td_2mas"]
            rows.append({**base, "tipo": "2+ TD de pase", "lado": "si", "linea": 1.5, "prob": p, "cuota": cuota_simulada(p),
                         "seleccion": f"{r['nombre']} lanza 2+ TD"})
    return rows


def _armar_parlays(b: pl.DataFrame) -> list[dict]:
    """Parlays con piernas de partidos distintos."""
    def pick(cands: pl.DataFrame, n: int, usados: set) -> list[dict]:
        legs = []
        for r in cands.iter_rows(named=True):
            if r["game_id"] in usados:
                continue
            legs.append(r)
            usados.add(r["game_id"])
            if len(legs) == n:
                break
        return legs

    out = []
    planes = [
        ("Conservador", "3 piernas con la mayor probabilidad",
         lambda: pick(b.filter(pl.col("prob").is_between(0.6, 0.9)).sort("prob", descending=True), 3, set())),
        ("Balanceado", "3 piernas de probabilidad media (58–70%)",
         lambda: pick(b.filter(pl.col("prob").is_between(0.58, 0.70)).sort("prob", descending=True), 3, set())),
        ("Arriesgado", "un TD + 3 piernas de 55–65%",
         lambda: (lambda u: pick(b.filter(pl.col("tipo") == "Anota TD").sort("prob", descending=True), 1, u)
                  + pick(b.filter(pl.col("prob").is_between(0.55, 0.65) & (pl.col("tipo") != "Anota TD"))
                         .sort("prob", descending=True), 3, u))(set())),
        ("Valor (casa real)", "2 piernas de partido con valor positivo contra la casa real",
         lambda: pick(b.filter((pl.col("fuente") == "casa real") & (pl.col("valor") > 0)).sort("valor", descending=True), 2, set())),
    ]
    for nombre, desc, f in planes:
        legs = f()
        if len(legs) < 2:
            continue
        p = float(np.prod([x["prob"] for x in legs]))
        c = float(np.prod([x["cuota"] for x in legs]))
        out.append({"parlay": nombre, "descripcion": desc, "piernas": " | ".join(x["id"] for x in legs),
                    "detalle": " + ".join(x["seleccion"] for x in legs), "prob": round(p, 4), "cuota": round(c, 2),
                    "valor": round(p * c - 1, 4), "kickoff_et": min(x["kickoff_et"] for x in legs)})
    return out


def _empezo(k: str, now: datetime) -> bool:
    k = k if "+" in k[10:] or k.count("-") > 2 else k + "-05:00"
    try:
        return datetime.fromisoformat(k) <= now
    except ValueError:
        return datetime.fromisoformat(k[:16]).replace(tzinfo=ET) <= now


def generar(season: int, week: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Arma las apuestas de la semana. Las de partidos ya empezados quedan congeladas (no se rehacen)."""
    now = datetime.now(ET)
    rows = _partidos(season, week)
    names = {r["game_id"]: r["partido"] for r in rows}
    sched = pl.read_parquet(ROOT / "data" / "raw" / "schedules.parquet").filter((pl.col("season") == season) & (pl.col("week") == week))
    names.update({r["game_id"]: f"{r['away_team']} @ {r['home_team']}" for r in sched.iter_rows(named=True)})
    for r in _jugadores(season, week):
        r["partido"] = names.get(r["game_id"])
        rows.append(r)
    if not rows:
        return pl.DataFrame(), pl.DataFrame()
    b = (pl.DataFrame(rows, infer_schema_length=None)
         .with_columns(pl.col("prob").round(4),
                       (pl.col("prob") * pl.col("cuota") - 1).round(4).alias("ganancia_esperada"),
                       pl.when(pl.col("fuente") == "casa real").then(pl.col("prob") * pl.col("cuota") - 1)
                         .otherwise(None).round(4).alias("valor"),
                       pl.lit(now.isoformat(timespec="seconds")).alias("generado_et"))
         .with_columns(pl.concat_str([pl.col("game_id"), pl.col("tipo"), pl.col("player_id").fill_null(""),
                                      pl.col("lado")], separator=":").alias("id")))
    b = b.with_columns(pl.col("cuota").map_elements(americana, return_dtype=pl.String).alias("cuota_americana"))
    # selección del modelo para la bolsa (1 punto c/u): valor ≥ 3% contra casa real + las N apuestas de jugador más probables
    top = (b.filter((pl.col("fuente") == "casa simulada") & (pl.col("prob") < 0.9))
           .sort("prob", descending=True).head(N_SELECCION_PROPS)["id"].to_list())
    b = b.with_columns(((pl.col("valor").fill_null(-1) >= 0.03) | pl.col("id").is_in(top)).alias("seleccion_modelo"))
    pa = pl.DataFrame(_armar_parlays(b), infer_schema_length=None)

    fb, fp = PRED / str(season) / f"apuestas_semana_{week:02d}.csv", PRED / str(season) / f"parlays_semana_{week:02d}.csv"
    if fb.exists():   # congelar lo que ya empezó
        old = pl.read_csv(fb, infer_schema_length=None)
        frozen = old.filter(pl.col("kickoff_et").map_elements(lambda k: _empezo(k, now), return_dtype=pl.Boolean))
        b = pl.concat([frozen, b.filter(~pl.col("game_id").is_in(frozen["game_id"].unique().to_list()))], how="diagonal_relaxed")
    if fp.exists() and not pa.is_empty():
        old = pl.read_csv(fp, infer_schema_length=None)
        frozen = old.filter(pl.col("kickoff_et").map_elements(lambda k: _empezo(k, now), return_dtype=pl.Boolean))
        pa = pl.concat([frozen, pa.filter(~pl.col("parlay").is_in(frozen["parlay"].to_list()))], how="diagonal_relaxed")
    fb.parent.mkdir(parents=True, exist_ok=True)
    b = b.sort("kickoff_et", "partido", "categoria", "prob", descending=[False, False, True, True])
    b.write_csv(fb)
    if not pa.is_empty():
        pa.write_csv(fp)
    return b, pa


# ---------------------------------------------------------------- liquidar
def _resultados(season: int) -> tuple[dict, dict]:
    s = pl.read_parquet(ROOT / "data" / "raw" / "schedules.parquet").filter(
        (pl.col("season") == season) & pl.col("result").is_not_null())
    games = {r["game_id"]: r for r in s.iter_rows(named=True)}
    ps = pl.read_parquet(ROOT / "data" / "raw" / "player_stats.parquet").filter(pl.col("season") == season)
    pl_stats = {(r["game_id"], r["player_id"]): r for r in ps.fill_null(0).iter_rows(named=True)}
    return games, pl_stats


def _estado(b: dict, games: dict, pstats: dict) -> str:
    g = games.get(b["game_id"])
    if g is None:
        return "pendiente"
    if b["categoria"] == "Partido":
        res, tot = g["result"], g["home_score"] + g["away_score"]
        if b["tipo"] == "Ganador":
            if res == 0:
                return "empate"
            return "ganó" if (res > 0) == (b["lado"] == "local") else "perdió"
        if b["tipo"] == "Spread":
            m = res - b["linea"]
            if m == 0:
                return "empate"
            return "ganó" if (m > 0) == (b["lado"] == "local") else "perdió"
        if tot == b["linea"]:
            return "empate"
        return "ganó" if (tot > b["linea"]) == (b["lado"] == "over") else "perdió"
    st = pstats.get((b["game_id"], b["player_id"]))
    if st is None:
        return "anulada"          # no jugó: se devuelve lo apostado
    if b["tipo"] == "Anota TD":
        return "ganó" if st["rushing_tds"] + st["receiving_tds"] > 0 else "perdió"
    if b["tipo"] == "2+ TD de pase":
        return "ganó" if st["passing_tds"] >= 2 else "perdió"
    col = next(c for n, c in PROP_TIPOS.values() if n == b["tipo"])
    v = st[col]
    if v == b["linea"]:
        return "empate"
    return "ganó" if (v > b["linea"]) == (b["lado"] == "over") else "perdió"


def liquidar(season: int) -> dict:
    """Resultados de todas las semanas guardadas + bolsa de puntos (1 punto por apuesta de la selección
    del modelo y por cada parlay)."""
    games, pstats = _resultados(season)
    bets, pars = [], []
    for f in sorted(glob.glob(str(PRED / str(season) / "apuestas_semana_*.csv"))):
        w = int(Path(f).stem.split("_")[-1])
        d = pl.read_csv(f, infer_schema_length=None).with_columns(pl.lit(w).alias("semana"))
        d = d.with_columns(pl.Series("estado", [_estado(r, games, pstats) for r in d.iter_rows(named=True)], dtype=pl.String))
        bets.append(d)
        fp = PRED / str(season) / f"parlays_semana_{w:02d}.csv"
        if fp.exists():
            p = pl.read_csv(fp, infer_schema_length=None).with_columns(pl.lit(w).alias("semana"))
            est = dict(zip(d["id"].to_list(), d["estado"].to_list()))
            ps_ = []
            for r in p.iter_rows(named=True):
                e = [est.get(i, "pendiente") for i in r["piernas"].split(" | ")]
                if "perdió" in e:
                    ps_.append("perdió")
                elif "pendiente" in e:
                    ps_.append("pendiente")
                else:
                    ps_.append("ganó")      # empates/anuladas cuentan como piernas que se caen (cuota 1)
            pars.append(p.with_columns(pl.Series("estado", ps_, dtype=pl.String)))
    if not bets:
        return {"apuestas": pl.DataFrame(), "parlays": pl.DataFrame(), "bolsa": pl.DataFrame()}
    B = pl.concat(bets, how="diagonal_relaxed")
    P = pl.concat(pars, how="diagonal_relaxed") if pars else pl.DataFrame()

    def pts(estado, cuota):
        return {"ganó": cuota - 1, "perdió": -1.0}.get(estado, 0.0)
    B = B.with_columns(pl.struct("estado", "cuota").map_elements(lambda r: pts(r["estado"], r["cuota"]), return_dtype=pl.Float64).alias("puntos"))
    if not P.is_empty():
        # cuota del parlay recalculada sin las piernas anuladas/empatadas
        est = dict(zip(B["id"].to_list(), zip(B["estado"].to_list(), B["cuota"].to_list())))
        def pp(r):
            if r["estado"] != "ganó":
                return -1.0 if r["estado"] == "perdió" else 0.0
            c = np.prod([est[i][1] for i in r["piernas"].split(" | ") if est.get(i, ("", 1))[0] == "ganó"])
            return float(c - 1)
        P = P.with_columns(pl.struct("estado", "piernas").map_elements(pp, return_dtype=pl.Float64).alias("puntos"))
    sel = B.filter(pl.col("seleccion_modelo") & pl.col("estado").is_in(["ganó", "perdió", "empate", "anulada"]))
    pz = P.filter(pl.col("estado").is_in(["ganó", "perdió"])) if not P.is_empty() else P
    filas = []
    for w in sorted(set(sel["semana"].to_list()) | set(pz["semana"].to_list() if not pz.is_empty() else [])):
        s1, s2 = sel.filter(pl.col("semana") == w), (pz.filter(pl.col("semana") == w) if not pz.is_empty() else pz)
        n = s1.height + s2.height
        filas.append({"semana": w, "apuestas": n,
                      "ganadas": int((s1["estado"] == "ganó").sum() + ((s2["estado"] == "ganó").sum() if n > s1.height else 0)),
                      "puntos": round(float(s1["puntos"].sum() + (s2["puntos"].sum() if not s2.is_empty() else 0)), 2),
                      "puntos_esperados": round(float(s1["ganancia_esperada"].sum() + (s2["valor"].sum() if not s2.is_empty() else 0)), 2)})
    bolsa = pl.DataFrame(filas, infer_schema_length=None)
    if not bolsa.is_empty():
        bolsa = bolsa.with_columns((BOLSA_INICIAL + pl.col("puntos").cum_sum()).round(2).alias("bolsa"))
    return {"apuestas": B, "parlays": P, "bolsa": bolsa}


# ---------------------------------------------------------------- calculadora (H24)
# Desviación de lo real alrededor de la línea del mercado, 2015-2025 (puntos)
SD = {"total": 13.2, "margen": 12.7, "equipo": 9.2}
PESO_MODELO_MARGEN = 0.1   # el spread del modelo casi no le gana al mercado: la media se queda cerca de la línea
NOMBRE_STAT = {"pass_yds": "Yardas de pase", "rec_yds": "Yardas de recepción", "rec": "Recepciones",
               "rush_yds": "Yardas por tierra", "tgt": "Targets", "car": "Acarreos", "att": "Intentos de pase"}


def _dists(season: int) -> dict:
    import json
    return json.loads((PRED / str(season) / "props_distribuciones.json").read_text(encoding="utf-8"))


def prob_mas_de(stat: str, mu: float, linea: float, dists: dict) -> float:
    """P(stat > línea) para un jugador con media `mu` (misma cuenta que la calculadora del dashboard)."""
    d = dists[stat]
    if mu is None or mu <= 0:
        return 0.0
    k = int(np.searchsorted(d["edges"], mu))
    q = np.asarray(d["q"][k])
    p = float(np.clip((q > linea / mu).mean(), 1e-3, 1 - 1e-3))
    a, b = d["cal"]
    return float(1 / (1 + np.exp(-(a + b * np.log(p / (1 - p))))))


def calcular(jugador: str, stat: str, linea: float, season: int = 2026, week: int | None = None) -> dict:
    """Probabilidad de más/menos de `linea` para un jugador. stat: pass_yds, rec_yds, rec, rush_yds, tgt, car,
    att, td (TDs anotados) o td_pase. Ej.: calcular("DJ Moore", "rec", 3.5)"""
    import glob as _g
    files = sorted(_g.glob(str(PRED / str(season) / (f"props_semana_{week:02d}_*.csv" if week else "props_semana_*.csv"))))
    pr = pl.read_csv(files[-1], infer_schema_length=None)
    r = pr.filter(pl.col("nombre").str.to_lowercase().str.contains(jugador.lower()))
    if r.is_empty():
        raise ValueError(f"no encontré a {jugador}")
    r = r.row(0, named=True)
    if stat in ("td", "td_pase"):
        lam = -math.log(1 - r["p_anytime_td"]) if stat == "td" else r["pass_td_esp"]
        k = math.floor(linea) + 1
        p = 1 - sum(math.exp(-lam) * lam ** i / math.factorial(i) for i in range(k))
        mu = lam
    else:
        d = _dists(season)
        mu = r[d[stat]["col"]]
        p = prob_mas_de(stat, mu, linea, d)
    return {"jugador": r["nombre"], "stat": stat, "esperado": mu, "linea": linea, "p_mas": round(p, 4),
            "p_menos": round(1 - p, 4), "cuota_justa_mas": round(1 / p, 2) if p > 0 else None,
            "cuota_justa_menos": round(1 / (1 - p), 2) if p < 1 else None}
