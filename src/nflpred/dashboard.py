"""Dashboard local: un solo archivo HTML (sin internet, sin hosting) con el progreso de los modelos.

    from nflpred import dashboard
    dashboard.generar()            # escribe dashboard/index.html y devuelve la ruta

O desde la terminal:  python scripts/generar_dashboard.py
La carpeta dashboard/ está en .gitignore: el archivo no se sube a GitHub.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl

from nflpred import progreso

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dashboard" / "index.html"


def _clean(x):
    """Convierte a algo serializable en JSON (NaN -> null)."""
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 4)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def _rows(df: pl.DataFrame | None) -> dict | None:
    if df is None or df.is_empty():
        return None
    return {"cols": df.columns, "rows": [list(r) for r in df.iter_rows()]}


def payload() -> dict:
    bt = progreso.backtest_por_temporada()
    vivo = progreso.en_vivo_por_semana()
    cal = progreso.calibracion()
    prox = progreso.proxima_semana()
    return _clean({
        "generado": datetime.now(ZoneInfo("America/Mexico_City")).strftime("%Y-%m-%d %H:%M"),
        "resumen": progreso.resumen(),
        "backtest": bt.to_dicts(),
        "vivo": vivo.to_dicts() if not vivo.is_empty() else [],
        "calibracion": cal.to_dicts(),
        "proxima": {
            "semana": prox["semana"],
            "partidos": _rows(prox.get("partidos")),
            "totales": _rows(prox["puntos"]["totales"]) if "puntos" in prox else None,
            "equipos": _rows(prox["puntos"]["equipos"]) if "puntos" in prox else None,
            "props_qb": _rows(prox.get("props_qb")),
            "props_receptores": _rows(prox.get("props_receptores")),
            "props_corredores": _rows(prox.get("props_corredores")),
        },
        "eficiencia": _rows(progreso.eficiencia()),
        "simulacion": progreso.simulacion(),
        "bitacora": progreso.bitacora().to_dicts(),
        "apuestas": _apuestas(prox["semana"]),
        "calc": _calc(prox["semana"]),
    })


def _calc(semana: int) -> dict | None:
    """Datos de la calculadora de apuestas: medias por jugador, distribuciones y medias por partido."""
    import glob as _g
    from nflpred import apuestas as A
    season = progreso.TEMPORADA
    base = ROOT / "predictions" / str(season)
    files = sorted(_g.glob(str(base / f"props_semana_{semana:02d}_*.csv")))
    dist_f = base / "props_distribuciones.json"
    if not files or not dist_f.exists():
        return None
    pr = pl.read_csv(files[-1], infer_schema_length=None)
    sched = pl.read_parquet(ROOT / "data" / "raw" / "schedules.parquet").filter(
        (pl.col("season") == season) & (pl.col("week") == semana))
    name = {r["game_id"]: f"{r['away_team']} @ {r['home_team']}" for r in sched.iter_rows(named=True)}
    cols = [c for c in ["game_id", "nombre", "team", "position", "pass_yds_media", "rec_yds_media", "rec_media",
                        "rush_yds_media", "targets_esp", "acarreos_esp", "intentos_esp", "p_anytime_td", "pass_td_esp",
                        "report_status"] if c in pr.columns]
    jug = pr.select(cols).filter(pl.col("report_status").is_null() | ~pl.col("report_status").is_in(["Out"]))
    partidos = []
    pf, ef = base / f"semana_{semana:02d}_puntos.csv", base / f"semana_{semana:02d}_elo_qb.csv"
    if pf.exists():
        pts = pl.read_csv(pf, infer_schema_length=None)
        elo = pl.read_csv(ef, infer_schema_length=None).select("game_id", "elo_spread_home") if ef.exists() else None
        g = pts.join(sched.select("game_id", "spread_line"), on="game_id", how="left")
        if elo is not None:
            g = g.join(elo, on="game_id", how="left")
        for r in g.iter_rows(named=True):
            sl, es = r.get("spread_line"), r.get("elo_spread_home")
            margen = sl + A.PESO_MODELO_MARGEN * (es - sl) if sl is not None and es is not None else (es or 0.0)
            partidos.append({"game_id": r["game_id"], "partido": name.get(r["game_id"]), "local": r["home_team"],
                             "visita": r["away_team"], "total": r["total_con_mercado"], "pts_local": r["pts_esp_local"],
                             "pts_visita": r["pts_esp_visita"], "td_local": r["td_esp_local"], "td_visita": r["td_esp_visita"],
                             "margen": margen, "spread_line": sl, "total_line": r["total_mercado"]})
    return {"semana": semana, "archivo": Path(files[-1]).name, "nombres": name,
            "dist": json.loads(dist_f.read_text(encoding="utf-8")), "jugadores": _rows(jug), "partidos": partidos,
            "sd": A.SD, "margen_casa": A.MARGEN}


def _apuestas(semana: int) -> dict | None:
    from nflpred import apuestas as A
    try:
        r = A.liquidar(progreso.TEMPORADA if hasattr(progreso, "TEMPORADA") else 2026)
    except Exception as e:  # sin archivos todavía
        print(f"[dashboard] apuestas: {e}")
        return None
    B, P, bolsa = r["apuestas"], r["parlays"], r["bolsa"]
    if B.is_empty():
        return None
    cols = ["id", "semana", "partido", "kickoff_et", "categoria", "tipo", "seleccion", "prob", "cuota", "cuota_americana",
            "fuente", "valor", "prob_mercado", "seleccion_modelo", "estado", "puntos"]
    pc = ["semana", "parlay", "descripcion", "detalle", "prob", "cuota", "valor", "estado", "puntos"]
    sem_max = int(B["semana"].max())
    return {
        "semana": semana if semana in B["semana"].to_list() else sem_max,
        "apuestas": _rows(B.select([c for c in cols if c in B.columns])),
        "parlays": _rows(P.select([c for c in pc if c in P.columns])) if not P.is_empty() else None,
        "bolsa": bolsa.to_dicts() if not bolsa.is_empty() else [],
        "inicial": A.BOLSA_INICIAL, "margen": A.MARGEN,
    }


def generar(path: Path = OUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload(), ensure_ascii=False).replace("</", "<\\/")
    path.write_text(TEMPLATE.replace("__DATA__", data), encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NFL-Predictions · Progreso</title>
<style>
:root {
  color-scheme: light;
  --surface-0: #f6f6f4; --surface-1: #ffffff; --border: #e3e3e0;
  --text-primary: #191919; --text-secondary: #666666; --grid: #ececea; --axis: #b9b9b5;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894; --series-4: #f2a600; --series-5: #ee7fac;
  --good: #0aac23; --good-text: #006c10; --warning: #fbb315; --critical: #dc3c3d; --critical-text: #b42626;
  --neutral: #8a8a86;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-0: #111111; --surface-1: #191919; --border: #2c2c2c;
    --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626; --axis: #4a4a4a;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05; --series-5: #e24d8b;
    --good-text: #4fd062; --critical-text: #f07a7a; --neutral: #8a8a86;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-0: #111111; --surface-1: #191919; --border: #2c2c2c;
  --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #262626; --axis: #4a4a4a;
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888; --series-4: #d28e05; --series-5: #e24d8b;
  --good-text: #4fd062; --critical-text: #f07a7a; --neutral: #8a8a86;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface-0); color: var(--text-primary);
       font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
header { padding: 20px 28px 8px; display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; }
header h1 { font-size: 20px; margin: 0; font-weight: 650; }
header .meta { color: var(--text-secondary); }
header button { margin-left: auto; background: var(--surface-1); color: var(--text-primary);
       border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; cursor: pointer; font: inherit; }
nav { padding: 0 28px 12px; display: flex; gap: 6px; flex-wrap: wrap; }
nav.tabs button { background: var(--surface-1); color: var(--text-secondary); border: 1px solid var(--border);
  border-radius: 999px; padding: 6px 16px; font: inherit; font-weight: 600; cursor: pointer; }
nav.tabs button[aria-selected="true"] { color: var(--text-primary); border-color: var(--text-secondary); }
.tab { display: grid; gap: 16px; }
.tab[hidden] { display: none; }
#tb-resumen tbody tr { cursor: pointer; }
#tb-resumen tbody tr:hover td { background: var(--surface-0); }
nav a { color: var(--text-secondary); text-decoration: none; padding: 4px 10px; border-radius: 999px;
        border: 1px solid var(--border); background: var(--surface-1); font-size: 13px; }
nav a:hover { color: var(--text-primary); }
main { padding: 0 28px 40px; display: grid; gap: 16px; }
section { background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }
section h2 { font-size: 15px; margin: 0 0 4px; font-weight: 650; }
section .sub { color: var(--text-secondary); margin: 0 0 14px; font-size: 13px; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
.tile { border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile .k { color: var(--text-secondary); font-size: 12px; }
.tile .v { font-size: 26px; font-weight: 650; font-variant-numeric: tabular-nums; margin: 2px 0; }
.tile .d { font-size: 12px; color: var(--text-secondary); }
.up { color: var(--good-text); } .down { color: var(--critical-text); }
.legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--text-secondary); margin-bottom: 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 14px; height: 3px; border-radius: 2px; display: inline-block; }
.chart { position: relative; width: 100%; }
.chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.chart text { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--border);
       border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 14px rgba(0,0,0,.12);
       white-space: nowrap; display: none; z-index: 5; }
.tip b { display: block; margin-bottom: 3px; }
.tip .row { display: flex; align-items: center; gap: 6px; }
.tip i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
details { margin-top: 8px; } details summary { cursor: pointer; color: var(--text-secondary); font-size: 12px; }
.tbl { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
th { color: var(--text-secondary); font-weight: 600; position: sticky; top: 0; background: var(--surface-1); }
td.num, th.num { text-align: right; }
.badge { display: inline-flex; align-items: center; gap: 5px; padding: 1px 8px; border-radius: 999px;
         font-size: 12px; border: 1px solid var(--border); white-space: nowrap; }
.badge.aceptada, .badge.confirmada { color: var(--good-text); }
.badge.rechazada { color: var(--critical-text); }
.badge.ajustada { color: var(--text-primary); }
.badge.pendiente { color: var(--text-secondary); }
.filters { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }
.filters button { background: var(--surface-1); color: var(--text-secondary); border: 1px solid var(--border);
       border-radius: 999px; padding: 3px 10px; font: inherit; font-size: 12px; cursor: pointer; }
.filters button[aria-pressed="true"] { color: var(--text-primary); border-color: var(--text-secondary); }
.note { color: var(--text-secondary); font-size: 12px; margin-top: 8px; }
.parlays { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
.parlay { border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; display: grid; gap: 6px; align-content: start; }
.parlay .t { font-weight: 650; display: flex; justify-content: space-between; gap: 8px; }
.parlay ul { margin: 0; padding-left: 18px; font-size: 12.5px; }
.parlay .nums { display: flex; gap: 14px; font-variant-numeric: tabular-nums; font-size: 12.5px; color: var(--text-secondary); }
.parlay .nums b { color: var(--text-primary); font-size: 15px; display: block; }
.est-ganó { color: var(--good-text); } .est-perdió { color: var(--critical-text); }
.est-pendiente, .est-anulada, .est-empate { color: var(--text-secondary); }
.star { color: var(--text-primary); font-weight: 700; }
.calc { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: end; margin-bottom: 12px; }
.calc label { display: grid; gap: 3px; font-size: 12px; color: var(--text-secondary); }
input.ctl { font: inherit; padding: 3px 6px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); }
.res { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 10px; }
.res .tile .v { font-size: 24px; }
.mini { display: flex; gap: 2px; align-items: end; height: 60px; margin-top: 6px; }
.btn { background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--border); border-radius: 999px;
       padding: 2px 10px; font: inherit; font-size: 12px; cursor: pointer; }
select.ctl { font: inherit; padding: 3px 6px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface-1); color: var(--text-primary); }
h3 { font-size: 13px; margin: 14px 0 6px; font-weight: 600; }
</style>
</head>
<body>
<header>
  <h1>NFL-Predictions · Progreso</h1>
  <span class="meta" id="meta"></span>
  <button id="theme" type="button">Modo claro/oscuro</button>
</header>
<nav class="tabs" role="tablist">
  <button type="button" role="tab" data-tab="modelo">Modelo</button>
  <button type="button" role="tab" data-tab="temporada">Temporada</button>
  <button type="button" role="tab" data-tab="partido">Partido</button>
  <button type="button" role="tab" data-tab="apuestas">Apuestas</button>
</nav>
<main>
<div class="tab" id="tab-modelo">
  <section id="vivo">
    <h2>Prueba en vivo 2026</h2>
    <p class="sub">Solo cuentan predicciones guardadas antes de cada kickoff.</p>
    <div class="tiles" id="tiles"></div>
    <h3>Log loss por semana (menor es mejor)</h3>
    <div class="legend" id="lg-vivo"></div>
    <div class="chart" id="ch-vivo"></div>
    <details><summary>Ver tabla</summary><div class="tbl" id="tb-vivo"></div></details>
    <div id="props-vivo"></div>
  </section>

  <div class="grid2" id="historia">
    <section>
      <h2>Log loss por temporada</h2>
      <p class="sub">Menor es mejor. Parámetros elegidos con 2010–2024 (a la izquierda de la línea punteada); 2025 es validación; 2026 es prueba y en vivo.</p>
      <div class="legend" id="lg-ll"></div>
      <div class="chart" id="ch-ll"></div>
      <details><summary>Ver tabla</summary><div class="tbl" id="tb-ll"></div></details>
    </section>
    <section>
      <h2>% de ganadores acertados por temporada</h2>
      <p class="sub">El mercado es la referencia a vencer.</p>
      <div class="legend" id="lg-acc"></div>
      <div class="chart" id="ch-acc"></div>
      <details><summary>Ver tabla</summary><div class="tbl" id="tb-acc"></div></details>
    </section>
  </div>

  <section id="calibracion">
    <h2>Calibración (2010–2025)</h2>
    <p class="sub">Si el modelo dice 70%, ¿el local gana 70% de las veces? Los puntos sobre la diagonal están bien calibrados.</p>
    <div class="legend" id="lg-cal"></div>
    <div class="chart" id="ch-cal" style="max-width:560px"></div>
    <details><summary>Ver tabla</summary><div class="tbl" id="tb-cal"></div></details>
  </section>

  <section id="bitacora">
    <h2>Bitácora de hipótesis</h2>
    <p class="sub">Cada idea con su prueba y su resultado. Se edita en <code>reports/bitacora.json</code>.</p>
    <div class="filters" id="flt"></div>
    <div class="tbl" id="tb-bit"></div>
  </section>
</div>

<div class="tab" id="tab-temporada" hidden>
  <section id="proxima">
    <h2 id="prox-title">Próxima semana</h2>
    <p class="sub"><b>Haz clic en un partido</b> para ver su detalle con jugadores.
      <b>lado vs spread</b> no es el ganador: es el lado que el modelo ve mejor que la línea (p. ej. <i>WAS +3.0</i> = WAS pierde por menos de 3 o gana).
      <b>p_over</b> cerca de 50% = sin ventaja contra la línea de totales.
      <b>⚠ alerta QB</b> = el QB titular aparece en el reporte de lesiones: el modelo no lo sabe, el mercado sí.
      <b>⚑ discrepancia</b> = Kalman (eficiencia) y Elo+QB (resultados) difieren 3+ pts.</p>
    <div class="tbl" id="tb-resumen"></div>
  </section>

  <section id="simulacion">
    <h2>Simulación de la temporada</h2>
    <div id="sim"></div>
  </section>

  <section id="puntos">
    <h2>Puntos por equipo esta semana</h2>
    <p class="sub">Desglose con el mercado como referencia (lo más preciso). Cuadra: puntos = 6.96 × TDs + 3 × FGs.</p>
    <div class="tbl" id="tb-equipos-all"></div>
  </section>

  <section id="eficiencia">
    <h2>Ranking por eficiencia (Kalman)</h2>
    <p class="sub">Fuerza de cada equipo en EPA por jugada, con el QB separado: <b>ofensiva</b> = el resto de la ofensiva (sin QB), <b>defensiva</b> (+ = mejor). No ve récords: ve cómo juegan.</p>
    <div class="tbl" id="tb-ef"></div>
  </section>
</div>

<div class="tab" id="tab-partido" hidden>
  <section>
    <h2>Partido <select id="sel-partido" style="margin-left:8px;font:inherit;padding:3px 6px;border-radius:6px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary)"></select></h2>
    <p class="sub"><b>esperado</b> = lo que el modelo espera para ESTE partido (su promedio reciente ajustado por rival, marcador esperado, QB de hoy y lesiones).
      <b>prom.</b> = su promedio reciente, sin contexto. <b>p10–p90</b> = el 80% de las veces el resultado cae en ese rango.
      <b>P(anota)</b> = que el jugador anote él mismo (por tierra o recibiendo; en un QB solo por tierra).</p>
    <div id="detalle"></div>
  </section>
</div>
<div class="tab" id="tab-apuestas" hidden>
  <section>
    <h2>Calculadora: ¿qué tan probable es esta línea?</h2>
    <p class="sub">Para cuando la casa no ofrece la línea que quieres o la movió. Elige partido, jugador o mercado y escribe la línea:
      el modelo te da la probabilidad de <b>más</b> y de <b>menos</b>, con su cuota justa (sin margen).
      Si escribes la cuota que te ofrecen, te dice si tiene <b>valor</b> (prob × cuota − 1 &gt; 0). Usa líneas en .5 para evitar empates.</p>
    <div class="calc">
      <label>Partido <select class="ctl" id="c-partido"></select></label>
      <label>Mercado <select class="ctl" id="c-quien"></select></label>
      <label>Estadística <select class="ctl" id="c-stat"></select></label>
      <label>Línea <input class="ctl" id="c-linea" type="number" step="0.5" style="width:90px"></label>
      <label>Cuota que te ofrecen <input class="ctl" id="c-cuota" placeholder="-115 o 1.87" style="width:110px"></label>
      <label>para <select class="ctl" id="c-lado"><option value="mas">Más de</option><option value="menos">Menos de</option></select></label>
    </div>
    <div id="c-out"></div>
    <h3>Mi parlay</h3>
    <div id="c-parlay"><p class="note">Agrega selecciones con los botones "+ parlay".</p></div>
  </section>
  <section>
    <h2>Bolsa de puntos</h2>
    <p class="sub">Apuestas simuladas, sin dinero. La bolsa empieza en 100 puntos y apuesta 1 punto a cada parlay sugerido y a cada apuesta marcada con ★.
      Si las probabilidades están bien, la bolsa debería ir cerca de lo <b>esperado</b>. Perder mucho más que eso significaría que el modelo está sobreconfiado.</p>
    <div class="tiles" id="ap-tiles"></div>
    <div id="ap-bolsa"></div>
  </section>
  <section>
    <h2>Parlays sugeridos <span id="ap-sem" class="meta"></span></h2>
    <p class="sub">Las piernas son de partidos distintos, así que se tratan como independientes: la probabilidad y la cuota se multiplican.</p>
    <div class="parlays" id="ap-parlays"></div>
  </section>
  <section>
    <h2>Apuestas de la semana</h2>
    <p class="sub"><b>Casa real</b>: ganador, spread y total, con las cuotas reales de las casas (nflverse). <b>valor</b> = prob × cuota − 1 contra esa cuota.
      La probabilidad de ganador mezcla el modelo con el mercado, porque en pruebas el modelo solo sobreestimaba a los no favoritos.<br>
      <b>Casa simulada</b>: props de jugador. La línea es la mediana de sus últimos 8 partidos y la cuota sale de la probabilidad del modelo con 5% de margen, así que su ganancia esperada siempre es ≈ −5%.
      Que casi todo salga "menos de" es real: en esa línea el over solo pega ~42%, porque las yardas tienen sesgo hacia arriba.<br>
      <b>paga</b> = puntos que ganas por 1 punto apostado. ★ = la apuesta entra a la bolsa.</p>
    <div class="filters"><select class="ctl" id="ap-partido"></select></div>
    <div class="filters" id="ap-tipo"></div>
    <div id="ap-tabla"></div>
  </section>
</div>
</main>

<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmt = (v, d = 3) => v == null ? "—" : (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(d)) : String(v));
const pct = (a, b) => b ? (100 * a / b).toFixed(1) + "%" : "—";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// ---- tema -------------------------------------------------------------------
$("theme").onclick = () => {
  const cur = document.documentElement.dataset.theme ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
  renderCharts();
};
$("meta").textContent = `Generado ${D.generado} · semana a jugar: ${D.resumen.semana_actual}`;

// ---- tablas -----------------------------------------------------------------
function table(el, cols, rows, numeric = []) {
  if (!rows || !rows.length) { el.innerHTML = '<p class="note">Sin datos todavía.</p>'; return; }
  // decimales por columna: todos los números de una columna con el mismo formato
  const dec = cols.map((_, i) => {
    const nums = rows.map(r => r[i]).filter(v => typeof v === "number");
    if (!nums.length || nums.every(Number.isInteger)) return 0;
    return Math.min(3, Math.max(...nums.map(v => { const t = String(+v.toFixed(3)).split(".")[1]; return t ? t.length : 0; })));
  });
  const isNumCol = i => rows.some(r => typeof r[i] === "number");
  let h = "<table><thead><tr>" + cols.map((c, i) => `<th class="${isNumCol(i) ? "num" : ""}">${esc(c)}</th>`).join("") + "</tr></thead><tbody>";
  for (const r of rows) h += "<tr>" + r.map((v, i) => `<td class="${typeof v === "number" ? "num" : ""}">${esc(typeof v === "number" ? v.toFixed(dec[i]) : fmt(v))}</td>`).join("") + "</tr>";
  el.innerHTML = '<div class="tbl">' + h + "</tbody></table></div>";
}
function tableRows(el, obj) { if (!obj) { el.innerHTML = '<p class="note">Sin datos guardados para esta semana.</p>'; return; } table(el, obj.cols, obj.rows); }

// ---- tooltip compartido -----------------------------------------------------
function tip(box) {
  let t = box.querySelector(".tip");
  if (!t) { t = document.createElement("div"); t.className = "tip"; box.appendChild(t); }
  return t;
}
function legend(el, series) {
  el.innerHTML = series.map(s => `<span><i style="background:${css(s.color)}"></i>${esc(s.name)}</span>`).join("");
}

// ---- gráfica de líneas con crosshair ----------------------------------------
function lineChart(box, { xs, series, yFmt, markers = [], h = 260, yPad = 0.1 }) {
  const W = Math.max(320, box.clientWidth), H = h, m = { l: 48, r: 14, t: 12, b: 28 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const vals = series.flatMap(s => s.values).filter(v => v != null);
  if (!vals.length) { box.innerHTML = '<p class="note">Sin datos todavía.</p>'; return; }
  let lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo || Math.abs(hi) * 0.1 || 0.01) * yPad;
  lo -= pad; hi += pad;
  const x = i => m.l + (xs.length === 1 ? iw / 2 : (i * iw) / (xs.length - 1));
  const y = v => m.t + ih - ((v - lo) / (hi - lo)) * ih;
  const ticks = 5, gridC = css("--grid"), axisC = css("--axis");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (let k = 0; k <= ticks; k++) {
    const v = lo + (k * (hi - lo)) / ticks, yy = y(v);
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${yy}" y2="${yy}" stroke="${gridC}" stroke-width="1"/>`;
    s += `<text x="${m.l - 6}" y="${yy + 4}" text-anchor="end">${yFmt(v)}</text>`;
  }
  const every = Math.max(1, Math.ceil(xs.length / 9));
  xs.forEach((v, i) => { if (i % every === 0 || i === xs.length - 1)
    s += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${v}</text>`; });
  s += `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + ih}" y2="${m.t + ih}" stroke="${axisC}"/>`;
  for (const mk of markers) {
    const i = xs.indexOf(mk.x); if (i < 0) continue;
    const xx = x(i) - (xs.length > 1 ? iw / (xs.length - 1) / 2 : 0);
    s += `<line x1="${xx}" x2="${xx}" y1="${m.t}" y2="${m.t + ih}" stroke="${axisC}" stroke-dasharray="3 3"/>`;
    s += `<text x="${xx - 5}" y="${m.t + 10}" text-anchor="end">${mk.label}</text>`;
  }
  for (const se of series) {
    const c = css(se.color); let d = "";
    se.values.forEach((v, i) => { if (v == null) return; d += (d ? "L" : "M") + x(i) + "," + y(v); });
    s += `<path d="${d}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    se.values.forEach((v, i) => { if (v != null && (xs.length < 4))
      s += `<circle cx="${x(i)}" cy="${y(v)}" r="4.5" fill="${c}" stroke="${css("--surface-1")}" stroke-width="2"/>`; });
  }
  s += `<line class="xh" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" stroke="${axisC}" visibility="hidden"/>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
  box.innerHTML = s;
  const svg = box.querySelector("svg"), xh = svg.querySelector(".xh"), t = tip(box);
  svg.querySelector(".hit").addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W;
    const i = xs.length === 1 ? 0 : Math.max(0, Math.min(xs.length - 1, Math.round(((px - m.l) / iw) * (xs.length - 1))));
    xh.setAttribute("x1", x(i)); xh.setAttribute("x2", x(i)); xh.setAttribute("visibility", "visible");
    t.innerHTML = `<b>${xs[i]}</b>` + series.map(se => `<div class="row"><i style="background:${css(se.color)}"></i>${esc(se.name)}: ${se.values[i] == null ? "—" : yFmt(se.values[i])}</div>`).join("");
    t.style.display = "block";
    const left = (x(i) / W) * r.width; t.style.left = Math.min(left + 12, r.width - t.offsetWidth - 4) + "px"; t.style.top = "8px";
  });
  svg.querySelector(".hit").addEventListener("mouseleave", () => { t.style.display = "none"; xh.setAttribute("visibility", "hidden"); });
}

// ---- calibración: puntos + diagonal -----------------------------------------
function calChart(box, groups) {
  const W = Math.max(300, Math.min(560, box.clientWidth)), H = W * 0.8, m = { l: 44, r: 14, t: 10, b: 32 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b, x = v => m.l + v * iw, y = v => m.t + ih - v * ih;
  const g = css("--grid"), a = css("--axis");
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img">`;
  for (let k = 0; k <= 5; k++) { const v = k / 5;
    s += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="${g}"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${(v * 100).toFixed(0)}%</text>`;
    s += `<text x="${x(v)}" y="${H - 12}" text-anchor="middle">${(v * 100).toFixed(0)}%</text>`; }
  s += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="${a}" stroke-dasharray="4 4"/>`;
  s += `<text x="${x(0.5)}" y="${H}" text-anchor="middle">probabilidad predicha (local)</text>`;
  const pts = [];
  for (const gr of groups) for (const p of gr.points) pts.push({ ...p, gr });
  for (const p of pts) {
    const r = Math.max(4, Math.min(9, Math.sqrt(p.n) / 3));
    s += `<circle cx="${x(p.predicha)}" cy="${y(p.real)}" r="${r}" fill="${css(p.gr.color)}" fill-opacity=".85" stroke="${css("--surface-1")}" stroke-width="2"/>`;
  }
  s += "</svg>"; box.innerHTML = s;
  const svg = box.querySelector("svg"), t = tip(box);
  svg.addEventListener("mousemove", ev => {
    const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W, py = ((ev.clientY - r.top) / r.height) * H;
    let best = null, bd = 1e9;
    for (const p of pts) { const d = Math.hypot(x(p.predicha) - px, y(p.real) - py); if (d < bd) { bd = d; best = p; } }
    if (!best || bd > 18) { t.style.display = "none"; return; }
    t.innerHTML = `<b>${esc(best.gr.name)}</b>predicha ${(best.predicha * 100).toFixed(1)}% · real ${(best.real * 100).toFixed(1)}%<br>${best.n} partidos`;
    t.style.display = "block"; t.style.left = Math.min(px / W * r.width + 12, r.width - t.offsetWidth - 4) + "px"; t.style.top = Math.max(0, py / H * r.height - 30) + "px";
  });
  svg.addEventListener("mouseleave", () => t.style.display = "none");
}

// ---- secciones --------------------------------------------------------------
const SER = { elo_qb: { name: "Elo + QB (principal)", color: "--series-1" },
              mercado: { name: "Mercado", color: "--series-2" },
              elo: { name: "Elo base", color: "--series-3" },
              kalman: { name: "Kalman (eficiencia)", color: "--series-4" },
              combinado: { name: "Elo+QB + Kalman", color: "--series-5" } };

function tiles() {
  const R = D.resumen, el = $("tiles");
  if (!R.modelo) { el.innerHTML = '<p class="note">Todavía no hay semanas evaluadas.</p>'; return; }
  const M = R.modelo, K = R.mercado;
  const diff = (a, b, lower) => { const d = a - b; const good = lower ? d < 0 : d > 0;
    return `<span class="${d === 0 ? "" : good ? "up" : "down"}">${d === 0 ? "igual" : (good ? "▲ mejor" : "▼ peor")}</span>`; };
  const t = [
    ["Ganadores acertados", `${M.aciertos}/${M.partidos}`, `mercado ${K.aciertos}/${K.partidos} · ${diff(M.aciertos, K.aciertos, false)}`],
    ["Log loss", M.log_loss.toFixed(3), `mercado ${K.log_loss.toFixed(3)} · ${diff(M.log_loss, K.log_loss, true)}`],
    ["Contra el spread", pct(M.ats_aciertos, M.ats_partidos), `${M.ats_aciertos}/${M.ats_partidos} · rentable desde 52.4%`],
  ];
  if (R.puntos) t.push(["Over/under (propio)", R.puntos["over_under_acierto_%"].toFixed(1) + "%",
    `error del total ${R.puntos.error_total_propio} vs mercado ${R.puntos.error_total_mercado}`]);
  if (R.props && R.props.length) { const p = R.props[R.props.length - 1];
    t.push(["Props: dentro del rango p10–p90", p["rec_yds_dentro_p10_p90_%"].toFixed(0) + "%",
      `yardas de recepción, semana ${p.semana} · objetivo ≈ 80%`]); }
  el.innerHTML = t.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  $("meta").textContent += ` · semanas evaluadas: ${R.semanas_evaluadas.join(", ")}`;
}

function vivoChart() {
  const v = D.vivo; if (!v.length) { $("ch-vivo").innerHTML = '<p class="note">Sin semanas evaluadas.</p>'; return; }
  const weeks = [...new Set(v.map(r => r.semana))].sort((a, b) => a - b);
  const present = ["elo_qb", "mercado", "kalman", "combinado", "elo"].filter(k => v.some(r => r.modelo === k));
  const series = present.map(k => ({ ...SER[k],
    values: weeks.map(w => (v.find(r => r.semana === w && r.modelo === k) || {}).log_loss ?? null) }));
  if (weeks.length >= 2) {
    legend($("lg-vivo"), series);
    lineChart($("ch-vivo"), { xs: weeks.map(w => "Sem " + w), series, yFmt: v => v.toFixed(3), h: 220, yPad: 0.3 });
  } else {
    $("ch-vivo").innerHTML = '<p class="note">La gráfica aparece cuando haya 2 o más semanas evaluadas. Por ahora, la tabla:</p>';
    $("tb-vivo").parentElement.open = true;
  }
  table($("tb-vivo"), ["semana", "modelo", "partidos", "aciertos", "log_loss", "ats"],
    v.map(r => [r.semana, SER[r.modelo].name, r.partidos, r.aciertos, r.log_loss,
                r.ats_partidos ? `${r.ats_aciertos}/${r.ats_partidos}` : "—"]));
  const P = D.resumen.props;
  if (P && P.length) {
    const el = $("props-vivo"); el.innerHTML = "<h3>Props por semana</h3><div></div>";
    const H = { semana: "semana", jugadores: "jugadores", rec_yds_error_medio: "error yds recepción",
      "rec_yds_dentro_p10_p90_%": "recepción en rango %", rush_yds_error_medio: "error yds tierra",
      "rush_yds_dentro_p10_p90_%": "tierra en rango %", pass_yds_error_medio: "error yds pase",
      "pass_yds_dentro_p10_p90_%": "pase en rango %", td_log_loss: "TD log loss" };
    table(el.lastChild, Object.keys(P[0]).map(k => H[k] || k), P.map(r => Object.values(r)));
    el.insertAdjacentHTML("beforeend", '<p class="note">"En rango" = el resultado cayó entre p10 y p90; lo ideal es ≈ 80%. Más alto = rangos demasiado anchos.</p>');
  }
}

function historia() {
  const b = D.backtest, xs = b.map(r => r.temporada), mk = [{ x: 2025, label: "← entrenamiento" }];
  const s1 = ["elo_qb", "mercado", "elo"].map(k => ({ ...SER[k], values: b.map(r => r["log_loss_" + k]) }));
  legend($("lg-ll"), s1);
  lineChart($("ch-ll"), { xs, series: s1, yFmt: v => v.toFixed(3), markers: mk });
  const s2 = ["elo_qb", "mercado", "elo"].map(k => ({ ...SER[k], values: b.map(r => r["aciertos_" + k] * 100) }));
  legend($("lg-acc"), s2);
  lineChart($("ch-acc"), { xs, series: s2, yFmt: v => v.toFixed(1) + "%", markers: mk });
  table($("tb-ll"), ["temporada", "ventana", "partidos", "Elo+QB", "Elo", "Mercado"],
    b.map(r => [r.temporada, r.ventana, r.partidos, r.log_loss_elo_qb, r.log_loss_elo, r.log_loss_mercado]));
  table($("tb-acc"), ["temporada", "Elo+QB %", "Elo %", "Mercado %", "ATS Elo+QB %"],
    b.map(r => [r.temporada, +(r.aciertos_elo_qb * 100).toFixed(1), +(r.aciertos_elo * 100).toFixed(1),
                +(r.aciertos_mercado * 100).toFixed(1), +(r.ats_elo_qb * 100).toFixed(1)]));
}

function calib() {
  const c = D.calibracion;
  const groups = ["elo_qb", "mercado"].map(k => ({ ...SER[k], points: c.filter(r => r.modelo === k && r.n >= 10) }));
  legend($("lg-cal"), groups);
  calChart($("ch-cal"), groups);
  table($("tb-cal"), ["modelo", "partidos", "predicha %", "real %"],
    c.map(r => [SER[r.modelo].name, r.n, +(r.predicha * 100).toFixed(1), +(r.real * 100).toFixed(1)]));
}

function rowsOf(obj) {
  if (!obj) return [];
  return obj.rows.map(r => Object.fromEntries(obj.cols.map((c, i) => [c, r[i]])));
}
function objTable(el, rows, cols, heads) {
  table(el, heads || cols, rows.map(r => cols.map(c => r[c])));
}
let showGame = () => {};
function proxima() {
  const P = D.proxima; $("prox-title").textContent = `Próxima semana: ${P.semana}`;
  const G = rowsOf(P.partidos), T = rowsOf(P.totales), E = rowsOf(P.equipos);
  const Q = rowsOf(P.props_qb), R = rowsOf(P.props_receptores), RB = rowsOf(P.props_corredores);
  if (!G.length) { $("tb-resumen").innerHTML = '<p class="note">Sin predicciones guardadas para esta semana.</p>'; return; }
  const tot = Object.fromEntries(T.map(t => [t.partido, t]));
  objTable($("tb-resumen"), G.map(g => ({ ...g, ...(tot[g.partido] || {}) })),
    ["partido", "gana_modelo", "prob_modelo_%", "prob_mercado_%", "spread_modelo", "spread_kalman", "spread_mercado",
     "discrepa_kalman", "lado_vs_spread", "total_mercado", "total_propio", "p_over_%", "alerta_qb"],
    ["partido", "gana (modelo)", "prob. modelo %", "prob. mercado %", "spread Elo+QB", "spread Kalman", "spread mercado",
     "⚑ discrepancia", "lado vs spread", "total mercado", "total propio", "p_over %", "⚠ alerta QB"]);
  objTable($("tb-equipos-all"), E,
    ["equipo", "rival", "lado", "puntos", "TDs", "TD_pase", "TD_carrera", "TD_def_st", "FGs", "p_3mas_TDs_%", "p_2mas_FGs_%"],
    ["equipo", "rival", "lado", "puntos", "TDs", "TD pase", "TD carrera", "TD def/ST", "FGs", "P(≥3 TDs) %", "P(≥2 FGs) %"]);
  const sel = $("sel-partido");
  sel.innerHTML = G.map((g, i) => `<option value="${i}">${esc(g.partido)}</option>`).join("");
  $("tb-resumen").querySelectorAll("tbody tr").forEach((tr, i) =>
    tr.addEventListener("click", () => { sel.value = i; showGame(); showTab("partido"); }));
  const pick = (rows, a, h) => rows.filter(r => r.team === a || r.team === h);
  showGame = () => {
    const g = G[+sel.value], [away, home] = g.partido.split(" @ ");
    const d = $("detalle");
    d.innerHTML = `<p class="note">QBs: ${esc(g["QBs (visita vs local)"])} · gana (modelo): <b>${esc(g.gana_modelo)}</b> ${g["prob_modelo_%"]}% · mercado ${g["prob_mercado_%"] ?? "—"}%</p>
      ${g.discrepa_kalman ? `<p class="note"><b>⚑ Discrepancia:</b> el Kalman (eficiencia) ve ${esc(g.spread_kalman)} y Elo+QB ${esc(g.spread_modelo)}. En 2011-2024, en partidos así el resultado cayó del lado del Kalman 55% de las veces.</p>` : ""}
      ${g.alerta_qb ? `<p class="note"><b>⚠ Alerta QB:</b> ${esc(g.alerta_qb)}. El modelo usa al titular de siempre; el mercado ya considera que podría no jugar.</p>` : ""}
      <h3>Desglose del spread (puntos, + favorece a ${esc(home)})</h3><div></div>
      <h3>Puntos por equipo</h3><div></div>
      <h3>QBs</h3><div></div>
      <h3>Receptores principales (WR/TE)</h3><div></div>
      <h3>Corredores principales (RB)</h3><div></div>`;
    const divs = d.querySelectorAll(":scope > div");
    objTable(divs[0], [g], ["equipos", "localia", "descanso", "cambio_qb_local", "cambio_qb_visita", "spread_modelo", "spread_kalman", "spread_mercado"],
      ["equipos", "localía", "descanso", "cambio QB local", "cambio QB visita", "= spread Elo+QB", "spread Kalman", "spread mercado"]);
    objTable(divs[1], E.filter(e => e.equipo === away || e.equipo === home),
      ["equipo", "lado", "puntos", "TDs", "TD_pase", "TD_carrera", "TD_def_st", "FGs", "p_3mas_TDs_%", "p_2mas_FGs_%"],
      ["equipo", "lado", "puntos", "TDs", "TD pase", "TD carrera", "TD def/ST", "FGs", "P(≥3 TDs) %", "P(≥2 FGs) %"]);
    objTable(divs[2], pick(Q, away, home),
      ["team", "nombre", "yds_pase_esperado", "yds_pase_prom", "yds_pase_p10", "yds_pase_p90", "td_pase_esperado", "p_2mas_td_pase", "yds_tierra_esperado", "p_anota_td"],
      ["equipo", "nombre", "yds pase esperado", "prom.", "p10", "p90", "TD pase esperado", "P(≥2 TD pase)", "yds tierra esperado", "P(anota)"]);
    objTable(divs[3], pick(R, away, home),
      ["team", "nombre", "position", "targets_esp", "yds_rec_esperado", "yds_rec_prom", "yds_rec_p10", "yds_rec_p90", "recepciones_esperado", "recepciones_prom", "p_anota_td", "practice_status"],
      ["equipo", "nombre", "pos", "targets", "yds rec. esperado", "prom.", "p10", "p90", "recepciones esperado", "prom.", "P(anota)", "práctica"]);
    objTable(divs[4], pick(RB, away, home),
      ["team", "nombre", "acarreos_esp", "yds_tierra_esperado", "yds_tierra_prom", "yds_tierra_p10", "yds_tierra_p90", "yds_rec_esperado", "recepciones_esperado", "p_anota_td", "practice_status"],
      ["equipo", "nombre", "acarreos", "yds tierra esperado", "prom.", "p10", "p90", "yds rec. esperado", "recepciones esperado", "P(anota)", "práctica"]);
  };
  sel.onchange = showGame; showGame();
}

function simulacion() {
  const S = D.simulacion, el = $("sim");
  if (!S) { el.innerHTML = '<p class="note">Todavía no hay simulación (siguiente paso del proyecto).</p>'; return; }
  el.innerHTML = `<p class="sub">${esc(S.nota)} Generada ${esc(S.generado || "")}.</p>
    <div class="filters" id="sim-flt"></div><div class="tbl"></div>`;
  const H = { equipo: "equipo", conferencia: "conf.", division: "división", record_actual: "récord", victorias_proy: "victorias proy.",
    "playoffs_%": "playoffs %", "gana_division_%": "gana división %", "siembra_1_%": "siembra 1 %",
    "campeon_conf_%": "campeón conf. %", "super_bowl_%": "Super Bowl %" };
  let f = "AFC";
  const draw = () => {
    $("sim-flt").innerHTML = ["AFC", "NFC"].map(c => `<button type="button" aria-pressed="${c === f}" data-c="${c}">${c}</button>`).join("");
    $("sim-flt").querySelectorAll("button").forEach(b => b.onclick = () => { f = b.dataset.c; draw(); });
    const ci = S.cols.indexOf("conferencia");
    table(el.querySelector(".tbl"), S.cols.map(c => H[c] || c), S.rows.filter(r => r[ci] === f));
  };
  draw();
}

// ---- apuestas ---------------------------------------------------------------
function apuestas() {
  const A = D.apuestas;
  if (!A) { $("ap-tiles").innerHTML = '<p class="note">Todavía no hay apuestas guardadas: corre apuestas.generar(...) o el ciclo semanal.</p>'; return; }
  const rows = rowsOf(A.apuestas), sem = A.semana;
  const pc = v => v == null ? "—" : (100 * v).toFixed(1) + "%";
  const sgn = v => v == null ? "—" : (v > 0 ? "+" : "") + v.toFixed(2);
  // tiles de la bolsa
  const B = A.bolsa || [];
  const tot = B.reduce((s, r) => s + r.puntos, 0), esp = B.reduce((s, r) => s + r.puntos_esperados, 0);
  const n = B.reduce((s, r) => s + r.apuestas, 0), g = B.reduce((s, r) => s + r.ganadas, 0);
  $("ap-tiles").innerHTML = [
    ["Bolsa", (A.inicial + tot).toFixed(1), `empezó en ${A.inicial}`],
    ["Puntos ganados", sgn(tot), `esperados ${sgn(esp)}`],
    ["Apuestas liquidadas", n, n ? `${g} ganadas (${pct(g, n)})` : "se liquidan cuando se juegan los partidos"],
  ].map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v ${typeof v === "string" && v.startsWith("+") ? "up" : (typeof v === "string" && v.startsWith("-") ? "down" : "")}">${v}</div><div class="d">${d}</div></div>`).join("");
  if (B.length) objTable($("ap-bolsa"), B, ["semana", "apuestas", "ganadas", "puntos", "puntos_esperados", "bolsa"],
    ["semana", "apuestas", "ganadas", "puntos", "esperados", "bolsa"]);
  else $("ap-bolsa").innerHTML = "";
  // parlays de la semana
  $("ap-sem").textContent = `· semana ${sem}`;
  const P = rowsOf(A.parlays).filter(r => r.semana === sem);
  $("ap-parlays").innerHTML = P.length ? P.map(p => `<div class="parlay">
      <div class="t"><span>${esc(p.parlay)}</span><span class="est-${esc(p.estado)}">${esc(p.estado)}</span></div>
      <div class="note" style="margin:0">${esc(p.descripcion)}</div>
      <ul>${p.detalle.split(" + ").map(l => `<li>${esc(l)}</li>`).join("")}</ul>
      <div class="nums"><span>prob.<b>${pc(p.prob)}</b></span><span>cuota<b>${p.cuota.toFixed(2)}</b></span>
        <span>paga<b>+${(p.cuota - 1).toFixed(2)}</b></span><span>gan. esperada<b>${sgn(p.valor)}</b></span></div>
    </div>`).join("") : '<p class="note">Sin parlays para esta semana.</p>';
  // tabla de la semana con filtros
  const wk = rows.filter(r => r.semana === sem);
  const partidos = [...new Set(wk.map(r => r.partido))];
  $("ap-partido").innerHTML = `<option value="">Todos los partidos</option>` + partidos.map(p => `<option>${esc(p)}</option>`).join("");
  const TIPOS = ["Todas", "★ Selección", "Ganador", "Spread", "Total", "Yardas de pase", "Yardas de recepción", "Recepciones", "Yardas por tierra", "Anota TD", "2+ TD de pase"];
  let tipo = "Todas";
  const draw = () => {
    $("ap-tipo").innerHTML = TIPOS.map(t => `<button type="button" aria-pressed="${t === tipo}" data-t="${t}">${t}</button>`).join("");
    $("ap-tipo").querySelectorAll("button").forEach(b => b.onclick = () => { tipo = b.dataset.t; draw(); });
    const pf = $("ap-partido").value;
    const R = wk.filter(r => (!pf || r.partido === pf) && (tipo === "Todas" || (tipo === "★ Selección" ? r.seleccion_modelo : r.tipo === tipo)))
      .sort((a, b) => b.prob - a.prob).slice(0, 300);
    let h = `<table><thead><tr><th></th><th>partido</th><th>apuesta</th><th>tipo</th><th class="num">prob.</th><th class="num">cuota</th>
      <th class="num">americana</th><th class="num">paga</th><th>casa</th><th class="num">valor</th><th>estado</th></tr></thead><tbody>`;
    for (const r of R) h += `<tr><td class="star">${r.seleccion_modelo ? "★" : ""}</td><td>${esc(r.partido)}</td><td>${esc(r.seleccion)}</td>
      <td>${esc(r.tipo)}</td><td class="num">${pc(r.prob)}</td><td class="num">${r.cuota.toFixed(2)}</td><td class="num">${esc(r.cuota_americana)}</td>
      <td class="num">+${(r.cuota - 1).toFixed(2)}</td><td>${esc(r.fuente)}</td>
      <td class="num ${r.valor > 0 ? "up" : ""}">${r.valor == null ? "—" : (100 * r.valor).toFixed(1) + "%"}</td>
      <td class="est-${esc(r.estado)}">${esc(r.estado)}</td></tr>`;
    $("ap-tabla").innerHTML = R.length ? `<div class="tbl" style="max-height:620px">${h}</tbody></table></div>
      <p class="note">${R.length} apuestas${R.length === 300 ? " (se muestran las 300 más probables)" : ""}.</p>` : '<p class="note">Nada con ese filtro.</p>';
  };
  $("ap-partido").onchange = draw;
  draw();
}

// ---- calculadora ------------------------------------------------------------
const C = D.calc;
const sig = x => 1 / (1 + Math.exp(-x)), lgt = p => Math.log(p / (1 - p));
function pMasJugador(st, mu, L) {
  const d = C.dist[st];
  if (!d || mu == null || mu <= 0) return null;
  let k = 0; while (k < d.edges.length && d.edges[k] < mu) k++;
  const q = d.q[k], t = L / mu;
  let c = 0; for (const v of q) if (v > t) c++;
  const p = Math.min(1 - 1e-3, Math.max(1e-3, c / q.length));
  return sig(d.cal[0] + d.cal[1] * lgt(p));
}
function poisMas(lam, L) { const k = Math.floor(L) + 1; let s = 0, t = Math.exp(-lam); for (let i = 0; i < k; i++) { s += t; t *= lam / (i + 1); } return 1 - s; }
function binMas(lam, L, n = 7) { const p = Math.min(0.99, lam / n), k = Math.floor(L) + 1; let s = 0;
  for (let i = 0; i < k; i++) { let c = 1; for (let j = 0; j < i; j++) c = c * (n - j) / (j + 1); s += c * p ** i * (1 - p) ** (n - i); } return 1 - s; }
function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496735) * t + 0.254829592) * t * Math.exp(-x * x)); }
const normMas = (mu, sd, L) => 0.5 * (1 - erf((L - mu) / (sd * Math.SQRT2)));
function cuotaDec(txt) {
  const v = parseFloat(String(txt).replace(",", ".")); if (!isFinite(v)) return null;
  if (Math.abs(v) >= 100) return v > 0 ? 1 + v / 100 : 1 + 100 / Math.abs(v);
  return v > 1 ? v : null;
}
const amer = d => d >= 2 ? "+" + Math.round((d - 1) * 100) : String(Math.round(-100 / (d - 1)));
const STAT_J = [["pass_yds", "Yardas de pase", "pass_yds_media"], ["att", "Intentos de pase", "intentos_esp"], ["td_pase", "TDs de pase", "pass_td_esp"],
  ["rec_yds", "Yardas de recepción", "rec_yds_media"], ["rec", "Recepciones", "rec_media"], ["tgt", "Targets", "targets_esp"],
  ["rush_yds", "Yardas por tierra", "rush_yds_media"], ["car", "Acarreos", "acarreos_esp"], ["td", "TDs anotados (tierra + recepción)", "p_anytime_td"]];
let miParlay = [];
function calc() {
  if (!C) { $("c-out").innerHTML = '<p class="note">Sin datos de props para esta semana.</p>'; return; }
  const J = rowsOf(C.jugadores), G = C.partidos;
  const gids = Object.keys(C.nombres).filter(g => J.some(j => j.game_id === g) || G.some(x => x.game_id === g));
  $("c-partido").innerHTML = gids.map(g => `<option value="${g}">${esc(C.nombres[g])}</option>`).join("");
  const fillQuien = () => {
    const g = $("c-partido").value, P = G.find(x => x.game_id === g);
    const js = J.filter(j => j.game_id === g).sort((a, b) => (a.team + a.position + a.nombre).localeCompare(b.team + b.position + b.nombre));
    $("c-quien").innerHTML = (P ? `<option value="__partido">Partido (puntos, spread)</option>` : "") +
      js.map((j, i) => `<option value="${i}">${esc(j.team)} · ${esc(j.position)} · ${esc(j.nombre)}${j.report_status ? " (" + esc(j.report_status) + ")" : ""}</option>`).join("");
    $("c-quien")._js = js; fillStat();
  };
  const fillStat = () => {
    const g = $("c-partido").value, P = G.find(x => x.game_id === g), w = $("c-quien").value;
    let opts;
    if (w === "__partido") opts = [["total", "Total de puntos"], ["pts_local", `Puntos de ${P.local}`], ["pts_visita", `Puntos de ${P.visita}`],
      ["margen", `Margen de ${P.local} (local − visita)`], ["td_local", `TDs de ${P.local}`], ["td_visita", `TDs de ${P.visita}`]];
    else { const j = $("c-quien")._js[+w]; opts = STAT_J.filter(([, , col]) => j && j[col] != null && j[col] > 0).map(([k, n]) => [k, n]); }
    $("c-stat").innerHTML = opts.map(([k, n]) => `<option value="${k}">${esc(n)}</option>`).join("");
    defLinea(); out();
  };
  const ctx = () => {
    const g = $("c-partido").value, P = G.find(x => x.game_id === g), w = $("c-quien").value, st = $("c-stat").value;
    if (w === "__partido") {
      const mu = { total: P.total, pts_local: P.pts_local, pts_visita: P.pts_visita, margen: P.margen, td_local: P.td_local, td_visita: P.td_visita }[st];
      const sd = st === "total" ? C.sd.total : st === "margen" ? C.sd.margen : C.sd.equipo;
      const f = st.startsWith("td") ? L => binMas(mu, L) : L => normMas(mu, sd, L);
      const lbl = $("c-stat").selectedOptions[0].textContent;
      return { mu, f, nombre: lbl, partido: C.nombres[g], g, step: st.startsWith("td") ? 1 : 0.5 };
    }
    const j = $("c-quien")._js[+w], s = STAT_J.find(x => x[0] === st); if (!j || !s) return null;
    let mu = j[s[2]], f;
    if (st === "td") { mu = -Math.log(1 - j.p_anytime_td); f = L => poisMas(mu, L); }
    else if (st === "td_pase") f = L => poisMas(mu, L);
    else f = L => pMasJugador(st, mu, L);
    return { mu, f, nombre: `${j.nombre} · ${s[1]}`, partido: C.nombres[g], g, step: ["td", "td_pase", "rec", "tgt", "car", "att"].includes(st) ? 1 : 5 };
  };
  const defLinea = () => { const c = ctx(); if (!c) return;
    $("c-linea").value = $("c-stat").value === "margen" ? (Math.round(c.mu * 2) / 2 + 0.5) : (Math.floor(c.mu) + 0.5); };
  const out = () => {
    const c = ctx(); if (!c) { $("c-out").innerHTML = ""; return; }
    const L = parseFloat($("c-linea").value); if (!isFinite(L)) return;
    const pm = c.f(L), pn = 1 - pm, of = cuotaDec($("c-cuota").value), lado = $("c-lado").value;
    const pl_ = lado === "mas" ? pm : pn, val = of ? pl_ * of - 1 : null;
    const isMargen = $("c-stat").value === "margen";
    const P = G.find(x => x.game_id === c.g);
    const txtMas = isMargen ? `${P.local} gana por más de ${L} (${P.local} ${-L > 0 ? "+" : ""}${-L})` : `Más de ${L}`;
    const txtMenos = isMargen ? `${P.visita} ${L > 0 ? "+" : ""}${L} cubre` : `Menos de ${L}`;
    const tileP = (t, p, ld) => `<div class="tile"><div class="k">${esc(t)}</div><div class="v">${(100 * p).toFixed(1)}%</div>
      <div class="d">cuota justa ${(1 / p).toFixed(2)} (${amer(1 / p)}) · casa sim. ${(1 / Math.min(0.97, p * (1 + C.margen_casa))).toFixed(2)}
      <button class="btn" data-l="${ld}" type="button">+ parlay</button></div></div>`;
    // tabla de líneas vecinas
    const st = c.step, base = L, lines = [-3, -2, -1, 0, 1, 2, 3].map(i => base + i * st).filter(x => x >= 0);
    const vec = `<div class="tbl"><table><thead><tr><th>línea</th>${lines.map(x => `<th class="num">${x}</th>`).join("")}</tr></thead><tbody>
      <tr><td>P(más de)</td>${lines.map(x => `<td class="num" style="${x === L ? "font-weight:700" : ""}">${(100 * c.f(x)).toFixed(0)}%</td>`).join("")}</tr>
      <tr><td>P(menos de)</td>${lines.map(x => `<td class="num" style="${x === L ? "font-weight:700" : ""}">${(100 * (1 - c.f(x))).toFixed(0)}%</td>`).join("")}</tr></tbody></table></div>`;
    $("c-out").innerHTML = `<div class="res">
        <div class="tile"><div class="k">${esc(c.nombre)}</div><div class="v">${c.mu.toFixed(c.mu < 5 ? 2 : 1)}</div><div class="d">esperado por el modelo${$("c-stat").value === "td" ? " (TDs promedio)" : ""}</div></div>
        ${tileP(txtMas, pm, "mas")}${tileP(txtMenos, pn, "menos")}
        ${of ? `<div class="tile"><div class="k">Cuota ofrecida ${of.toFixed(2)} (${amer(of)}) · ${lado === "mas" ? "más" : "menos"}</div>
          <div class="v ${val > 0 ? "up" : "down"}">${val > 0 ? "+" : ""}${(100 * val).toFixed(1)}%</div>
          <div class="d">${val > 0 ? "con valor según el modelo" : "sin valor: la casa paga menos de lo que vale"}</div></div>` : ""}
      </div>${vec}<p class="note">Líneas vecinas: útil cuando la casa mueve el número.</p>`;
    $("c-out").querySelectorAll("button[data-l]").forEach(b => b.onclick = () => {
      const m = b.dataset.l === "mas", p = m ? pm : pn;
      miParlay.push({ g: c.g, partido: c.partido, txt: `${c.nombre}: ${m ? txtMas : txtMenos}`, p,
        cuota: of && lado === b.dataset.l ? of : 1 / Math.min(0.97, p * (1 + C.margen_casa)), ofrecida: !!(of && lado === b.dataset.l) });
      drawParlay();
    });
  };
  $("c-partido").onchange = fillQuien; $("c-quien").onchange = fillStat; $("c-stat").onchange = () => { defLinea(); out(); };
  ["c-linea", "c-cuota", "c-lado"].forEach(id => $(id).oninput = out);
  fillQuien();
}
function drawParlay() {
  const el = $("c-parlay");
  if (!miParlay.length) { el.innerHTML = '<p class="note">Agrega selecciones con los botones "+ parlay".</p>'; return; }
  const p = miParlay.reduce((s, x) => s * x.p, 1), c = miParlay.reduce((s, x) => s * x.cuota, 1);
  const mismo = new Set(miParlay.map(x => x.g)).size < miParlay.length;
  el.innerHTML = `<div class="tbl"><table><thead><tr><th>pierna</th><th>partido</th><th class="num">prob.</th><th class="num">cuota</th><th></th></tr></thead><tbody>
    ${miParlay.map((x, i) => `<tr><td>${esc(x.txt)}</td><td>${esc(x.partido)}</td><td class="num">${(100 * x.p).toFixed(1)}%</td>
      <td class="num">${x.cuota.toFixed(2)}${x.ofrecida ? "" : " (sim.)"}</td><td><button class="btn" data-i="${i}" type="button">quitar</button></td></tr>`).join("")}
    </tbody></table></div>
    <div class="res" style="margin-top:10px">
      <div class="tile"><div class="k">Probabilidad del parlay</div><div class="v">${(100 * p).toFixed(1)}%</div><div class="d">1 de cada ${(1 / p).toFixed(1)}</div></div>
      <div class="tile"><div class="k">Cuota total</div><div class="v">${c.toFixed(2)}</div><div class="d">${amer(c)} · paga +${(c - 1).toFixed(2)} por punto</div></div>
      <div class="tile"><div class="k">Ganancia esperada</div><div class="v ${p * c - 1 > 0 ? "up" : "down"}">${p * c - 1 > 0 ? "+" : ""}${(100 * (p * c - 1)).toFixed(1)}%</div>
        <div class="d">por punto apostado</div></div></div>
    ${mismo ? '<p class="note">⚠ Hay piernas del mismo partido: están correlacionadas (p. ej. QB con muchas yardas y su WR también), así que la probabilidad real puede ser distinta del producto.</p>' : ""}
    <button class="btn" id="c-vaciar" type="button">vaciar parlay</button>`;
  el.querySelectorAll("button[data-i]").forEach(b => b.onclick = () => { miParlay.splice(+b.dataset.i, 1); drawParlay(); });
  $("c-vaciar").onclick = () => { miParlay = []; drawParlay(); };
}

function showTab(name) {
  document.querySelectorAll("nav.tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === name));
  document.querySelectorAll(".tab").forEach(t => t.hidden = t.id !== "tab-" + name);
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "modelo") renderCharts();
  scrollTo(0, 0);
}
document.querySelectorAll("nav.tabs button").forEach(b => b.onclick = () => showTab(b.dataset.tab));

const ICON = { aceptada: "✓", confirmada: "✓", rechazada: "✕", ajustada: "≈", pendiente: "…", "en prueba": "◐" };
let filtro = "todas";
function bitacora() {
  const estados = ["todas", ...new Set(D.bitacora.map(r => r.estado))];
  $("flt").innerHTML = estados.map(e => `<button type="button" aria-pressed="${e === filtro}" data-e="${e}">${e}</button>`).join("");
  $("flt").querySelectorAll("button").forEach(b => b.onclick = () => { filtro = b.dataset.e; bitacora(); });
  const rows = D.bitacora.filter(r => filtro === "todas" || r.estado === filtro);
  let h = "<table><thead><tr><th>ID</th><th>Área</th><th>Hipótesis</th><th>Resultado</th><th>Estado</th></tr></thead><tbody>";
  for (const r of rows) h += `<tr><td>${esc(r.id)}</td><td>${esc(r.area)}</td><td>${esc(r.hipotesis)}<div class="note">${esc(r.prueba)}</div></td>
    <td>${esc(r.resultado)}${r.nota ? `<div class="note">${esc(r.nota)}</div>` : ""}</td>
    <td><span class="badge ${esc(r.estado)}">${ICON[r.estado] || "•"} ${esc(r.estado)}</span></td></tr>`;
  $("tb-bit").innerHTML = h + "</tbody></table>";
}

function eficiencia() {
  const E = rowsOf(D.eficiencia);
  objTable($("tb-ef"), E, ["rank", "equipo", "ofensiva", "defensiva", "neto"],
    ["#", "equipo", "ofensiva (sin QB)", "defensiva", "neto"]);
}
function renderCharts() { if (!$("tab-modelo").hidden) { vivoChart(); historia(); calib(); } }
tiles(); proxima(); simulacion(); eficiencia(); bitacora(); apuestas(); calc();
showTab(["modelo", "temporada", "partido", "apuestas"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "modelo");
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderCharts, 150); });
</script>
</body>
</html>
"""
