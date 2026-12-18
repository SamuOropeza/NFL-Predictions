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
        "bitacora": progreso.bitacora().to_dicts(),
    })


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
h3 { font-size: 13px; margin: 14px 0 6px; font-weight: 600; }
</style>
</head>
<body>
<header>
  <h1>NFL-Predictions · Progreso</h1>
  <span class="meta" id="meta"></span>
  <button id="theme" type="button">Modo claro/oscuro</button>
</header>
<nav>
  <a href="#vivo">En vivo</a><a href="#historia">Historia</a><a href="#calibracion">Calibración</a>
  <a href="#proxima">Próxima semana</a><a href="#eficiencia">Eficiencia</a><a href="#bitacora">Bitácora</a>
</nav>
<main>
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

  <section id="proxima">
    <h2 id="prox-title">Próxima semana</h2>
    <p class="sub"><b>lado_vs_spread</b> no es el ganador: es el lado que el modelo ve mejor que la línea (p. ej. <i>WAS +3.0</i> = WAS pierde por menos de 3 o gana).
      <b>p_over</b> cerca de 50% = sin ventaja contra la línea de totales.
      <b>⚠ alerta QB</b> = el QB titular aparece en el reporte de lesiones: el modelo no lo sabe, el mercado sí.
      <b>⚑ discrepancia</b> = Kalman (eficiencia) y Elo+QB (resultados) difieren 3+ pts: partidos donde récord y juego real cuentan historias distintas.</p>
    <div class="tbl" id="tb-resumen"></div>
    <h3 style="margin-top:18px">Ver un partido <select id="sel-partido" style="margin-left:8px;font:inherit;padding:3px 6px;border-radius:6px;border:1px solid var(--border);background:var(--surface-1);color:var(--text-primary)"></select></h3>
    <div id="detalle"></div>
  </section>

  <section id="eficiencia">
    <h2>Ranking por eficiencia (Kalman)</h2>
    <p class="sub">Fuerza de cada equipo en EPA por jugada, con el QB separado: <b>ofensiva</b> = el resto de la ofensiva (sin QB), <b>defensiva</b> (+ = mejor). Es la segunda opinión del modelo: no ve récords, ve cómo juegan.</p>
    <div class="tbl" id="tb-ef"></div>
  </section>

  <section id="bitacora">
    <h2>Bitácora de hipótesis</h2>
    <p class="sub">Cada idea con su prueba y su resultado. Se edita en <code>reports/bitacora.json</code>.</p>
    <div class="filters" id="flt"></div>
    <div class="tbl" id="tb-bit"></div>
  </section>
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
function proxima() {
  const P = D.proxima; $("prox-title").textContent = `Próxima semana: ${P.semana}`;
  const G = rowsOf(P.partidos), T = rowsOf(P.totales), E = rowsOf(P.equipos);
  const Q = rowsOf(P.props_qb), R = rowsOf(P.props_receptores);
  if (!G.length) { $("tb-resumen").innerHTML = '<p class="note">Sin predicciones guardadas para esta semana.</p>'; return; }
  const tot = Object.fromEntries(T.map(t => [t.partido, t]));
  objTable($("tb-resumen"), G.map(g => ({ ...g, ...(tot[g.partido] || {}) })),
    ["partido", "gana_modelo", "prob_modelo_%", "prob_mercado_%", "spread_modelo", "spread_kalman", "spread_mercado",
     "discrepa_kalman", "lado_vs_spread", "total_mercado", "total_propio", "p_over_%", "alerta_qb"],
    ["partido", "gana (modelo)", "prob. modelo %", "prob. mercado %", "spread Elo+QB", "spread Kalman", "spread mercado",
     "⚑ discrepancia", "lado vs spread", "total mercado", "total propio", "p_over %", "⚠ alerta QB"]);
  const sel = $("sel-partido");
  sel.innerHTML = G.map((g, i) => `<option value="${i}">${esc(g.partido)}</option>`).join("");
  const show = () => {
    const g = G[+sel.value], [away, home] = g.partido.split(" @ ");
    const d = $("detalle");
    d.innerHTML = `<p class="note">QBs: ${esc(g["QBs (visita vs local)"])}</p>
      ${g.discrepa_kalman ? `<p class="note"><b>⚑ Discrepancia:</b> el Kalman (eficiencia) ve ${esc(g.spread_kalman)} y Elo+QB ${esc(g.spread_modelo)}. En 2011-2024, en partidos así el resultado cayó del lado del Kalman 55% de las veces.</p>` : ""}
      ${g.alerta_qb ? `<p class="note"><b>⚠ Alerta QB:</b> ${esc(g.alerta_qb)}. El modelo usa al titular de siempre; el mercado ya considera que podría no jugar.</p>` : ""}
      <h3>Desglose del spread (puntos, + favorece a ${esc(home)})</h3><div></div>
      <h3>Puntos por equipo</h3><div></div>
      <h3>QBs</h3><div></div>
      <h3>Receptores principales</h3><div></div>
      <h3>Corredores principales</h3><div></div>`;
    const divs = d.querySelectorAll(":scope > div");
    objTable(divs[0], [g], ["equipos", "localia", "descanso", "cambio_qb_local", "cambio_qb_visita", "spread_modelo", "spread_kalman", "spread_mercado"],
      ["equipos", "localía", "descanso", "cambio QB local", "cambio QB visita", "= spread Elo+QB", "spread Kalman", "spread mercado"]);
    objTable(divs[1], E.filter(e => e.equipo === away || e.equipo === home),
      ["equipo", "lado", "puntos", "TDs", "TD_pase", "TD_carrera", "TD_def_st", "FGs", "p_3mas_TDs_%", "p_2mas_FGs_%"],
      ["equipo", "lado", "puntos", "TDs", "TD pase", "TD carrera", "TD def/ST", "FGs", "P(≥3 TDs) %", "P(≥2 FGs) %"]);
    const qc = ["team", "nombre", "pass_yds_media", "pass_td_esp", "p_pase_td_2mas", "rush_yds_media", "p_anota_td"].filter(c => !Q.length || c in Q[0]);
    objTable(divs[2], Q.filter(q => q.team === away || q.team === home), qc,
      qc.map(c => ({ team: "equipo", pass_yds_media: "yds pase", pass_td_esp: "TD pase esp.", p_pase_td_2mas: "P(≥2 TD pase)",
                     rush_yds_media: "yds tierra", p_anota_td: "P(anota él)" }[c] || c)));
    objTable(divs[3], R.filter(r => r.team === away || r.team === home),
      ["team", "nombre", "position", "rec_yds_media", "rec_yds_p10", "rec_yds_p90", "rec_media", "rush_yds_media", "p_anota_td"],
      ["equipo", "nombre", "pos", "yds recepción", "p10", "p90", "recepciones", "yds tierra", "P(anota)"]);
    const RB = rowsOf(P.props_corredores);
    objTable(divs[4], RB.filter(r => r.team === away || r.team === home),
      ["team", "nombre", "acarreos_esp", "rush_yds_media", "rush_yds_p10", "rush_yds_p90", "rec_yds_media", "rec_media", "p_anota_td"],
      ["equipo", "nombre", "acarreos", "yds tierra", "p10", "p90", "yds recepción", "recepciones", "P(anota)"]);
  };
  sel.onchange = show; show();
}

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
function renderCharts() { vivoChart(); historia(); calib(); }
tiles(); renderCharts(); proxima(); eficiencia(); bitacora();
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderCharts, 150); });
</script>
</body>
</html>
"""
