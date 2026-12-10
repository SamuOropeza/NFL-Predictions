# Fuentes de datos

Verificado el 2026-12-09 con `scripts/auditar_datos.py`. En ese momento, la temporada 2026 tenía datos de juego hasta la **semana 13**, y lesiones y rosters de la **semana 14**.

## 1. nflverse (vía `nflreadpy`): la base de casi todo

Gratis y sin API key. Se actualiza automáticamente durante la temporada. Código: `src/nflpred/ingest/nflverse.py`.

| Dataset | Desde | Para qué lo usamos | Capa |
|---|---|---|---|
| `schedules` | 1999 | resultados, **spread/total/moneyline de cierre**, descanso, techo, superficie, temp, viento, QB titular, **head coach**, árbitro | partido, contexto, evaluación |
| `pbp` | 1999 | EPA, WP, CPOE, success, `xpass` / `pass_oe` (pase sobre lo esperado), y un texto `weather` con **humedad** | equipo, jugador, coaching |
| `player_stats` | 1999 | stats semanales por jugador: yardas, TDs, targets, acarreos | props, valor de jugador |
| `snap_counts` | 2013 | % de snaps: rol real del jugador | valor, reemplazos |
| `ngs_passing/receiving/rushing` | 2016 | Next Gen Stats: separación, tiempo para lanzar, yardas esperadas | eficiencia de jugador |
| `pfr_pass/rush/rec/def` | 2018 | PFR avanzadas: drops, presiones, tackles fallados, yardas tras contacto | eficiencia de jugador |
| `ftn_charting` | 2022 | play-action, RPO, blitz, número de pass rushers | coaching / esquemas |
| `participation` | 2016–**2025** | personal en el campo y coberturas. **No hay 2026** | solo para entrenamiento |
| `rosters_weekly` | 2002 | plantilla de cada semana | disponibilidad |
| `depth_charts` | 2001 | titular vs. reemplazo (desde 2025 son fotos diarias con fecha y hora, no por semana; la columna `season` la agregamos nosotros) | reemplazos |
| `injuries` | 2009 | reporte oficial: Out / Doubtful / Questionable | disponibilidad |
| `trades` | todas | intercambios | movimientos |
| `draft_picks`, `combine` | 1980 / 2000 | prior para novatos y promesas | proyección |
| `contracts`, `players`, `teams` | — | tablas maestras: ids, posición, fecha de nacimiento (edad) | soporte |
| `officials` | 2015 | cuerpo arbitral | contexto (opcional) |

### Descarga completa (2010–2026), verificada el 2026-12-09

- 23 datasets, ~300 MB en `data/raw/` (no se versiona).
- Cada partido jugado desde 2010 tiene play-by-play y spread de cierre: 4,483 partidos, 193 de ellos en 2026.
- ~1% de EPA nulo por temporada: jugadas sin snap (timeouts, fin de cuarto). Es normal.
- `injuries` trae `season` como decimal; se corrige en la limpieza.
- `nflreadpy` falla al unir varias temporadas de `ftn_charting` (zonas horarias `UTC` vs `Etc/UTC`). El código lo resuelve bajando temporada por temporada.

## 2. Lo que nflverse NO trae

| Falta | Fuente propuesta | Notas |
|---|---|---|
| **Coordinadores (OC/DC)** | CSV mantenido a mano (`data/manual/coordinadores.csv`) con datos de Pro-Football-Reference | Solo hay head coach. Mientras tanto, las tendencias se miden con el play-by-play (`pass_oe`, agresividad en 4ª, ritmo) |
| **Pronóstico del clima** para partidos futuros | Open-Meteo (gratis, sin key) | `schedules` solo tiene el clima de partidos ya jugados |
| **Altitud y coordenadas de estadios** | tabla fija `data/manual/estadios.csv` | 30 estadios aprox.; une con `stadium_id` |
| **Líneas de props** (yardas, TDs por jugador) | The Odds API: plan gratuito de 500 créditos al mes. **Opcional, para el final del proyecto** | Las líneas actuales de props entran en el plan gratuito; el **histórico es de pago** |
| Líneas de partido | ya vienen en `schedules` | nflverse publica el spread y el total de la semana siguiente (verificado: los 16 partidos de la semana 15) |

### The Odds API: solo para comparar props contra el mercado (fase final)

Sin tarjeta registrada no genera cargos.

Las props se piden partido por partido, y cada mercado × región × partido cuesta créditos. Con ~16 partidos y 4–5 mercados (yardas de pase, recepción y carrera, anytime TD) en una región salen ~70–80 créditos por semana. Alcanza para lo que queda de la temporada regular, pero no sobra.

**Consecuencia para el diseño:** sin histórico de props, el modelo de props se valida contra las **estadísticas reales** (error absoluto y calibración de cuantiles), no contra la línea de las casas. La comparación contra el mercado en props solo se puede hacer en vivo (semana 14 en adelante).

## 3. Acceso a red

Desde este entorno de trabajo solo se llega a GitHub (donde viven los datos de nflverse). Open-Meteo y The Odds API funcionan normal desde tu computadora. Para usarlas aquí habría que agregar `api.open-meteo.com` y `api.the-odds-api.com` en la configuración de red de Claude.
