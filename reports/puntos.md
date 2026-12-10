# Modelo de puntos: total, TDs y field goals (2026-12-10)

Módulo: `src/nflpred/models/scoring.py`. En el panel: `panel.predecir_puntos(semana)`.

## Idea

Para cada equipo, la regresión se ajusta con 2011–2024:
- **TDs y FGs esperados**: su ofensiva reciente + lo que permite la defensa rival + el spread del modelo Elo+QB (ya incluye al QB de hoy) + localía + ambiente de anotación de la liga + eficiencia (EPA por jugada de ofensiva y defensa) + ritmo (jugadas por partido) + techo.
- **TDs por tipo**: pase, carrera y defensa o equipos especiales, según la mezcla reciente del equipo. En la liga: 60% / 34% / 6%.
- **Distribuciones**: los TDs siguen una Binomial(7, λ/7), porque varían menos que una Poisson al haber pocos drives. Los FGs siguen una Poisson.

Dos versiones:

| Versión | Qué usa | Para qué |
|---|---|---|
| **propio** (`total_propio`) | Solo nuestros datos | Comparar contra la línea de over/under |
| **con mercado** (desglose por equipo) | Agrega los puntos implícitos del mercado, (total ± spread)/2 | Desglose más preciso de TDs, FGs y tipos de TD |

## Resultados

**Total del partido** (error medio en puntos; menor es mejor):

| Ventana | Propio | Mercado | Over/under del propio |
|---|---|---|---|
| 2011–24 | 10.66 | **10.44** | 49.7% |
| 2025 | 10.66 | **10.42** | 49.8% |
| 2026 | 11.07 | **10.52** | 48.7% |

**El mercado le gana al modelo propio en totales.** Ese mercado es muy eficiente. El P(over) propio, una vez calibrado, queda cerca de 50% en todos los partidos: la diferencia contra la línea casi no trae información.

**Dato curioso:** de 2024 a 2026 el mercado puso totales ~1.1–1.5 puntos por debajo de lo que realmente se anotó. Nuestro modelo tiene menos sesgo (−0.25 en 2026). Aun así, partido por partido el ruido (σ ≈ 14 pts) es mucho mayor que ese sesgo.

**TDs por equipo** (error medio):

| Ventana | Con mercado | Propio | Promedio reciente |
|---|---|---|---|
| 2011–24 | **1.046** | 1.061 | 1.093 |
| 2025 | **1.084** | 1.106 | 1.143 |
| 2026 | **1.084** | 1.104 | 1.161 |

**FGs:** ninguna versión le gana al promedio (error ≈ 1.00). Los field goals son muy difíciles de predecir; el valor esperado sirve de referencia, sin más.

**Calibración de P(≥k TDs)** con la Binomial (predicho / real):

| | ≥1 | ≥2 | ≥3 | ≥4 | ≥5 |
|---|---|---|---|---|---|
| 2025 | 0.94 / 0.93 | 0.76 / 0.76 | 0.49 / 0.48 | 0.23 / 0.25 | 0.08 / 0.10 |
| 2026 | 0.94 / 0.93 | 0.76 / 0.74 | 0.49 / 0.48 | 0.24 / 0.25 | 0.08 / 0.10 |

## Pendiente

El clima (viento y lluvia) afecta los totales, pero para partidos futuros hace falta un pronóstico (Open-Meteo). Es candidato a mejora.
