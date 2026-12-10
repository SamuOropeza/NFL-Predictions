# Elo base: resultados (2026-12-09)

Elo con localía, diferencia de descanso, multiplicador por margen y regresión entre temporadas. Ratings "calentados" desde 1999. Parámetros elegidos **solo** con 2010–2024 (por log loss) y guardados en `config/elo_params.json`.

| Parámetro | Valor | Lectura |
|---|---|---|
| K | 20 | velocidad de aprendizaje |
| Localía | 40 Elo ≈ 1.7 pts | |
| Regresión entre temporadas | 40% hacia la media | |
| Descanso | 4 Elo por día de diferencia (tope ±7) | una semana de bye ≈ 1.2 pts |
| Elo por punto | 23.3 | ajustado por mínimos cuadrados |

## Desempeño

| Ventana | Partidos | Log loss Elo | Log loss mercado | Aciertos Elo | Aciertos mercado | % contra spread |
|---|---|---|---|---|---|---|
| Entrenamiento 2010–24 | 4,066 | 0.630 | **0.610** | 64.8% | **66.4%** | 50.4% |
| Validación 2025 | 284 | 0.633 | **0.607** | 64.8% | **66.2%** | 50.4% |
| Prueba 2026 sem 1–13 | 192 | **0.611** | 0.612 | 65.6% | **67.7%** | 54.8% |

Menor log loss es mejor. La referencia es el moneyline de cierre sin comisión.

**Lectura honesta**
- En 4,000+ partidos el mercado le gana al Elo con claridad, y contra el spread el Elo está en ~50%, que es lo esperado para un modelo que solo ve resultados.
- En 2026 el Elo queda empatado con el mercado en log loss y con 54.8% contra el spread. Con 186 partidos, el error estándar de ese porcentaje es ±3.6 pts: **no es evidencia de ventaja**, es ruido compatible con 50%.
- Está bien calibrado: en entrenamiento, cuando dice 65%, el local gana ~65%.

## Dónde falla y por qué (semana 14)

Las mayores diferencias contra el mercado coinciden con **QBs suplentes**, que el Elo no puede ver:

| Partido | Elo P(local) | Mercado | Causa |
|---|---|---|---|
| MIN @ NE | 49% | 33% | NE juega con Tommy DeVito (Drake Maye fuera desde la semana 13) |
| PIT @ JAX | 59% | 72% | PIT juega con Mason Rudolph (Aaron Rodgers fuera desde la semana 12) |

Este es el primer objetivo de la capa de jugadores: un ajuste por QB (valor del titular − valor del suplente).
