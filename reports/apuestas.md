# Casa de apuestas simulada (H23)

Todo es en **puntos**, sin dinero. La pestaña *Apuestas* del dashboard muestra la bolsa, los parlays y todas las apuestas de la semana con filtros.

## Mercados
| Mercado | Línea y cuota | Probabilidad |
|---|---|---|
| Ganador | cuota real (nflverse) | mezcla modelo + mercado (0.14·logit modelo + 0.94·logit mercado) |
| Spread | línea y cuota reales | logística sobre (spread del modelo − línea) |
| Total | línea y cuota reales | P(over) calibrada del modelo de puntos |
| Yardas de pase / recepción / tierra, recepciones | línea = mediana de los últimos 8 partidos (a .5); cuota de la casa simulada | P(over/under) del modelo, calibrada |
| Anota TD, 2+ TD de pase | cuota de la casa simulada | probabilidad del modelo |

La **casa simulada** paga 1 / (p·1.05), con 5% de margen.

## Prueba histórica (2024-2026)
- **Partidos contra cuotas reales:** el modelo no tiene ventaja. El ROI es ≈ −2% y el modelo sobreestima a los no favoritos. La mezcla con el mercado mejora el log loss (0.600 contra 0.602), pero casi nunca da valor.
- **Props:** ya calibradas, las probabilidades cuadran con la realidad. El ROI contra líneas simuladas no mide ventaja real, porque una casa de verdad es más fina.

## Bolsa de puntos
- **Inicio:** 100 puntos.
- **Apuestas:** 1 punto a cada parlay sugerido y a cada apuesta ★, que son las de valor ≥ 3% contra la casa real y las 10 de jugador más probables.
- **Lectura:** con la casa simulada, perder ≈ 5% es lo esperado si las probabilidades están bien. Perder mucho más indica sobreconfianza.
- **Congelado:** las apuestas se guardan antes del kickoff y no se rehacen una vez empezado el partido.

## Calculadora (H24)

En la pestaña *Apuestas*: eliges partido, jugador o mercado, estadística y línea, y obtienes P(más), P(menos), la cuota justa, el valor contra la cuota que te ofrecen y las líneas vecinas. También puedes armar tu propio parlay.

- **Jugadores:** media × distribución de real/esperado (2011-2024), calibrada. Cubre yardas de pase, recepción y tierra, recepciones, targets, acarreos, intentos de pase y TDs (Poisson).
- **Partidos:**
  - Total: Normal(total con mercado, 13.2).
  - Puntos por equipo: Normal(esperados, 9.2).
  - Margen: Normal(línea + 0.1·(modelo − línea), 12.7).
  - TDs por equipo: Binomial(7, λ/7).
- **Parlay propio:** multiplica probabilidades y cuotas, y avisa si hay piernas del mismo partido, porque están correlacionadas.
- **Límite:** la calibración se ajustó en la línea de la mediana, así que en líneas muy alejadas es menos confiable.
- **En Python:** `apuestas.calcular("DJ Moore", "rec", 3.5)`.
