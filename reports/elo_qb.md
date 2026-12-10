# Elo + ajuste por QB: resultados (2026-12-09)

Primera pieza de la capa de jugadores (`src/nflpred/players/qb.py`).

## Idea

1. **Valor de cada QB** = EPA por dropback, con más peso en lo reciente (λ = 0.98 por partido) y encogido hacia un nivel de reemplazo (−0.10 EPA/dropback) con un peso de 300 jugadas. Un QB con pocas jugadas se parece al de reemplazo; uno con miles de jugadas vale lo que muestran sus datos.
2. **QB habitual del equipo** = promedio de largo plazo del valor de sus titulares (memoria de 0.97 por partido). El Elo del equipo ya trae ese nivel incorporado.
3. **Ajuste** = 0.75 × 37 dropbacks × (valor del titular de hoy − QB habitual), en puntos. Si juega el de siempre, ≈ 0. Si entra un suplente, el ajuste es negativo.
4. El ajuste también cuenta al actualizar el Elo: **perder con un suplente castiga menos el rating del equipo**.

Con el ajuste, K baja de 20 a 17: parte de las oscilaciones que antes perseguía el Elo eran cambios de QB. Parámetros en `config/elo_qb_params.json`, elegidos solo con 2010–2024.

## Desempeño

| Ventana | Log loss Elo | Log loss Elo + QB | Log loss mercado | Aciertos Elo + QB | Aciertos mercado |
|---|---|---|---|---|---|
| Entrenamiento 2010–24 | 0.630 | **0.623** | 0.610 | 64.6% | 66.4% |
| Validación 2025 | 0.633 | **0.619** | 0.607 | 65.8% | 66.2% |
| Prueba 2026 sem 1–13 | 0.611 | **0.600** | 0.612 | 67.7% | 67.7% |

**¿La mejora es real?** Diferencia de log loss partido por partido (Elo − Elo+QB):

| Ventana | Mejora media | Error estándar | z |
|---|---|---|---|
| Entrenamiento | 0.0075 | 0.0018 | 4.2 |
| Validación | 0.0134 | 0.0067 | 2.0 |
| Prueba | 0.0113 | 0.0078 | 1.5 |

Va en la misma dirección en las tres ventanas y es significativa en entrenamiento y validación. En validación, la brecha contra el mercado se reduce a la mitad (de 0.026 a 0.012).

Contra el spread sigue cerca de 50%, como es de esperar: el mercado también ve los cambios de QB.

## Semana 14

La diferencia media contra el mercado baja de **6.1 a 3.1 puntos de probabilidad**. El ajuste actúa justo donde debe:

| Partido | QB | Ajuste (pts local) | Elo | Elo + QB | Mercado |
|---|---|---|---|---|---|
| MIN @ NE | DeVito (suplente) por Maye | −5.6 | 49% | **29%** | 33% |
| CHI @ MIA | Kyle McCord | −6.3 | 14% | **11%** | 11% |
| PIT @ JAX | Rudolph (suplente) por Rodgers | +2.3 | 59% | **65%** | 72% |

## Limitaciones y siguientes pasos

- Solo usa dropbacks. Las carreras diseñadas del QB todavía no cuentan (subestima a QBs corredores).
- Los novatos arrancan en nivel de reemplazo. Un prior por posición de draft los mejoraría (`players/projection.py`).
- En el backtest se usa el titular que realmente jugó. En vivo se usa el titular proyectado por nflverse, que puede cambiar con el reporte de lesiones del viernes.
