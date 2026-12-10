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

## Pruebas rechazadas (2026-12-10)

Dos ideas que sonaban razonables y que los datos rechazaron. El código queda en `players/qb.py` como opciones apagadas (`season_reset`, `draft_prior`) para retomarlas cuando exista el rating de equipo por eficiencia.

**A. Reiniciar el "QB habitual" cada temporada** (caso KC @ CIN: Burrow +1.4 porque el QB habitual de CIN todavía incluye a los suplentes de 2025).
- Entrenamiento: reinicio de 25% → empate (0.6226 contra 0.6226). Reinicios mayores empeoran (100% → 0.6254).
- Validación + prueba: peor (0.6125 contra 0.6113). En las semanas 1–2, donde debería ayudar, z = −1.9.
- **Por qué falla:** el Elo también arrastra la temporada anterior. CIN entra a la semana 14 en el lugar 13 del Elo pese a ir 8-4, porque carga las derrotas de 2025 con Browning y Flacco (9 de 17 partidos). El +1.4 de Burrow compensa justo eso. No es doble conteo: es una corrección de la memoria del Elo.

**B. Prior por posición de draft** (caso LAC @ LV: Mendoza, pick #1, arranca en nivel de reemplazo).
- Los QBs de primera ronda rinden cerca del promedio en sus primeros 300 dropbacks (≈ −0.01 EPA/db). A partir del pick 100 rinden como reemplazo (−0.11).
- Aun así, usarlo como prior **empeora** la predicción de resultados: en entrenamiento 0.6228 contra 0.6226 y, en los primeros 8 inicios de novatos de picks ≤ 100, 0.6200 contra 0.6160 (z = −1.3).
- **Por qué falla:** los equipos con novato pierden más de lo que sugiere su EPA. El prior pesimista captura justo eso. El EPA del QB no es todo lo que cambia cuando entra un novato.

**Conclusión:** las dos inconsistencias son en realidad síntomas de que el Elo mezcla QB y resto del equipo con memoria de resultados. El arreglo de fondo es el punto C: un rating de equipo por eficiencia que separe QB y resto del equipo.
