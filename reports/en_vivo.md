# Prueba en vivo 2026

Actualizado automáticamente: 2026-12-19 14:50 (hora de CDMX). Solo cuentan predicciones guardadas **antes** de cada kickoff.

## Partidos (Elo + QB = principal; Elo = referencia; Kalman = segunda opinión por eficiencia; combinado = Elo+QB + Kalman)

Log loss: menor es mejor. ATS: % contra el spread (rentable desde 52.4%).

| modelo | semana | partidos | aciertos_% | mercado_aciertos_% | log_loss | mercado_log_loss | ats_% |
|---|---|---|---|---|---|---|---|
| elo_qb | total | 16 | 68.8 | 68.8 | 0.4799 | 0.5077 | 56.2 |
| elo_qb | 14 | 15 | 66.7 | 66.7 | 0.5001 | 0.5292 | 60.0 |
| elo_qb | 15 | 1 | 100.0 | 100.0 | 0.1769 | 0.1846 | 0.0 |
| elo | total | 16 | 68.8 | 68.8 | 0.5235 | 0.5077 | 62.5 |
| elo | 14 | 15 | 66.7 | 66.7 | 0.5465 | 0.5292 | 66.7 |
| elo | 15 | 1 | 100.0 | 100.0 | 0.1785 | 0.1846 | 0.0 |
| kalman | total | 1 | 100.0 | 100.0 | 0.1889 | 0.2005 |  |
| kalman | 15 | 1 | 100.0 | 100.0 | 0.1889 | 0.2005 |  |
| combinado | total | 1 | 100.0 | 100.0 | 0.1643 | 0.2005 |  |
| combinado | 15 | 1 | 100.0 | 100.0 | 0.1643 | 0.2005 |  |

## Puntos (total, TDs y FGs)

Error medio del total (propio vs mercado), % de aciertos over/under del modelo propio y error medio de TDs por equipo.

| semana | partidos | error_total_propio | error_total_mercado | over_under_acierto_% | error_TDs_por_equipo |
|---|---|---|---|---|---|
| total | 16 | 12.29 | 11.69 | 37.5 | 1.406 |
| 14 | 15 | 12.86 | 12.37 | 40.0 | 1.463 |
| 15 | 1 | 3.68 | 1.5 | 0.0 | 0.545 |

## Props

Error medio en yardas (jugadores con rol) y % de veces que el resultado cayó dentro del rango p10–p90 (debería rondar 80%).

| semana | jugadores | rec_yds_error_medio | rec_yds_dentro_p10_p90_% | rush_yds_error_medio | rush_yds_dentro_p10_p90_% | pass_yds_error_medio | pass_yds_dentro_p10_p90_% | td_log_loss |
|---|---|---|---|---|---|---|---|---|
| 14 | 320 | 19.7 | 85.4 | 24.2 | 87.1 | 51.2 | 80.0 | 0.423 |
| 15 | 21 | 28.1 | 75.0 | 14.9 | 100.0 | 62.5 | 100.0 | 0.7267 |
