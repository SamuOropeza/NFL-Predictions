# Prueba en vivo 2026

Actualizado automáticamente: 2026-12-26 10:52 (hora de CDMX). Solo cuentan predicciones guardadas **antes** de cada kickoff.

## Partidos (Elo + QB = principal; Elo = referencia; Kalman = segunda opinión por eficiencia; combinado = Elo+QB + Kalman)

Log loss: menor es mejor. ATS: % contra el spread (rentable desde 52.4%).

| modelo | semana | partidos | aciertos_% | mercado_aciertos_% | log_loss | mercado_log_loss | ats_% |
|---|---|---|---|---|---|---|---|
| elo_qb | total | 34 | 64.7 | 67.6 | 0.5558 | 0.5963 | 50.0 |
| elo_qb | 14 | 15 | 66.7 | 66.7 | 0.5001 | 0.5292 | 60.0 |
| elo_qb | 15 | 15 | 53.3 | 60.0 | 0.6443 | 0.71 | 40.0 |
| elo_qb | 16 | 4 | 100.0 | 100.0 | 0.4326 | 0.4215 | 50.0 |
| elo | total | 34 | 64.7 | 67.6 | 0.5723 | 0.5963 | 58.8 |
| elo | 14 | 15 | 66.7 | 66.7 | 0.5465 | 0.5292 | 66.7 |
| elo | 15 | 15 | 53.3 | 60.0 | 0.6317 | 0.71 | 53.3 |
| elo | 16 | 4 | 100.0 | 100.0 | 0.4459 | 0.4215 | 50.0 |
| kalman | total | 19 | 73.7 | 63.2 | 0.6018 | 0.6537 | 61.1 |
| kalman | 15 | 15 | 66.7 | 53.3 | 0.6315 | 0.7156 | 57.1 |
| kalman | 16 | 4 | 100.0 | 100.0 | 0.4905 | 0.4215 | 75.0 |
| combinado | total | 19 | 73.7 | 63.2 | 0.598 | 0.6537 | 61.1 |
| combinado | 15 | 15 | 66.7 | 53.3 | 0.6407 | 0.7156 | 64.3 |
| combinado | 16 | 4 | 100.0 | 100.0 | 0.438 | 0.4215 | 50.0 |

## Puntos (total, TDs y FGs)

Error medio del total (propio vs mercado), % de aciertos over/under del modelo propio y error medio de TDs por equipo.

| semana | partidos | error_total_propio | error_total_mercado | over_under_acierto_% | error_TDs_por_equipo |
|---|---|---|---|---|---|
| total | 35 | 10.19 | 9.73 | 48.6 | 1.101 |
| 14 | 15 | 12.86 | 12.37 | 40.0 | 1.463 |
| 15 | 16 | 8.04 | 7.75 | 56.2 | 0.881 |
| 16 | 4 | 8.79 | 7.75 | 50.0 | 0.622 |

## Props

Error medio en yardas (jugadores con rol) y % de veces que el resultado cayó dentro del rango p10–p90 (debería rondar 80%).

| semana | jugadores | rec_yds_error_medio | rec_yds_dentro_p10_p90_% | rush_yds_error_medio | rush_yds_dentro_p10_p90_% | pass_yds_error_medio | pass_yds_dentro_p10_p90_% | td_log_loss |
|---|---|---|---|---|---|---|---|---|
| 14 | 320 | 19.7 | 85.4 | 24.2 | 87.1 | 51.2 | 80.0 | 0.423 |
| 15 | 332 | 23.0 | 83.6 | 21.2 | 85.3 | 57.4 | 80.0 | 0.4612 |
| 16 | 79 | 21.5 | 88.6 | 22.0 | 93.8 | 64.4 | 71.4 | 0.4073 |
