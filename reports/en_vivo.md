# Prueba en vivo 2026

Actualizado automáticamente: 2026-12-22 14:50 (hora de CDMX). Solo cuentan predicciones guardadas **antes** de cada kickoff.

## Partidos (Elo + QB = principal; Elo = referencia; Kalman = segunda opinión por eficiencia; combinado = Elo+QB + Kalman)

Log loss: menor es mejor. ATS: % contra el spread (rentable desde 52.4%).

| modelo | semana | partidos | aciertos_% | mercado_aciertos_% | log_loss | mercado_log_loss | ats_% |
|---|---|---|---|---|---|---|---|
| elo_qb | total | 30 | 60.0 | 63.3 | 0.5722 | 0.6196 | 50.0 |
| elo_qb | 14 | 15 | 66.7 | 66.7 | 0.5001 | 0.5292 | 60.0 |
| elo_qb | 15 | 15 | 53.3 | 60.0 | 0.6443 | 0.71 | 40.0 |
| elo | total | 30 | 60.0 | 63.3 | 0.5891 | 0.6196 | 60.0 |
| elo | 14 | 15 | 66.7 | 66.7 | 0.5465 | 0.5292 | 66.7 |
| elo | 15 | 15 | 53.3 | 60.0 | 0.6317 | 0.71 | 53.3 |
| kalman | total | 15 | 66.7 | 53.3 | 0.6315 | 0.7156 | 57.1 |
| kalman | 15 | 15 | 66.7 | 53.3 | 0.6315 | 0.7156 | 57.1 |
| combinado | total | 15 | 66.7 | 53.3 | 0.6407 | 0.7156 | 64.3 |
| combinado | 15 | 15 | 66.7 | 53.3 | 0.6407 | 0.7156 | 64.3 |

## Puntos (total, TDs y FGs)

Error medio del total (propio vs mercado), % de aciertos over/under del modelo propio y error medio de TDs por equipo.

| semana | partidos | error_total_propio | error_total_mercado | over_under_acierto_% | error_TDs_por_equipo |
|---|---|---|---|---|---|
| total | 31 | 10.37 | 9.98 | 48.4 | 1.163 |
| 14 | 15 | 12.86 | 12.37 | 40.0 | 1.463 |
| 15 | 16 | 8.04 | 7.75 | 56.2 | 0.881 |

## Props

Error medio en yardas (jugadores con rol) y % de veces que el resultado cayó dentro del rango p10–p90 (debería rondar 80%).

| semana | jugadores | rec_yds_error_medio | rec_yds_dentro_p10_p90_% | rush_yds_error_medio | rush_yds_dentro_p10_p90_% | pass_yds_error_medio | pass_yds_dentro_p10_p90_% | td_log_loss |
|---|---|---|---|---|---|---|---|---|
| 14 | 320 | 19.7 | 85.4 | 24.2 | 87.1 | 51.2 | 80.0 | 0.423 |
| 15 | 332 | 23.0 | 83.6 | 21.2 | 85.3 | 57.4 | 80.0 | 0.4612 |
