# Clima (H20)

Datos: viento y temperatura MEDIDOS en el partido (nflverse `schedules`), 2010-2025, partidos al aire libre.

| Viento (mph) | real − línea del total | yardas de pase real/esperado |
|---|---|---|
| 0-5 | +1.6 | 1.007 |
| 6-10 | +0.2 | 0.967 |
| 11-15 | −1.3 | 0.950 |
| 16+ | −0.7 | 0.915 |
| domo | +1.4 | 1.009 |

- **Totales:** el mercado mueve la línea 0.07 pts/mph y lo real cae 0.26 pts/mph. El ajuste es −0.20 pts por mph arriba de 5 (validación 2024-25: −0.14).
- **Props:** el viento afecta la eficiencia del pase, no los intentos. Los factores son 1 − 0.0045·(viento−3) para pase y TDs de pase y 1 − 0.0040·(viento−3) para recepción. La carrera no cambia.
- **Temperatura:** sin efecto.
- **En vivo:** se usa el pronóstico de Open-Meteo (gratis, sin clave), con el viento promedio de las 3 horas del partido. Bajo techo y con techo retráctil el viento es 0. Se guarda en `predictions/<temporada>/clima_semana_XX.csv`.
- **Riesgo:** la calibración usa viento medido y el pronóstico tiene más ruido, así que el efecto real debería ser algo menor. Queda pendiente medirlo en vivo.
