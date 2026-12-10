# WR, TE y RB: resultados (2026-12-09)

Módulo: `src/nflpred/players/skill.py`. Evaluación reproducible: `scripts/evaluar_skill.py`.

## Idea

aporte de un jugador = volumen esperado × (eficiencia − reemplazo de su posición)

- **Volumen:** targets y acarreos por partido, con más peso en lo reciente (λ = 0.98).
- **Eficiencia:** EPA por target o por acarreo, encogida hacia el reemplazo (pesos de 240 targets y 50 acarreos).
- **Reemplazo** (jugadores con poco volumen, 2010–2024): WR 0.052, TE 0.115, RB −0.016 EPA/target; RB −0.093 EPA/acarreo.
- **Ajuste del equipo** = 0.5 × (aporte de los que juegan hoy − aporte habitual).

## Resultado: mejora mínima, no significativa

| Ventana | Elo+QB | Elo+QB+skill | Mejora | z |
|---|---|---|---|---|
| Entrenamiento 2010–24 | 0.6226 | 0.6216 | 0.0010 | 1.7 |
| Validación 2025 | 0.6191 | 0.6186 | 0.0005 | 0.2 |
| Prueba 2026 sem 1–13 | 0.5998 | 0.5965 | 0.0033 | 1.3 |

Solo en partidos donde falta alguien importante (ajuste > 1 pt): 2010–24 sin mejora (z = −0.2, n = 617); 2025–26 mejora 0.015 (z = 1.7, n = 55).

El ajuste típico es de ±0.7 puntos (95% de los partidos por debajo de 1.4). Es mucho menor que el del QB (hasta ±6).

## Decisión

**No entra al modelo de partidos por ahora.** La mejora va en la dirección correcta, pero es del tamaño del ruido. Además, en vivo obligaría a predecir quién juega a partir del reporte de lesiones, lo que agrega error justo donde la señal es más débil.

**Sí se queda como motor de props.** El volumen esperado y la eficiencia por jugador son exactamente las piezas de una predicción de yardas o TDs. En props la señal individual es la que importa, no se diluye en el resultado del partido.

Lo revisamos de nuevo al final de temporada con más partidos de 2025–26.
