# Modelo de props: resultados (2026-12-09)

Módulo: `src/nflpred/models/props.py`. En vivo: `src/nflpred/predict_props.py`.

## Estructura (tres niveles)

1. **Volumen del equipo** (regresión lineal, 2011–2024): intentos de pase y acarreos según el ritmo del equipo, lo que permite el rival, spread, total, QB suplente y RB1 fuera × estilo terrestre.
2. **Reparto:** participación reciente de cada jugador en targets y acarreos (λ = 0.85), renormalizada entre los que juegan hoy. Si alguien falta, su volumen se reparte entre los demás.
3. **Eficiencia:** yardas por target, por acarreo y por intento, encogidas hacia el promedio de su posición. Se multiplican por la defensa rival (efecto parcial: α = 0.5 pase, 0.75 carrera) y, en recepción, por la calidad del QB de hoy frente al habitual.

- **TDs:** Poisson con λ escalada por los puntos implícitos del equipo ((total ± spread)/2).
- **Distribuciones:** cuantiles empíricos de real/predicho en 2011–2024, por nivel de media.

## Contra un baseline ingenuo (promedio reciente del jugador)

Error absoluto medio (menor es mejor). Jugadores con rol (promedio reciente ≥ 15 yardas, ≥ 1.5 recepciones o QB con ≥ 100 yardas).

| Stat | Entrenamiento 2011–24 | Validación 2025 | Prueba 2026 |
|---|---|---|---|
| Yardas de recepción | **22.70** vs 23.11 (z = 10.9) | **21.61** vs 21.88 (z = 2.0) | **22.61** vs 22.82 (z = 1.3) |
| Recepciones | **1.64** vs 1.65 (z = 5.6) | **1.56** vs 1.58 (z = 2.2) | **1.59** vs 1.61 (z = 1.3) |
| Yardas por tierra | **22.80** vs 23.77 (z = 12.7) | **22.03** vs 22.78 (z = 3.1) | **22.11** vs 23.27 (z = 3.7) |
| Yardas de pase | **60.14** vs 62.90 (z = 8.5) | **58.13** vs 61.32 (z = 2.7) | **58.70** vs 62.01 (z = 2.4) |
| Anytime TD (log loss) | **0.446** vs 0.489 | **0.429** vs 0.469 | **0.420** vs 0.463 |

El modelo gana en las cinco stats y en las tres ventanas. Donde más gana es en yardas por tierra y de pase: ahí el contexto (marcador esperado, defensa, QB) pesa más.

## Calibración (fuera de entrenamiento)

- **Anytime TD:** cuando predice 15%, ocurre 14.7%; cuando predice 25%, 23.9%; cuando predice 55%, 55.4%.
- **Cuantiles de yardas:** p25/p50/p75/p90 caen cerca de su objetivo (p. ej., yardas de pase en 2026: 0.26 / 0.48 / 0.76 / 0.91). El p10 de recepción sale alto (≈ 0.18) por los muchos partidos con 0 recepciones. No afecta a líneas típicas.

## Lo que todavía no sabemos

**Si le gana a las casas.** No hay histórico gratuito de líneas de props, así que esto mide contra un baseline razonable, no contra el mercado. La comparación con las líneas reales es la fase final (The Odds API) o se hace a mano con algunas líneas por semana.

## Uso en vivo

```
cd src
python -m nflpred.predict_props --week 14
```

Cada corrida crea un archivo con fecha y hora. El reporte final de lesiones sale el viernes: corre el miércoles para el jueves y otra vez el sábado para el domingo. Para evaluar, se usa la última corrida anterior a cada kickoff.


## Química QB–receptor (H15, 2026-12-24)

- **Pareja entre temporadas:** no hay un efecto de pareja estable en eficiencia. En volumen la señal es débil.
- **QB suplente:** la química que sí existe es que **el favorito del titular no lo es del suplente**. Con suplente, el receptor #1 recibe 0.5 targets menos de lo que el modelo esperaba antes, y los secundarios los absorben.
- **Corrección:** el reparto de targets se aplana como participación^γ, con γ=0.95 con el titular y γ=0.90 con el suplente (calibrado 2011-2023).

| Favoritos con QB suplente, 2024-2026 | antes | después |
|---|---|---|
| sesgo de targets | −0.53 | −0.17 |
| sesgo de yardas | −4.1 | −1.3 |
| RMSE yardas | 34.04 | 33.68 |
