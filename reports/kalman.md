# Rating por eficiencia (Filtro de Kalman): resultados (2026-12-17)

Módulo: `src/nflpred/team/kalman.py`. En el panel: `panel.predecir_kalman(semana)`.

## Idea

Cada equipo tiene dos fuerzas ocultas, en EPA por jugada: **ofensiva** y **defensiva**. Cada partido da dos mediciones con ruido:

- EPA de la ofensiva local = media + localía + ofensiva local − defensiva visita + ruido
- EPA de la ofensiva visita = media − localía + ofensiva visita − defensiva local + ruido

Entre partidos, las fuerzas caminan al azar. Entre temporadas regresan 50% hacia el promedio y su incertidumbre crece. El filtro mantiene la covarianza completa (64 × 64): si DET le gana a GB, eso también ajusta lo que creemos de los rivales de GB.

**QB separado del resto del equipo:** la ofensiva se mide sin el QB, restándole su aporte (valor del QB × 50% de las jugadas). Al predecir se suma el QB de hoy.

## Resultados

Correlación con el margen real, 2011–2024:

| Modelo | Correlación |
|---|---|
| Kalman sin separar al QB | 0.376 |
| **Kalman con QB separado** | **0.399** |
| Elo + QB | 0.400 |
| Mercado | 0.431 |

Separar al QB ayuda mucho, y el Kalman llega al nivel del Elo+QB usando solo eficiencia. Pero los dos se parecen mucho (correlación 0.86 entre ellos).

**Combinación Elo+QB + Kalman** (log loss, comparación pareada contra Elo+QB):

| Ventana | Mejora | z |
|---|---|---|
| 2011–24 | +0.0016 | +1.8 |
| 2025 | −0.0018 | −0.6 |
| 2026 | −0.0029 | −0.9 |

**No mejora fuera de entrenamiento.** Las variantes sin tiempo basura y con recorte de EPA en ±1.5 tampoco.

**Partidos donde los dos modelos discrepan** (diferencia de 3 a 6 puntos):

| Ventana | Partidos | El resultado cae del lado del Kalman |
|---|---|---|
| 2011–24 | 494 | 55.5% (z ≈ 2.5) |
| 2025–26 | 59 | 52.5% (muestra chica) |

## Decisión

- **No reemplaza al modelo principal.**
- **Se guarda cada semana** como segunda opinión (`semana_XX_kalman.csv`) y como combinación (`semana_XX_combinado.csv`), y se evalúa en vivo junto a Elo+QB.
- **El panel y el dashboard marcan ⚑** cuando el Kalman y Elo+QB discrepan 3 puntos o más: son partidos donde el récord y el juego real cuentan historias distintas.
- Al cierre de la temporada revisamos si en vivo se confirma el patrón de las discrepancias.

En la semana 15 marca tres partidos: NE @ KC (el Kalman queda junto al mercado), BAL @ PIT (igual, junto al mercado) y DAL @ LA. ARI queda en el lugar 32 de 32 por eficiencia.
