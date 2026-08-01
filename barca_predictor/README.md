# Barça Predictor 2026-2027

Proyecto end-to-end de Machine Learning y Sports Analytics para predecir resultados y proyectar la temporada 2026-2027 del FC Barcelona en LaLiga, con un dashboard interactivo en Power BI.

## Stack

- **Ingesta:** Python (`requests`, `pandas`) — Football-Data.co.uk (resultados históricos) + Understat vía `understatapi` (xG)
- **Almacenamiento:** MySQL (esquema relacional normalizado, 4 tablas)
- **Feature engineering:** SQL (window functions) + Python (ELO rating secuencial)
- **Modelado:** XGBoost (clasificación multiclase L/E/V), con búsqueda de hiperparámetros por validación temporal (`TimeSeriesSplit`) y class weights balanceados
- **Simulación:** Monte Carlo vectorizado con NumPy (10,000 simulaciones de temporada completa, 380 partidos)
- **Visualización:** Power BI

## Pipeline

```
01_ingesta_football_data.py       → históricos LaLiga 2018-2026 (Football-Data.co.uk)
02_ingesta_understat_xg.py        → xG por partido (Understat)
03_normalizar_y_merge.py          → normalización de nombres de equipo + merge (99.9% match)
04_cargar_mysql.py                → carga a MySQL (esquema en schema_mysql.sql)
05_feature_engineering.sql        → vistas SQL con medias móviles (forma reciente, xG)
06_calcular_elo.py                → ELO rating secuencial, partido a partido
07_generar_dataset_features.py    → dataset final consolidado para entrenamiento
08_entrenar_modelo.py             → modelo baseline XGBoost
09_entrenar_modelo_mejorado.py    → modelo con class weights + tuning de hiperparámetros
10_simulacion_monte_carlo.py      → calendario real Barça 2026-27 + simulación de liga completa
```

## Resultados del modelo

| Métrica | Baseline | Mejorado |
|---|---|---|
| F1-macro | 0.407 | **0.441** |
| Log-Loss | 1.037 | **1.015** |
| Recall Empate | 0.12 | **0.23** |
| Accuracy | 0.49 | 0.48 |

El modelo mejorado prioriza F1-macro y calibración de probabilidades sobre accuracy crudo, dado el fuerte desbalance de clases inherente al fútbol (Local > Visitante > Empate). Un accuracy de ~48-50% para predicción de resultado exacto es consistente con la literatura de sports analytics y el techo de predictibilidad conocido del fútbol.

## Simulación 2026-2027 (10,000 simulaciones)

- **Probabilidad de título del Barça: 57.6%**
- **Puntos proyectados: 76.8 (promedio)**
- **Probabilidad de clasificar a Champions (top 4): 97.3%**

## Limitaciones conocidas (documentadas explícitamente)

- El calendario de liga completa (380 partidos, 20 equipos) se genera algorítmicamente (método del círculo), no reproduce el orden exacto del sorteo oficial — sí garantiza que cada equipo enfrenta a los demás una vez en casa y una de visita.
- Las features de ELO y forma reciente se fijan una vez al estado de fin de temporada 2025-26 y no se actualizan dinámicamente partido a partido dentro de cada simulación.
- Los 3 equipos recién ascendidos (Racing de Santander, Málaga, Deportivo) no tienen histórico propio; se les asigna un ELO inicial conservador (1350) y features de forma en el promedio de la liga.

## Dashboard

3 páginas en Power BI: Resumen Ejecutivo (proyección de temporada), Análisis Partido a Partido (calendario y probabilidades del Barça), Métricas del Modelo (matriz de confusión, calibración, feature importance).

### Página 1 — Resumen Ejecutivo
![Resumen Ejecutivo](assets/screenshots/pagina1_resumen.png)

### Página 2 — Análisis Partido a Partido
![Calendario y Predicciones](assets/screenshots/pagina2_calendario.png)

### Página 3 — Métricas del Modelo
![Métricas del Modelo](assets/screenshots/pagina3_metricas.png)

---
*Proyecto de portafolio — Daniel Gallardo Monsalves*
