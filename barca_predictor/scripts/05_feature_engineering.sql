-- =========================================================
-- 05_feature_engineering.sql
-- Crea vistas con features de forma reciente para cada equipo,
-- usando Window Functions sobre Estadisticas_Equipo + Partidos.
--
-- Regla de oro anti data-leakage: TODAS las medias moviles usan
-- "ROWS BETWEEN N PRECEDING AND 1 PRECEDING" -- es decir, excluyen
-- el partido actual. El modelo nunca debe "ver" el resultado del
-- partido que esta tratando de predecir.
-- =========================================================

USE barca_predictor;

-- ---------------------------------------------------------
-- VISTA 1: Forma reciente general (ultimos 5 partidos, sin
-- distinguir local/visitante) -- xG, goles, puntos
-- ---------------------------------------------------------
CREATE OR REPLACE VIEW vista_forma_reciente AS
SELECT
    ee.stat_id,
    ee.partido_id,
    ee.equipo_id,
    p.fecha,
    p.temporada,
    ee.es_local,

    -- Media movil de xG a favor, ultimos 5 partidos (excluye el actual)
    ROUND(AVG(ee.xg_favor) OVER (
        PARTITION BY ee.equipo_id
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ), 2) AS xg_promedio_ultimos_5,

    -- Media movil de xG en contra, ultimos 5 (mide solidez defensiva reciente)
    ROUND(AVG(ee.xg_contra) OVER (
        PARTITION BY ee.equipo_id
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ), 2) AS xg_contra_promedio_ultimos_5,

    -- Forma en puntos, ultimos 5 partidos (0 a 15)
    SUM(ee.puntos_obtenidos) OVER (
        PARTITION BY ee.equipo_id
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ) AS puntos_ultimos_5,

    -- Goles a favor / en contra promedio, ultimos 5 (senal mas ruidosa que xG,
    -- pero util como feature complementaria)
    ROUND(AVG(ee.goles_favor) OVER (
        PARTITION BY ee.equipo_id
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ), 2) AS goles_favor_promedio_ultimos_5,

    -- Dias de descanso desde el partido anterior (cualquiera, local o visitante)
    DATEDIFF(
        p.fecha,
        LAG(p.fecha) OVER (PARTITION BY ee.equipo_id ORDER BY p.fecha)
    ) AS dias_descanso

FROM Estadisticas_Equipo ee
JOIN Partidos p ON p.partido_id = ee.partido_id;


-- ---------------------------------------------------------
-- VISTA 2: Forma especifica local/visitante (ultimos 5 partidos
-- EN ESE MISMO ROL) -- el rendimiento de local no se mezcla con
-- el de visitante, porque suelen ser muy distintos
-- ---------------------------------------------------------
CREATE OR REPLACE VIEW vista_forma_local_visitante AS
SELECT
    ee.stat_id,
    ee.partido_id,
    ee.equipo_id,
    p.fecha,
    ee.es_local,

    SUM(ee.puntos_obtenidos) OVER (
        PARTITION BY ee.equipo_id, ee.es_local
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ) AS puntos_ultimos_5_mismo_rol,

    ROUND(AVG(ee.xg_favor) OVER (
        PARTITION BY ee.equipo_id, ee.es_local
        ORDER BY p.fecha
        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
    ), 2) AS xg_promedio_ultimos_5_mismo_rol

FROM Estadisticas_Equipo ee
JOIN Partidos p ON p.partido_id = ee.partido_id;


-- ---------------------------------------------------------
-- VISTA 3: Dataset final "ancho" listo para ML -- una fila por
-- partido, con features del local y del visitante lado a lado,
-- mas el target (resultado)
-- ---------------------------------------------------------
CREATE OR REPLACE VIEW vista_dataset_features AS
SELECT
    p.partido_id,
    p.temporada,
    p.fecha,
    el.nombre AS equipo_local,
    ev.nombre AS equipo_visitante,

    -- Features del equipo LOCAL
    fl.xg_promedio_ultimos_5      AS xg_local_ultimos_5,
    fl.xg_contra_promedio_ultimos_5 AS xg_contra_local_ultimos_5,
    fl.puntos_ultimos_5            AS forma_local_ultimos_5,
    fl.dias_descanso                AS descanso_local,
    flv.puntos_ultimos_5_mismo_rol   AS forma_local_en_casa_ultimos_5,

    -- Features del equipo VISITANTE
    fv.xg_promedio_ultimos_5      AS xg_visitante_ultimos_5,
    fv.xg_contra_promedio_ultimos_5 AS xg_contra_visitante_ultimos_5,
    fv.puntos_ultimos_5            AS forma_visitante_ultimos_5,
    fv.dias_descanso                AS descanso_visitante,
    fvv.puntos_ultimos_5_mismo_rol   AS forma_visitante_fuera_ultimos_5,

    -- Diferenciales (a veces mas predictivos que los valores absolutos)
    (fl.xg_promedio_ultimos_5 - fv.xg_promedio_ultimos_5) AS diff_xg_forma,
    (fl.dias_descanso - fv.dias_descanso) AS diff_descanso,

    -- Target
    p.resultado

FROM Partidos p
JOIN Equipos el ON el.equipo_id = p.equipo_local_id
JOIN Equipos ev ON ev.equipo_id = p.equipo_visitante_id

JOIN vista_forma_reciente fl
    ON fl.partido_id = p.partido_id AND fl.equipo_id = p.equipo_local_id
JOIN vista_forma_reciente fv
    ON fv.partido_id = p.partido_id AND fv.equipo_id = p.equipo_visitante_id

JOIN vista_forma_local_visitante flv
    ON flv.partido_id = p.partido_id AND flv.equipo_id = p.equipo_local_id
JOIN vista_forma_local_visitante fvv
    ON fvv.partido_id = p.partido_id AND fvv.equipo_id = p.equipo_visitante_id

ORDER BY p.fecha;
