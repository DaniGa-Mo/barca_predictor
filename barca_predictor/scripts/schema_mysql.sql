-- =========================================================
-- schema_mysql.sql
-- Esquema de base de datos para el proyecto Barca Predictor
-- Motor: MySQL (probado con MySQL 8.x / Workbench)
-- =========================================================

CREATE DATABASE IF NOT EXISTS barca_predictor CHARACTER SET utf8mb4;
USE barca_predictor;

-- =========================================================
-- Tabla 1: Equipos (catalogo)
-- =========================================================
CREATE TABLE IF NOT EXISTS Equipos (
    equipo_id       INT AUTO_INCREMENT PRIMARY KEY,
    nombre          VARCHAR(100) NOT NULL UNIQUE,
    nombre_corto    VARCHAR(20),
    pais            VARCHAR(50) DEFAULT 'España',
    fundacion       INT
) ENGINE=InnoDB;

-- =========================================================
-- Tabla 2: Partidos (una fila = un partido)
-- =========================================================
CREATE TABLE IF NOT EXISTS Partidos (
    partido_id              INT AUTO_INCREMENT PRIMARY KEY,
    temporada               VARCHAR(9) NOT NULL,          -- ej. '2023-2024'
    jornada                 INT NULL,                     -- se completa mas adelante si hace falta
    fecha                   DATE NOT NULL,
    equipo_local_id         INT NOT NULL,
    equipo_visitante_id     INT NOT NULL,
    goles_local              INT,
    goles_visitante          INT,
    xg_local                  DECIMAL(4,2),
    xg_visitante                DECIMAL(4,2),
    resultado                    CHAR(1),                 -- 'L' local / 'E' empate / 'V' visitante gana
    dias_descanso_local           INT NULL,                -- se calcula despues via SQL (window functions)
    dias_descanso_visitante      INT NULL,
    FOREIGN KEY (equipo_local_id) REFERENCES Equipos(equipo_id),
    FOREIGN KEY (equipo_visitante_id) REFERENCES Equipos(equipo_id),
    UNIQUE KEY uq_partido (temporada, fecha, equipo_local_id, equipo_visitante_id),
    CONSTRAINT chk_resultado CHECK (resultado IN ('L','E','V'))
) ENGINE=InnoDB;

-- =========================================================
-- Tabla 3: Estadisticas_Equipo (formato largo: 1 fila = equipo en un partido)
-- =========================================================
CREATE TABLE IF NOT EXISTS Estadisticas_Equipo (
    stat_id             INT AUTO_INCREMENT PRIMARY KEY,
    partido_id          INT NOT NULL,
    equipo_id           INT NOT NULL,
    es_local             BOOLEAN NOT NULL,
    goles_favor          INT,
    goles_contra          INT,
    xg_favor               DECIMAL(4,2),
    xg_contra                DECIMAL(4,2),
    tiros                      INT,
    tiros_a_puerta               INT,
    corners                        INT,
    tarjetas_amarillas               INT,
    tarjetas_rojas                     INT,
    elo_pre_partido                      DECIMAL(6,1) NULL,  -- se completa en feature engineering
    puntos_obtenidos                        INT,
    FOREIGN KEY (partido_id) REFERENCES Partidos(partido_id),
    FOREIGN KEY (equipo_id) REFERENCES Equipos(equipo_id)
) ENGINE=InnoDB;

-- =========================================================
-- Tabla 4: Jugadores_Rendimiento (se carga en una etapa posterior,
-- requiere scraping de FBref a nivel jugador -- estructura lista
-- desde ya para no tener que migrar el esquema despues)
-- =========================================================
CREATE TABLE IF NOT EXISTS Jugadores_Rendimiento (
    rendimiento_id      INT AUTO_INCREMENT PRIMARY KEY,
    partido_id           INT NOT NULL,
    equipo_id             INT NOT NULL,
    jugador_nombre         VARCHAR(100) NOT NULL,
    posicion                 VARCHAR(20),
    minutos_jugados             INT,
    goles                         INT DEFAULT 0,
    asistencias                     INT DEFAULT 0,
    xg_individual                     DECIMAL(4,2),
    xa_individual                        DECIMAL(4,2),
    titular                                 BOOLEAN DEFAULT TRUE,
    lesionado_flag                             BOOLEAN DEFAULT FALSE,
    FOREIGN KEY (partido_id) REFERENCES Partidos(partido_id),
    FOREIGN KEY (equipo_id) REFERENCES Equipos(equipo_id)
) ENGINE=InnoDB;
