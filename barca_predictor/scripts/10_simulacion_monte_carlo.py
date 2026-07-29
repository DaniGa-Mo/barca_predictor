"""
10_simulacion_monte_carlo.py
-----------------------------------------------------------
Simula la temporada 2026/27 completa de LaLiga (20 equipos, 380
partidos) para estimar probabilidad de titulo, y genera ademas
las predicciones partido a partido del calendario REAL del Barca
(fuente: calendario oficial RFEF, publicado 30/06/2026).

Dos piezas distintas, con distinto nivel de precision:

  A) CALENDARIO REAL DEL BARCA (38 partidos, fechas y rivales
     oficiales) -> predicciones individuales para el dashboard
     (Pagina 1 y 2).

  B) CALENDARIO SINTETICO DE LIGA COMPLETA (380 partidos, todos
     contra todos ida/vuelta, generado algoritmicamente porque
     no necesitamos el orden EXACTO de jornada para estimar la
     probabilidad de titulo -- solo necesitamos que cada equipo
     enfrente a todos los demas, una vez en casa y una de visita,
     que es una propiedad garantizada por el formato de LaLiga
     sin importar el orden real del sorteo.

SIMPLIFICACION EXPLICITA: las features de forma/ELO se calculan
UNA VEZ a partir del ultimo estado conocido de cada equipo (fin
de temporada 2025/26) y se mantienen FIJAS para las 380 predicciones.
No se actualiza el ELO partido a partido dentro de la simulacion
(eso requeriria recalcular predicciones en cada uno de los miles
de escenarios, con un costo computacional mucho mayor). Es una
limitacion conocida y razonable para un proyecto de portafolio --
se documenta explicitamente en vez de ocultarla.

Requisitos:
    pip install sqlalchemy pymysql pandas numpy joblib

Uso:
    python 10_simulacion_monte_carlo.py
-----------------------------------------------------------
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sqlalchemy import create_engine, text
import os

DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "CAMBIAR_PASSWORD")
DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = os.getenv("MYSQL_PORT", "3309")
DB_NAME = "barca_predictor"

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "data" / "processed"

N_SIMULACIONES = 10000
ELO_PROMOVIDO = 1350.0  # ELO inicial conservador para equipos recien ascendidos
REGRESION_ENTRE_TEMPORADAS = 0.75

FEATURES = [
    "xg_local_ultimos_5", "xg_contra_local_ultimos_5",
    "forma_local_ultimos_5", "descanso_local", "forma_local_en_casa_ultimos_5",
    "xg_visitante_ultimos_5", "xg_contra_visitante_ultimos_5",
    "forma_visitante_ultimos_5", "descanso_visitante", "forma_visitante_fuera_ultimos_5",
    "diff_xg_forma", "diff_descanso",
    "elo_local", "elo_visitante", "diff_elo",
]

# --- Calendario REAL del Barca 2026/27 (fuente: RFEF, 30/06/2026) --------
CALENDARIO_BARCA = [
    (1, "2026-08-16", "Athletic Club", "Casa"),
    (2, "2026-08-23", "Elche", "Fuera"),
    (3, "2026-08-30", "Rayo Vallecano", "Casa"),
    (4, "2026-09-06", "Valencia", "Fuera"),
    (5, "2026-09-13", "Levante", "Fuera"),
    (6, "2026-09-16", "Racing de Santander", "Casa"),
    (7, "2026-09-20", "Sevilla", "Fuera"),
    (8, "2026-10-11", "Getafe", "Casa"),
    (9, "2026-10-18", "Real Betis", "Fuera"),
    (10, "2026-10-25", "Real Madrid", "Casa"),
    (11, "2026-11-01", "Alaves", "Casa"),
    (12, "2026-11-08", "Atletico Madrid", "Fuera"),
    (13, "2026-11-22", "Villarreal", "Casa"),
    (14, "2026-11-29", "Deportivo", "Fuera"),
    (15, "2026-12-06", "Celta Vigo", "Casa"),
    (16, "2026-12-13", "Malaga", "Fuera"),
    (17, "2026-12-20", "Real Sociedad", "Casa"),
    (18, "2027-01-03", "Espanyol", "Fuera"),
    (19, "2027-01-10", "Osasuna", "Fuera"),
    (20, "2027-01-17", "Elche", "Casa"),
    (21, "2027-01-24", "Alaves", "Fuera"),
    (22, "2027-01-31", "Valencia", "Casa"),
    (23, "2027-02-07", "Atletico Madrid", "Casa"),
    (24, "2027-02-14", "Villarreal", "Fuera"),
    (25, "2027-02-21", "Levante", "Casa"),
    (26, "2027-02-28", "Athletic Club", "Fuera"),
    (27, "2027-03-07", "Real Betis", "Casa"),
    (28, "2027-03-14", "Deportivo", "Casa"),
    (29, "2027-03-21", "Rayo Vallecano", "Fuera"),
    (30, "2027-04-04", "Sevilla", "Casa"),
    (31, "2027-04-11", "Racing de Santander", "Fuera"),
    (32, "2027-04-18", "Espanyol", "Casa"),
    (33, "2027-04-21", "Celta Vigo", "Fuera"),
    (34, "2027-05-02", "Osasuna", "Casa"),
    (35, "2027-05-09", "Real Madrid", "Fuera"),
    (36, "2027-05-16", "Real Sociedad", "Fuera"),
    (37, "2027-05-23", "Malaga", "Casa"),
    (38, "2027-05-30", "Getafe", "Fuera"),
]

EQUIPOS_PROMOVIDOS = ["Racing de Santander", "Malaga", "Deportivo"]

# Los 20 equipos confirmados para LaLiga 2026/27 (17 ya en el historico +
# 3 recien ascendidos). La tabla Equipos tiene 28 registros en total --
# TODOS los equipos que aparecieron en las 8 temporadas del historico,
# incluyendo descendidos que ya no compiten (Almeria, Huesca, etc.) --
# asi que hay que filtrar explicitamente, o el calendario de liga completa
# se arma con equipos que no juegan esta temporada.
EQUIPOS_2026_27 = [
    "Barcelona", "Real Madrid", "Atletico Madrid", "Athletic Club", "Villarreal",
    "Real Betis", "Real Sociedad", "Sevilla", "Valencia", "Getafe", "Espanyol",
    "Alaves", "Celta Vigo", "Rayo Vallecano", "Osasuna", "Levante", "Elche",
] + EQUIPOS_PROMOVIDOS  # 17 + 3 = 20


def get_engine():
    conn_str = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
    return create_engine(conn_str)


def obtener_estado_actual_equipos(engine) -> pd.DataFrame:
    """
    Devuelve el ultimo estado conocido (fin de temporada 2025/26) de
    cada equipo: ELO, xG reciente, forma general, forma casa/fuera.
    """
    query = text("""
        WITH ultimo_general AS (
            SELECT equipo_id, xg_promedio_ultimos_5, xg_contra_promedio_ultimos_5,
                   puntos_ultimos_5, dias_descanso,
                   ROW_NUMBER() OVER (PARTITION BY equipo_id ORDER BY fecha DESC) AS rn
            FROM vista_forma_reciente
        ),
        ultimo_casa AS (
            SELECT equipo_id, puntos_ultimos_5_mismo_rol AS forma_casa,
                   ROW_NUMBER() OVER (PARTITION BY equipo_id ORDER BY fecha DESC) AS rn
            FROM vista_forma_local_visitante WHERE es_local = 1
        ),
        ultimo_fuera AS (
            SELECT equipo_id, puntos_ultimos_5_mismo_rol AS forma_fuera,
                   ROW_NUMBER() OVER (PARTITION BY equipo_id ORDER BY fecha DESC) AS rn
            FROM vista_forma_local_visitante WHERE es_local = 0
        ),
        ultimo_elo AS (
            SELECT equipo_id, elo_pre_partido,
                   ROW_NUMBER() OVER (PARTITION BY equipo_id ORDER BY partido_id DESC) AS rn
            FROM Estadisticas_Equipo WHERE elo_pre_partido IS NOT NULL
        )
        SELECT e.nombre,
               g.xg_promedio_ultimos_5, g.xg_contra_promedio_ultimos_5,
               g.puntos_ultimos_5, g.dias_descanso,
               c.forma_casa, f.forma_fuera, el.elo_pre_partido
        FROM Equipos e
        LEFT JOIN ultimo_general g ON g.equipo_id = e.equipo_id AND g.rn = 1
        LEFT JOIN ultimo_casa c ON c.equipo_id = e.equipo_id AND c.rn = 1
        LEFT JOIN ultimo_fuera f ON f.equipo_id = e.equipo_id AND f.rn = 1
        LEFT JOIN ultimo_elo el ON el.equipo_id = e.equipo_id AND el.rn = 1
    """)
    with engine.begin() as conn:
        df = pd.read_sql(query, conn)

    # Regresion a la media de ELO al iniciar la nueva temporada (igual criterio que 06_calcular_elo.py)
    df["elo_actual"] = 1500 + REGRESION_ENTRE_TEMPORADAS * (df["elo_pre_partido"] - 1500)

    df = df.set_index("nombre")

    # Equipos promovidos: no tienen fila -> se agregan con valores por defecto
    promedios_liga = df.mean(numeric_only=True)
    for equipo in EQUIPOS_PROMOVIDOS:
        if equipo not in df.index:
            df.loc[equipo] = promedios_liga
            df.loc[equipo, "elo_actual"] = ELO_PROMOVIDO

    # Filtramos a SOLO los 20 equipos que compiten esta temporada -- la
    # tabla Equipos trae historico completo (28 equipos, incluyendo
    # descendidos que ya no juegan en 2026/27)
    df = df.loc[EQUIPOS_2026_27]

    return df


def construir_features_partido(estado: pd.DataFrame, local: str, visitante: str) -> dict:
    """Arma el vector de features para un partido hipotetico local vs visitante."""
    el = estado.loc[local]
    ev = estado.loc[visitante]

    return {
        "xg_local_ultimos_5": el["xg_promedio_ultimos_5"],
        "xg_contra_local_ultimos_5": el["xg_contra_promedio_ultimos_5"],
        "forma_local_ultimos_5": el["puntos_ultimos_5"],
        "descanso_local": 7,       # ritmo semanal tipico -- ver docstring del modulo
        "forma_local_en_casa_ultimos_5": el["forma_casa"],
        "xg_visitante_ultimos_5": ev["xg_promedio_ultimos_5"],
        "xg_contra_visitante_ultimos_5": ev["xg_contra_promedio_ultimos_5"],
        "forma_visitante_ultimos_5": ev["puntos_ultimos_5"],
        "descanso_visitante": 7,
        "forma_visitante_fuera_ultimos_5": ev["forma_fuera"],
        "diff_xg_forma": el["xg_promedio_ultimos_5"] - ev["xg_promedio_ultimos_5"],
        "diff_descanso": 0,
        "elo_local": el["elo_actual"],
        "elo_visitante": ev["elo_actual"],
        "diff_elo": el["elo_actual"] - ev["elo_actual"],
    }


def generar_calendario_completo(equipos: list) -> list:
    """
    Genera un calendario de liga completa (todos contra todos, ida y
    vuelta) con el metodo del circulo. No reproduce el orden EXACTO
    del sorteo oficial -- ver docstring del modulo para el porque
    esto no afecta la simulacion de tabla final.
    """
    equipos = equipos.copy()
    n = len(equipos)
    partidos = []

    for _ in range(n - 1):
        for i in range(n // 2):
            local, visitante = equipos[i], equipos[n - 1 - i]
            partidos.append((local, visitante))
        equipos = [equipos[0]] + [equipos[-1]] + equipos[1:-1]

    # segunda vuelta: se invierte local/visitante de cada partido de la primera
    partidos += [(v, l) for (l, v) in partidos]
    return partidos


def main():
    engine = get_engine()
    modelo = joblib.load(MODELS_DIR / "modelo_xgboost_mejorado.pkl")
    le = joblib.load(MODELS_DIR / "label_encoder.pkl")
    clases = list(le.classes_)  # ['E', 'L', 'V'] en orden alfabetico

    print("1/5 - Obteniendo estado actual de los 20 equipos...")
    estado = obtener_estado_actual_equipos(engine)

    # =========================================================
    # PARTE A: Calendario real del Barca -- predicciones individuales
    # =========================================================
    print("2/5 - Prediciendo el calendario real del Barca (38 partidos)...")
    filas_barca = []
    for jornada, fecha, rival, condicion in CALENDARIO_BARCA:
        if condicion == "Casa":
            local, visitante = "Barcelona", rival
        else:
            local, visitante = rival, "Barcelona"

        feats = construir_features_partido(estado, local, visitante)
        X = pd.DataFrame([feats])[FEATURES]
        probs = modelo.predict_proba(X)[0]

        filas_barca.append({
            "jornada": jornada, "fecha": fecha, "rival": rival, "condicion": condicion,
            "prob_derrota_barca": probs[clases.index("V")] if condicion == "Casa" else probs[clases.index("L")],
            "prob_empate": probs[clases.index("E")],
            "prob_victoria_barca": probs[clases.index("L")] if condicion == "Casa" else probs[clases.index("V")],
        })

    df_barca = pd.DataFrame(filas_barca)
    df_barca.to_csv(OUTPUTS_DIR / "barca_calendario_predicciones.csv", index=False)
    print(f"  Guardado: {OUTPUTS_DIR / 'barca_calendario_predicciones.csv'}")

    # =========================================================
    # PARTE B: Liga completa -- simulacion Monte Carlo
    # =========================================================
    print("3/5 - Generando calendario completo de liga (380 partidos)...")
    equipos_liga = list(estado.index)
    calendario_completo = generar_calendario_completo(equipos_liga)
    assert len(calendario_completo) == 380, f"Se esperaban 380 partidos, se generaron {len(calendario_completo)}"

    print("4/5 - Prediciendo probabilidades de los 380 partidos...")
    filas_features = [construir_features_partido(estado, local, visitante) for local, visitante in calendario_completo]
    X_liga = pd.DataFrame(filas_features)[FEATURES]
    probs_liga = modelo.predict_proba(X_liga)  # shape (380, 3) columnas = clases alfabetico [E, L, V]

    print(f"5/5 - Corriendo Monte Carlo ({N_SIMULACIONES} simulaciones)...")
    idx_equipo = {equipo: i for i, equipo in enumerate(equipos_liga)}
    n_equipos = len(equipos_liga)
    n_partidos = len(calendario_completo)

    # Matrices de incidencia: que equipo es local/visitante en cada partido
    local_idx = np.array([idx_equipo[l] for l, v in calendario_completo])
    visitante_idx = np.array([idx_equipo[v] for l, v in calendario_completo])

    cum_probs = np.cumsum(probs_liga, axis=1)  # columnas acumuladas [E, E+L, 1.0]

    rng = np.random.default_rng(42)
    U = rng.random((N_SIMULACIONES, n_partidos))

    # outcome_idx: 0=Empate, 1=Local, 2=Visitante (mismo orden alfabetico que 'clases')
    outcome_idx = (U[:, :, None] >= cum_probs[None, :, :]).sum(axis=2)

    puntos_local = np.select(
        [outcome_idx == clases.index("L"), outcome_idx == clases.index("E")],
        [3, 1], default=0
    )
    puntos_visitante = np.select(
        [outcome_idx == clases.index("V"), outcome_idx == clases.index("E")],
        [3, 1], default=0
    )

    tabla_puntos = np.zeros((N_SIMULACIONES, n_equipos))
    np.add.at(tabla_puntos.T, local_idx, puntos_local.T)
    np.add.at(tabla_puntos.T, visitante_idx, puntos_visitante.T)

    # --- Resultados agregados -------------------------------------------
    campeon_idx = tabla_puntos.argmax(axis=1)
    prob_titulo = pd.Series(campeon_idx).value_counts(normalize=True).reindex(range(n_equipos), fill_value=0)
    prob_titulo.index = equipos_liga

    posiciones = (-tabla_puntos).argsort(axis=1).argsort(axis=1) + 1  # posicion 1 a 20 por simulacion
    idx_barca = idx_equipo["Barcelona"]

    resumen = pd.DataFrame({
        "equipo": equipos_liga,
        "prob_titulo_pct": [prob_titulo.get(eq, 0) * 100 for eq in equipos_liga],
        "puntos_promedio": tabla_puntos.mean(axis=0),
        "puntos_p10": np.percentile(tabla_puntos, 10, axis=0),
        "puntos_p90": np.percentile(tabla_puntos, 90, axis=0),
        "prob_top4_pct": (posiciones <= 4).mean(axis=0) * 100,
    }).sort_values("prob_titulo_pct", ascending=False)

    resumen.to_csv(OUTPUTS_DIR / "simulacion_tabla_liga.csv", index=False)

    barca_puntos_dist = pd.DataFrame({"puntos_finales": tabla_puntos[:, idx_barca]})
    barca_puntos_dist.to_csv(OUTPUTS_DIR / "barca_distribucion_puntos.csv", index=False)

    print("\n" + "=" * 60)
    print("RESULTADOS DE LA SIMULACION")
    print("=" * 60)
    print(resumen.head(8).to_string(index=False))
    print(f"\nBarcelona -- puntos promedio proyectados: {tabla_puntos[:, idx_barca].mean():.1f}")
    print(f"Barcelona -- probabilidad de titulo: {prob_titulo.get('Barcelona', 0)*100:.1f}%")
    print(f"Barcelona -- probabilidad top 4 (Champions): {(posiciones[:, idx_barca] <= 4).mean()*100:.1f}%")

    print(f"\nArchivos guardados en {OUTPUTS_DIR}:")
    print("  - barca_calendario_predicciones.csv (Pagina 1 y 2 del dashboard)")
    print("  - simulacion_tabla_liga.csv (proyeccion de tabla completa)")
    print("  - barca_distribucion_puntos.csv (histograma de puntos finales)")


if __name__ == "__main__":
    main()
