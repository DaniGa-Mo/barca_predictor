"""
06_calcular_elo.py
-----------------------------------------------------------
Calcula el ELO rating de cada equipo, partido a partido, en
orden cronologico, y actualiza la columna elo_pre_partido en
Estadisticas_Equipo (el ELO que tenia cada equipo ANTES de jugar
ese partido -- es la version que sirve como feature, nunca el ELO
posterior, que ya incorporaria el resultado que queremos predecir).

Formula estandar de ELO para futbol (similar a la que usa
ClubElo.com / FiveThirtyEight SPI):

    E_local = 1 / (1 + 10^((elo_visitante - elo_local - VENTAJA_LOCAL) / 400))
    nuevo_elo_local = elo_local + K * (S_local - E_local)

Donde:
    E_local     = probabilidad esperada de que el local puntue (gane=1, empate=0.5)
    S_local     = resultado real (1 victoria, 0.5 empate, 0 derrota)
    K           = que tan rapido reacciona el rating a resultados nuevos
    VENTAJA_LOCAL = bonus de puntos ELO por jugar en casa (factor de cancha)

Requisitos:
    pip install sqlalchemy pymysql pandas

Uso:
    python 06_calcular_elo.py
-----------------------------------------------------------
"""

import pandas as pd
from sqlalchemy import create_engine, text
import os

# --- CONFIGURACION -------------------------------------------------------
DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "CAMBIAR_PASSWORD")
DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = os.getenv("MYSQL_PORT", "3309")
DB_NAME = "barca_predictor"

ELO_INICIAL = 1500.0
VENTAJA_LOCAL = 100.0     # puntos ELO extra por jugar de local (valor tipico en la literatura)
K_FACTOR = 20.0           # que tan sensible es el rating a un resultado nuevo
REGRESION_ENTRE_TEMPORADAS = 0.75  # cuanto ELO "se conserva" al pasar de temporada (0.75 = 75%)


def get_engine():
    conn_str = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
    return create_engine(conn_str)


def probabilidad_esperada(elo_local: float, elo_visitante: float) -> float:
    """Probabilidad esperada de que el LOCAL sume puntos (gane=1, empate cuenta 0.5)."""
    diff = (elo_visitante) - (elo_local + VENTAJA_LOCAL)
    return 1.0 / (1.0 + 10 ** (diff / 400))


def calcular_elo_historico(partidos: pd.DataFrame) -> pd.DataFrame:
    """
    Recorre los partidos en orden cronologico y devuelve un DataFrame
    con el ELO PRE-partido de local y visitante para cada partido_id.
    """
    elo_actual = {}          # equipo_id -> elo actual
    temporada_anterior = {}  # equipo_id -> ultima temporada vista (para regresion)
    filas_resultado = []

    for _, partido in partidos.iterrows():
        eq_local = partido["equipo_local_id"]
        eq_visitante = partido["equipo_visitante_id"]
        temporada = partido["temporada"]

        # Inicializar equipos nuevos (recien ascendidos o primera vez en el historico)
        for eq in (eq_local, eq_visitante):
            if eq not in elo_actual:
                elo_actual[eq] = ELO_INICIAL
                temporada_anterior[eq] = temporada

        # --- Regresion a la media entre temporadas -----------------
        # Evita que un equipo arrastre un ELO extremo indefinidamente
        # de una temporada a otra (ej. un equipo que descendio y volvio
        # a subir no deberia conservar el ELO de su ultima temporada
        # en Primera tal cual)
        for eq in (eq_local, eq_visitante):
            if temporada_anterior[eq] != temporada:
                elo_actual[eq] = ELO_INICIAL + REGRESION_ENTRE_TEMPORADAS * (elo_actual[eq] - ELO_INICIAL)
                temporada_anterior[eq] = temporada

        elo_local_pre = elo_actual[eq_local]
        elo_visitante_pre = elo_actual[eq_visitante]

        # Guardamos el ELO ANTES del partido (esto es lo que se usa como feature)
        filas_resultado.append({
            "partido_id": partido["partido_id"],
            "equipo_local_id": eq_local,
            "equipo_visitante_id": eq_visitante,
            "elo_local_pre": round(elo_local_pre, 1),
            "elo_visitante_pre": round(elo_visitante_pre, 1),
        })

        # --- Actualizar ELO segun el resultado real -----------------
        if partido["resultado"] == "L":
            s_local = 1.0
        elif partido["resultado"] == "E":
            s_local = 0.5
        else:
            s_local = 0.0

        e_local = probabilidad_esperada(elo_local_pre, elo_visitante_pre)

        elo_actual[eq_local] = elo_local_pre + K_FACTOR * (s_local - e_local)
        elo_actual[eq_visitante] = elo_visitante_pre + K_FACTOR * ((1 - s_local) - (1 - e_local))

    return pd.DataFrame(filas_resultado)


def actualizar_elo_en_bd(engine, elo_df: pd.DataFrame):
    """Escribe elo_pre_partido en Estadisticas_Equipo (una fila por equipo-partido)."""
    updates = []
    for _, row in elo_df.iterrows():
        updates.append({"elo": row["elo_local_pre"], "pid": row["partido_id"], "eid": row["equipo_local_id"]})
        updates.append({"elo": row["elo_visitante_pre"], "pid": row["partido_id"], "eid": row["equipo_visitante_id"]})

    query = text("""
        UPDATE Estadisticas_Equipo
        SET elo_pre_partido = :elo
        WHERE partido_id = :pid AND equipo_id = :eid
    """)

    with engine.begin() as conn:
        conn.execute(query, updates)

    print(f"  {len(updates)} filas actualizadas con ELO en Estadisticas_Equipo.")


def main():
    engine = get_engine()

    print("Leyendo partidos ordenados cronologicamente...")
    with engine.begin() as conn:
        partidos = pd.read_sql(text("""
            SELECT partido_id, temporada, fecha, equipo_local_id, equipo_visitante_id, resultado
            FROM Partidos
            ORDER BY fecha
        """), conn)

    print(f"  {len(partidos)} partidos encontrados.")

    print("Calculando ELO historico...")
    elo_df = calcular_elo_historico(partidos)

    print("Actualizando Estadisticas_Equipo en MySQL...")
    actualizar_elo_en_bd(engine, elo_df)

    # --- Vista rapida: top 10 ELO actual (fin del historico cargado) ---
    ultimo_elo = elo_df.groupby("equipo_local_id")["elo_local_pre"].last()
    print("\nCarga de ELO completa.")


if __name__ == "__main__":
    main()
