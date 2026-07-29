"""
04_cargar_mysql.py
-----------------------------------------------------------
Carga el CSV consolidado (data/processed/laliga_merged.csv) a
MySQL, respetando el esquema definido en schema_mysql.sql:
    Equipos -> Partidos -> Estadisticas_Equipo

Requisitos:
    pip install sqlalchemy pymysql pandas

IMPORTANTE:
    1. Antes de correr este script, ejecuta schema_mysql.sql en
       MySQL Workbench (boton del rayo, o File > Run SQL Script)
       para crear la base de datos y las tablas vacias.
    2. Completa tus credenciales de MySQL abajo en CONFIG, o
       (mejor practica) definilas como variables de entorno.

Uso:
    python 04_cargar_mysql.py
-----------------------------------------------------------
"""

import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
import os

# --- CONFIGURACION DE CONEXION ------------------------------------------
# Recomendado: usar variables de entorno en vez de hardcodear la
# contraseña aca (sobre todo si vas a subir este repo a GitHub).
# En Windows (PowerShell):  $env:MYSQL_PASSWORD="tu_password"
DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "CAMBIAR_PASSWORD")
DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = os.getenv("MYSQL_PORT", "3309")
DB_NAME = "barca_predictor"

# BASE_DIR = carpeta 'barca_predictor' (un nivel arriba de donde vive este
# script, en scripts/). Usar __file__ en vez de una ruta relativa evita
# que el script falle segun desde donde lo ejecutes en la terminal.
BASE_DIR = Path(__file__).resolve().parent.parent
MERGED_FILE = BASE_DIR / "data" / "processed" / "laliga_merged.csv"

# Mapeo de resultado Football-Data.co.uk (H/D/A) -> nuestro esquema (L/E/V)
MAPEO_RESULTADO = {"H": "L", "D": "E", "A": "V"}


def get_engine():
    conn_str = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
    return create_engine(conn_str)


def cargar_equipos(engine, df: pd.DataFrame) -> dict:
    """Inserta equipos unicos y devuelve un diccionario {nombre: equipo_id}."""
    equipos_unicos = sorted(set(df["equipo_local"]) | set(df["equipo_visitante"]))

    with engine.begin() as conn:
        for nombre in equipos_unicos:
            # INSERT IGNORE evita error si el equipo ya existe (UNIQUE en nombre)
            conn.execute(
                text("INSERT IGNORE INTO Equipos (nombre) VALUES (:nombre)"),
                {"nombre": nombre}
            )

        # Traemos el mapeo nombre -> id ya asignado por MySQL
        resultado = conn.execute(text("SELECT equipo_id, nombre FROM Equipos"))
        mapeo = {row.nombre: row.equipo_id for row in resultado}

    print(f"  {len(equipos_unicos)} equipos cargados/verificados.")
    return mapeo


def cargar_partidos(engine, df: pd.DataFrame, mapeo_equipos: dict) -> pd.DataFrame:
    """Inserta partidos y devuelve el df enriquecido con partido_id para el siguiente paso."""
    df = df.copy()
    df["equipo_local_id"] = df["equipo_local"].map(mapeo_equipos)
    df["equipo_visitante_id"] = df["equipo_visitante"].map(mapeo_equipos)
    df["resultado"] = df["resultado"].map(MAPEO_RESULTADO)

    partidos_insert = df[[
        "temporada", "fecha", "equipo_local_id", "equipo_visitante_id",
        "goles_local", "goles_visitante", "xg_local", "xg_visitante", "resultado"
    ]].copy()

    # to_sql con if_exists='append' -- las tablas ya existen (creadas por schema_mysql.sql)
    partidos_insert.to_sql("Partidos", engine, if_exists="append", index=False, method="multi", chunksize=500)

    # Traemos los partido_id recien insertados para poder construir Estadisticas_Equipo
    with engine.begin() as conn:
        resultado = conn.execute(text("""
            SELECT partido_id, temporada, fecha, equipo_local_id, equipo_visitante_id
            FROM Partidos
        """))
        partidos_db = pd.DataFrame(resultado.fetchall(), columns=resultado.keys())
        # MySQL devuelve 'fecha' como texto/date plano via SQLAlchemy -- la
        # convertimos explicitamente a datetime64 para que coincida con el
        # tipo de la columna 'fecha' en el DataFrame original y el merge
        # no falle por tipos incompatibles.
        partidos_db["fecha"] = pd.to_datetime(partidos_db["fecha"])

    df = df.merge(
        partidos_db,
        on=["temporada", "fecha", "equipo_local_id", "equipo_visitante_id"],
        how="left"
    )

    print(f"  {len(partidos_insert)} partidos cargados.")
    return df


def calcular_puntos(goles_favor, goles_contra):
    if goles_favor > goles_contra:
        return 3
    elif goles_favor == goles_contra:
        return 1
    else:
        return 0


def cargar_estadisticas_equipo(engine, df: pd.DataFrame):
    """
    Transforma el dataset ancho (1 fila = partido) a formato largo
    (1 fila = equipo en un partido) e inserta en Estadisticas_Equipo.
    """
    filas_local = pd.DataFrame({
        "partido_id": df["partido_id"],
        "equipo_id": df["equipo_local_id"],
        "es_local": True,
        "goles_favor": df["goles_local"],
        "goles_contra": df["goles_visitante"],
        "xg_favor": df["xg_local"],
        "xg_contra": df["xg_visitante"],
        "tiros": df["tiros_local"],
        "tiros_a_puerta": df["tiros_puerta_local"],
        "corners": df["corners_local"],
        "tarjetas_amarillas": df["amarillas_local"],
        "tarjetas_rojas": df["rojas_local"],
    })

    filas_visitante = pd.DataFrame({
        "partido_id": df["partido_id"],
        "equipo_id": df["equipo_visitante_id"],
        "es_local": False,
        "goles_favor": df["goles_visitante"],
        "goles_contra": df["goles_local"],
        "xg_favor": df["xg_visitante"],
        "xg_contra": df["xg_local"],
        "tiros": df["tiros_visitante"],
        "tiros_a_puerta": df["tiros_puerta_visitante"],
        "corners": df["corners_visitante"],
        "tarjetas_amarillas": df["amarillas_visitante"],
        "tarjetas_rojas": df["rojas_visitante"],
    })

    stats = pd.concat([filas_local, filas_visitante], ignore_index=True)
    stats["puntos_obtenidos"] = stats.apply(
        lambda r: calcular_puntos(r["goles_favor"], r["goles_contra"]), axis=1
    )

    stats.to_sql("Estadisticas_Equipo", engine, if_exists="append", index=False, method="multi", chunksize=500)
    print(f"  {len(stats)} filas cargadas en Estadisticas_Equipo ({len(stats)//2} partidos x 2).")


def main():
    engine = get_engine()

    print("Leyendo dataset consolidado...")
    df = pd.read_csv(MERGED_FILE, parse_dates=["fecha"])

    print("\n1/3 - Cargando Equipos...")
    mapeo_equipos = cargar_equipos(engine, df)

    print("\n2/3 - Cargando Partidos...")
    df_con_ids = cargar_partidos(engine, df, mapeo_equipos)

    print("\n3/3 - Cargando Estadisticas_Equipo...")
    cargar_estadisticas_equipo(engine, df_con_ids)

    print("\nCarga completa.")


if __name__ == "__main__":
    main()
