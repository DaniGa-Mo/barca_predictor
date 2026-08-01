"""
07_generar_dataset_features.py
-----------------------------------------------------------
Combina vista_dataset_features (SQL) con el ELO calculado en el
paso anterior, filtra partidos sin suficiente historial previo,
y exporta el dataset final listo para entrenar el modelo.

Requisitos:
    pip install sqlalchemy pymysql pandas

Uso:
    python 07_generar_dataset_features.py
-----------------------------------------------------------
"""

import pandas as pd
from sqlalchemy import create_engine, text
from pathlib import Path
import os

DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "CAMBIAR_PASSWORD")
DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = os.getenv("MYSQL_PORT", "3309")
DB_NAME = "barca_predictor"

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "dataset_features_ml.csv"


def get_engine():
    conn_str = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
    return create_engine(conn_str)


def main():
    engine = get_engine()

    print("1/4 - Leyendo vista_dataset_features (forma reciente, xG, descanso)...")
    with engine.begin() as conn:
        df_features = pd.read_sql(text("SELECT * FROM vista_dataset_features"), conn)

    print("2/4 - Leyendo ELO por equipo-partido...")
    with engine.begin() as conn:
        df_elo = pd.read_sql(text("""
            SELECT partido_id, equipo_id, es_local, elo_pre_partido
            FROM Estadisticas_Equipo
        """), conn)

    # Pivoteamos ELO a formato ancho: una columna para local, otra para visitante
    elo_local = df_elo[df_elo["es_local"] == 1][["partido_id", "elo_pre_partido"]].rename(
        columns={"elo_pre_partido": "elo_local"}
    )
    elo_visitante = df_elo[df_elo["es_local"] == 0][["partido_id", "elo_pre_partido"]].rename(
        columns={"elo_pre_partido": "elo_visitante"}
    )

    print("3/4 - Uniendo features + ELO, calculando diferenciales...")
    df = df_features.merge(elo_local, on="partido_id", how="left")
    df = df.merge(elo_visitante, on="partido_id", how="left")
    df["diff_elo"] = df["elo_local"] - df["elo_visitante"]

    filas_antes = len(df)

    # --- Filtro anti-ruido: descartamos partidos sin suficiente historial ---
    # (los primeros ~5 partidos de CADA equipo en el dataset no tienen media
    # movil calculable -- son NULL por diseño, no un error de carga)
    columnas_criticas = [
        "xg_local_ultimos_5", "xg_visitante_ultimos_5",
        "forma_local_ultimos_5", "forma_visitante_ultimos_5",
        "elo_local", "elo_visitante"
    ]
    df_limpio = df.dropna(subset=columnas_criticas).copy()

    filas_descartadas = filas_antes - len(df_limpio)
    print(f"  Partidos totales: {filas_antes}")
    print(f"  Descartados por falta de historial previo: {filas_descartadas} ({filas_descartadas/filas_antes*100:.1f}%)")
    print(f"  Dataset final para entrenamiento: {len(df_limpio)} partidos")

    print("4/4 - Guardando dataset final...")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_limpio.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nListo: {OUTPUT_FILE}")
    print(f"\nDistribucion del target (resultado, perspectiva LOCAL):")
    print(df_limpio["resultado"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
