"""
01_ingesta_football_data.py
-----------------------------------------------------------
Descarga el historico de partidos de La Liga (Primera Division)
desde Football-Data.co.uk y los consolida en un unico CSV limpio.

Football-Data.co.uk publica un CSV por temporada con URL predecible:
https://www.football-data.co.uk/mmz4281/{temporada}/SP1.csv

Donde {temporada} tiene formato 'AABB' -> ej. temporada 2023-2024 = '2324'
SP1 = codigo de "Spain Division 1" (La Liga)

Requisitos:
    pip install pandas requests

Uso:
    python 01_ingesta_football_data.py
-----------------------------------------------------------
"""

import pandas as pd
import requests
import time
from pathlib import Path

# --- CONFIGURACION -----------------------------------------------------
# Codigos de temporada que queremos descargar (ajusta el rango segun
# cuanto historico quieras usar para entrenar; 6-8 temporadas es un
# buen punto de partida: suficiente volumen sin datos demasiado viejos
# donde plantillas/estilos de juego ya no son representativos)
TEMPORADAS = [
    "1819", "1920", "2021", "2122", "2223", "2324", "2425", "2526"
]

BASE_URL = "https://www.football-data.co.uk/mmz4281/{temporada}/SP1.csv"

# BASE_DIR = carpeta 'barca_predictor' (un nivel arriba de scripts/).
# Usar __file__ evita que el script falle segun desde donde lo corras.
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "laliga_historico_football_data.csv"

# Columnas que realmente nos interesan del CSV original
# (Football-Data.co.uk trae ~60 columnas, muchas de casas de apuestas
# que no usaremos por ahora)
COLUMNAS_UTILES = {
    "Date": "fecha",
    "HomeTeam": "equipo_local",
    "AwayTeam": "equipo_visitante",
    "FTHG": "goles_local",          # Full Time Home Goals
    "FTAG": "goles_visitante",      # Full Time Away Goals
    "FTR": "resultado",             # Full Time Result: H/D/A
    "HS": "tiros_local",
    "AS": "tiros_visitante",
    "HST": "tiros_puerta_local",
    "AST": "tiros_puerta_visitante",
    "HC": "corners_local",
    "AC": "corners_visitante",
    "HY": "amarillas_local",
    "AY": "amarillas_visitante",
    "HR": "rojas_local",
    "AR": "rojas_visitante",
}


def descargar_temporada(temporada: str) -> pd.DataFrame:
    """Descarga y parsea el CSV de una temporada especifica."""
    url = BASE_URL.format(temporada=temporada)
    print(f"  Descargando temporada 20{temporada[:2]}-20{temporada[2:]} ...")

    response = requests.get(url, timeout=15)
    response.raise_for_status()  # lanza error si la descarga falla

    # Football-Data.co.uk a veces trae filas vacias al final -> skip
    from io import StringIO
    df = pd.read_csv(StringIO(response.text))

    # Nos quedamos solo con columnas que existen y nos interesan
    columnas_presentes = [c for c in COLUMNAS_UTILES if c in df.columns]
    df = df[columnas_presentes].rename(columns=COLUMNAS_UTILES)

    # Etiquetamos la temporada en formato legible: '2324' -> '2023-2024'
    df["temporada"] = f"20{temporada[:2]}-20{temporada[2:]}"

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dataframes = []

    print("Iniciando descarga de historico La Liga...\n")
    for temporada in TEMPORADAS:
        try:
            df_temp = descargar_temporada(temporada)
            dataframes.append(df_temp)
            time.sleep(1)  # pequeña pausa entre requests, buena practica
        except requests.exceptions.RequestException as e:
            print(f"  [!] Error descargando temporada {temporada}: {e}")
            continue

    if not dataframes:
        print("No se pudo descargar ninguna temporada. Revisa tu conexion.")
        return

    # --- Consolidacion ---------------------------------------------
    df_final = pd.concat(dataframes, ignore_index=True)

    # Limpieza basica de tipos
    df_final["fecha"] = pd.to_datetime(df_final["fecha"], dayfirst=True, errors="coerce")
    df_final = df_final.sort_values("fecha").reset_index(drop=True)

    # Mapeo de resultado a algo mas explicito (opcional, lo dejamos crudo
    # como H/D/A por ahora -- lo transformamos en el paso de SQL/features)
    df_final.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nListo. {len(df_final)} partidos guardados en: {OUTPUT_FILE}")
    print(f"Temporadas incluidas: {df_final['temporada'].unique().tolist()}")
    print(f"Equipos unicos detectados: {df_final['equipo_local'].nunique()}")


if __name__ == "__main__":
    main()
