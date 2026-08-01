"""
02_ingesta_understat_xg.py
-----------------------------------------------------------
Descarga datos de Expected Goals (xG) de La Liga desde Understat,
usando la libreria understatapi (wrapper no oficial que scrapea
los datos embebidos en las paginas de understat.com).

Understat no tiene tiros/corners/tarjetas como Football-Data.co.uk,
pero SI tiene xG y xGA por partido -- que es la variable mas
predictiva que vamos a usar en el modelo (mas que goles reales,
porque el xG mide calidad de ocasiones y es menos ruidoso).

Requisitos:
    pip install understatapi pandas

IMPORTANTE sobre nombres de temporada en Understat:
    Understat identifica la temporada SOLO por el año de inicio.
    Ej: temporada 2023-2024 -> season="2023"
    (a diferencia de Football-Data.co.uk que usa 'AABB' -> '2324')

Uso:
    python 02_ingesta_understat_xg.py
-----------------------------------------------------------
"""

import pandas as pd
import time
from pathlib import Path
from understatapi import UnderstatClient

# --- CONFIGURACION -----------------------------------------------------
# Mismo rango que el script 01, pero en formato Understat (solo año inicio)
TEMPORADAS_UNDERSTAT = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025"]

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "laliga_xg_understat.csv"


def descargar_temporada_xg(client: UnderstatClient, season: str) -> pd.DataFrame:
    """
    Descarga los partidos de La Liga de una temporada con sus xG.
    La Liga en Understat se identifica como 'La_Liga' (con L mayuscula
    en "Liga" -- la libreria es case-sensitive contra su lista interna
    de ligas validas: EPL, La_Liga, Bundesliga, Serie_A, Ligue_1, RFPL).
    """
    print(f"  Descargando xG temporada {season}-{int(season)+1} ...")

    partidos = client.league(league="La_Liga").get_match_data(season=season)

    filas = []
    for partido in partidos:
        # Understat solo trae xG para partidos ya jugados (isResult = True)
        if not partido.get("isResult", False):
            continue

        filas.append({
            "fecha": partido["datetime"],
            "equipo_local": partido["h"]["title"],
            "equipo_visitante": partido["a"]["title"],
            "goles_local": partido["goals"]["h"],
            "goles_visitante": partido["goals"]["a"],
            "xg_local": float(partido["xG"]["h"]),
            "xg_visitante": float(partido["xG"]["a"]),
            "temporada_understat": season,
        })

    return pd.DataFrame(filas)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    client = UnderstatClient()
    dataframes = []

    print("Iniciando descarga de xG desde Understat...\n")
    for season in TEMPORADAS_UNDERSTAT:
        try:
            df_temp = descargar_temporada_xg(client, season)
            dataframes.append(df_temp)
            time.sleep(2)  # Understat es mas sensible a rate limiting que Football-Data
        except Exception as e:
            print(f"  [!] Error descargando temporada {season}: {e}")
            continue

    if not dataframes:
        print("No se pudo descargar ninguna temporada.")
        return

    df_final = pd.concat(dataframes, ignore_index=True)
    df_final["fecha"] = pd.to_datetime(df_final["fecha"])
    df_final = df_final.sort_values("fecha").reset_index(drop=True)

    df_final.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nListo. {len(df_final)} partidos con xG guardados en: {OUTPUT_FILE}")
    print("\nEquipos segun Understat (revisar contra nombres de Football-Data.co.uk):")
    print(sorted(df_final["equipo_local"].unique().tolist()))


if __name__ == "__main__":
    main()
