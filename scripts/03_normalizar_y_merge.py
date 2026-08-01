"""
03_normalizar_y_merge.py
-----------------------------------------------------------
Normaliza los nombres de equipos entre Football-Data.co.uk y
Understat, y hace el merge de ambas fuentes en un unico dataset
consolidado (resultados + estadisticas basicas + xG).

Estrategia de normalizacion:
    Usamos los nombres de Understat como "canonicos" porque ya
    vienen mas completos/formales (ej. "Athletic Club" en vez de
    "Ath Bilbao", "Real Betis" en vez de "Betis"). Solo necesitamos
    mapear el lado de Football-Data.co.uk hacia esos nombres.

Estrategia de merge:
    Cruzamos por (fecha, equipo_local, equipo_visitante).
    Understat trae fecha+hora (datetime); Football-Data.co.uk trae
    solo fecha. Normalizamos ambas a solo fecha (sin hora) antes
    de cruzar, porque el partido siempre es el mismo dia en las
    dos fuentes.

Requisitos:
    pip install pandas

Uso:
    python 03_normalizar_y_merge.py
-----------------------------------------------------------
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

FD_FILE = RAW_DIR / "laliga_historico_football_data.csv"
UNDERSTAT_FILE = RAW_DIR / "laliga_xg_understat.csv"
OUTPUT_FILE = PROCESSED_DIR / "laliga_merged.csv"

# --- Diccionario de normalizacion: Football-Data.co.uk -> Understat ----
MAPEO_EQUIPOS = {
    "Alaves": "Alaves",
    "Almeria": "Almeria",
    "Ath Bilbao": "Athletic Club",
    "Ath Madrid": "Atletico Madrid",
    "Barcelona": "Barcelona",
    "Betis": "Real Betis",
    "Cadiz": "Cadiz",
    "Celta": "Celta Vigo",
    "Eibar": "Eibar",
    "Elche": "Elche",
    "Espanol": "Espanyol",
    "Getafe": "Getafe",
    "Girona": "Girona",
    "Granada": "Granada",
    "Huesca": "SD Huesca",
    "Las Palmas": "Las Palmas",
    "Leganes": "Leganes",
    "Levante": "Levante",
    "Mallorca": "Mallorca",
    "Osasuna": "Osasuna",
    "Oviedo": "Real Oviedo",
    "Real Madrid": "Real Madrid",
    "Sevilla": "Sevilla",
    "Sociedad": "Real Sociedad",
    "Valencia": "Valencia",
    "Valladolid": "Real Valladolid",
    "Vallecano": "Rayo Vallecano",
    "Villarreal": "Villarreal",
}


def cargar_football_data() -> pd.DataFrame:
    df = pd.read_csv(FD_FILE, parse_dates=["fecha"])

    # Aplicamos el mapeo. Si algun nombre no esta en el diccionario,
    # 'map' devuelve NaN -- lo detectamos explicitamente para no
    # perder filas en silencio.
    df["equipo_local"] = df["equipo_local"].map(MAPEO_EQUIPOS)
    df["equipo_visitante"] = df["equipo_visitante"].map(MAPEO_EQUIPOS)

    sin_mapear = df[df["equipo_local"].isna() | df["equipo_visitante"].isna()]
    if len(sin_mapear) > 0:
        print(f"  [!] ADVERTENCIA: {len(sin_mapear)} filas con equipos sin mapeo. Revisar MAPEO_EQUIPOS.")

    df["fecha"] = df["fecha"].dt.normalize()  # deja solo la fecha, sin hora
    return df


def cargar_understat() -> pd.DataFrame:
    df = pd.read_csv(UNDERSTAT_FILE, parse_dates=["fecha"])
    df["fecha"] = df["fecha"].dt.normalize()
    # Nos quedamos solo con las columnas de xG (el resto ya viene de Football-Data)
    return df[["fecha", "equipo_local", "equipo_visitante", "xg_local", "xg_visitante"]]


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Cargando y normalizando Football-Data.co.uk...")
    df_fd = cargar_football_data()

    print("Cargando Understat...")
    df_understat = cargar_understat()

    print("Cruzando ambas fuentes por (fecha, local, visitante)...")
    df_merged = pd.merge(
        df_fd,
        df_understat,
        on=["fecha", "equipo_local", "equipo_visitante"],
        how="left",           # conservamos TODOS los partidos de Football-Data
        indicator=True         # nos dice si el cruce matcheo o no
    )

    total = len(df_merged)
    con_xg = (df_merged["_merge"] == "both").sum()
    sin_xg = (df_merged["_merge"] == "left_only").sum()

    print(f"\nResultado del merge:")
    print(f"  Total partidos: {total}")
    print(f"  Con xG matcheado: {con_xg} ({con_xg/total*100:.1f}%)")
    print(f"  SIN xG (no matchearon): {sin_xg} ({sin_xg/total*100:.1f}%)")

    if sin_xg > 0:
        print("\n  Ejemplos de partidos sin match (revisar si hay patron -- ej. fechas movidas por TV):")
        print(df_merged[df_merged["_merge"] == "left_only"][["fecha", "equipo_local", "equipo_visitante"]].head(10))

    df_merged = df_merged.drop(columns=["_merge"])
    df_merged.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\nDataset consolidado guardado en: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
