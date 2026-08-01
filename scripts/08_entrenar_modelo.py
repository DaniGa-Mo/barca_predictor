"""
08_entrenar_modelo.py
-----------------------------------------------------------
Entrena un modelo XGBoost multiclase (L/E/V) usando el dataset
de features generado en el paso anterior, con split TEMPORAL
(no aleatorio) y evaluacion con las metricas definidas en la
Etapa 1 del proyecto: F1-macro, Log-Loss, matriz de confusion.

Por que split temporal y no train_test_split aleatorio:
    En un problema de series temporales/deportivas, un split
    aleatorio dejaria que el modelo "aprenda" con partidos del
    futuro y sea evaluado con partidos del pasado -- eso es
    data leakage e infla artificialmente las metricas. Siempre
    se entrena con el pasado y se evalua con el futuro, igual
    que va a operar el modelo en produccion.

Requisitos:
    pip install scikit-learn xgboost pandas joblib matplotlib

Uso:
    python 08_entrenar_modelo.py
-----------------------------------------------------------
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, log_loss, f1_score,
    confusion_matrix, brier_score_loss
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data" / "processed" / "dataset_features_ml.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "data" / "processed"

# Features finales -- todas provienen de vista_dataset_features + ELO
FEATURES = [
    "xg_local_ultimos_5", "xg_contra_local_ultimos_5",
    "forma_local_ultimos_5", "descanso_local", "forma_local_en_casa_ultimos_5",
    "xg_visitante_ultimos_5", "xg_contra_visitante_ultimos_5",
    "forma_visitante_ultimos_5", "descanso_visitante", "forma_visitante_fuera_ultimos_5",
    "diff_xg_forma", "diff_descanso",
    "elo_local", "elo_visitante", "diff_elo",
]

TARGET = "resultado"


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Cargando dataset...")
    df = pd.read_csv(DATASET_FILE, parse_dates=["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)

    X = df[FEATURES]
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET])  # L/E/V -> 0/1/2 (orden alfabetico)
    print(f"  Clases: {dict(zip(le.classes_, range(len(le.classes_))))}")

    # --- Split temporal 80/20 -------------------------------------
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    fechas_test = df["fecha"].iloc[split_idx:]

    print(f"  Train: {len(X_train)} partidos ({df['fecha'].iloc[0].date()} a {df['fecha'].iloc[split_idx-1].date()})")
    print(f"  Test:  {len(X_test)} partidos ({fechas_test.iloc[0].date()} a {fechas_test.iloc[-1].date()})")

    # --- Entrenamiento -----------------------------------------------
    print("\nEntrenando XGBoost...")
    modelo = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        max_depth=4,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
    )
    modelo.fit(X_train, y_train)

    # --- Evaluacion ----------------------------------------------------
    probs = modelo.predict_proba(X_test)
    preds = modelo.predict(X_test)

    print("\n" + "=" * 60)
    print("EVALUACION DEL MODELO (conjunto de test, partidos futuros)")
    print("=" * 60)
    print(classification_report(y_test, preds, target_names=le.classes_))
    print(f"Log-Loss:  {log_loss(y_test, probs):.4f}")
    print(f"F1 macro:  {f1_score(y_test, preds, average='macro'):.4f}")

    matriz = confusion_matrix(y_test, preds)
    print("\nMatriz de confusion (filas=real, columnas=prediccion):")
    print(f"           {'  '.join(le.classes_)}")
    for i, clase in enumerate(le.classes_):
        print(f"  Real {clase}:   {matriz[i]}")

    # --- Feature importance ---------------------------------------------
    importancias = pd.DataFrame({
        "feature": FEATURES,
        "importancia": modelo.feature_importances_
    }).sort_values("importancia", ascending=False)
    print("\nImportancia de features (top 10):")
    print(importancias.head(10).to_string(index=False))

    # --- Guardar modelo, encoder, y predicciones de test para Power BI -----
    joblib.dump(modelo, MODELS_DIR / "modelo_xgboost.pkl")
    joblib.dump(le, MODELS_DIR / "label_encoder.pkl")
    importancias.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    # Guardamos test set con predicciones y probabilidades -- insumo directo
    # para la Pagina 3 del dashboard (matriz de confusion, calibracion)
    df_test_resultado = df.iloc[split_idx:][["partido_id", "fecha", "equipo_local", "equipo_visitante", TARGET]].copy()
    df_test_resultado["prediccion"] = le.inverse_transform(preds)
    df_test_resultado["prob_L"] = probs[:, list(le.classes_).index("L")]
    df_test_resultado["prob_E"] = probs[:, list(le.classes_).index("E")]
    df_test_resultado["prob_V"] = probs[:, list(le.classes_).index("V")]
    df_test_resultado.to_csv(OUTPUTS_DIR / "predicciones_test.csv", index=False)

    print(f"\nModelo guardado en: {MODELS_DIR / 'modelo_xgboost.pkl'}")
    print(f"Predicciones de test guardadas en: {OUTPUTS_DIR / 'predicciones_test.csv'}")
    print(f"Feature importance guardada en: {OUTPUTS_DIR / 'feature_importance.csv'}")


if __name__ == "__main__":
    main()
