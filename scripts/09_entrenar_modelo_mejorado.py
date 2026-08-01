"""
09_entrenar_modelo_mejorado.py
-----------------------------------------------------------
Version mejorada del entrenamiento (08_entrenar_modelo.py), con
dos cambios clave:

1. CLASS WEIGHTS: usamos sample_weight balanceado para que el
   modelo deje de "ignorar" la clase Empate (la mas dificil y
   minoritaria). Sin esto, XGBoost tiende a optimizar accuracy
   global prediciendo casi siempre la clase mayoritaria (Local).

2. BUSQUEDA DE HIPERPARAMETROS CON VALIDACION TEMPORAL: usamos
   TimeSeriesSplit en vez de KFold tradicional. TimeSeriesSplit
   genera folds donde SIEMPRE se entrena con el pasado y se valida
   con el futuro dentro de cada fold -- un KFold normal mezclaria
   epocas y volveria a meter data leakage justo en el paso que
   se supone nos protege de eso.

Requisitos:
    pip install scikit-learn xgboost pandas joblib

Uso:
    python 09_entrenar_modelo_mejorado.py
-----------------------------------------------------------
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    classification_report, log_loss, f1_score, confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data" / "processed" / "dataset_features_ml.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "data" / "processed"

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
    y = le.fit_transform(df[TARGET])

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # --- Class weights: cada muestra pesa segun que tan rara es su clase ---
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    clases, indices_unicos = np.unique(y_train, return_index=True)
    pesos_por_clase = {le.classes_[c]: round(sample_weights[i], 2) for c, i in zip(clases, indices_unicos)}
    print(f"  Pesos por clase (balanced): {pesos_por_clase}")

    # --- Busqueda de hiperparametros con validacion temporal ------------
    print("\nBuscando mejores hiperparametros (TimeSeriesSplit, esto puede tardar unos minutos)...")

    param_dist = {
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "n_estimators": [200, 300, 400, 500],
        "subsample": [0.6, 0.7, 0.8, 0.9],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }

    modelo_base = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
    )

    tscv = TimeSeriesSplit(n_splits=5)

    busqueda = RandomizedSearchCV(
        modelo_base,
        param_distributions=param_dist,
        n_iter=25,               # 25 combinaciones aleatorias -- balance tiempo/exhaustividad
        scoring="f1_macro",      # optimizamos F1-macro, no accuracy (por el desbalance de clases)
        cv=tscv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    busqueda.fit(X_train, y_train, sample_weight=sample_weights)

    print(f"\nMejores hiperparametros encontrados: {busqueda.best_params_}")
    print(f"Mejor F1-macro en validacion cruzada: {busqueda.best_score_:.4f}")

    modelo_final = busqueda.best_estimator_

    # --- Evaluacion final en test (partidos mas recientes, nunca vistos) ---
    probs = modelo_final.predict_proba(X_test)
    preds = modelo_final.predict(X_test)

    print("\n" + "=" * 60)
    print("EVALUACION DEL MODELO MEJORADO (conjunto de test)")
    print("=" * 60)
    print(classification_report(y_test, preds, target_names=le.classes_))
    print(f"Log-Loss:  {log_loss(y_test, probs):.4f}")
    print(f"F1 macro:  {f1_score(y_test, preds, average='macro'):.4f}")

    matriz = confusion_matrix(y_test, preds)
    print("\nMatriz de confusion (filas=real, columnas=prediccion):")
    print(f"           {'  '.join(le.classes_)}")
    for i, clase in enumerate(le.classes_):
        print(f"  Real {clase}:   {matriz[i]}")

    # --- Guardar modelo mejorado y outputs para Power BI --------------------
    joblib.dump(modelo_final, MODELS_DIR / "modelo_xgboost_mejorado.pkl")
    joblib.dump(le, MODELS_DIR / "label_encoder.pkl")

    importancias = pd.DataFrame({
        "feature": FEATURES,
        "importancia": modelo_final.feature_importances_
    }).sort_values("importancia", ascending=False)
    importancias.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False)

    df_test_resultado = df.iloc[split_idx:][["partido_id", "fecha", "equipo_local", "equipo_visitante", TARGET]].copy()
    df_test_resultado["prediccion"] = le.inverse_transform(preds)
    df_test_resultado["prob_L"] = probs[:, list(le.classes_).index("L")]
    df_test_resultado["prob_E"] = probs[:, list(le.classes_).index("E")]
    df_test_resultado["prob_V"] = probs[:, list(le.classes_).index("V")]
    df_test_resultado.to_csv(OUTPUTS_DIR / "predicciones_test.csv", index=False)

    print(f"\nModelo mejorado guardado en: {MODELS_DIR / 'modelo_xgboost_mejorado.pkl'}")


if __name__ == "__main__":
    main()
