"""
Treinamento e comparação de modelos de churn.

Compara Logistic Regression, Random Forest e Gradient Boosting num
split estratificado 80/20. O modelo final é salvo em disco para uso
no notebook de business case.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import carregar
from src.features import build_features, get_X_y


MODELS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"


def split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    """Split estratificado para preservar proporção de churn nos dois conjuntos."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def train_logistic(X_train, y_train) -> Pipeline:
    """Baseline: regressão logística com normalização."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=42
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """Random Forest com hiperparâmetros razoáveis para baseline tree."""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train) -> GradientBoostingClassifier:
    """Gradient Boosting — modelo final escolhido pela combinação AUC + calibração."""
    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def avaliar(model, X_test, y_test, nome: str) -> Dict:
    """Calcula métricas-chave e imprime relatório."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)

    # Métricas no top 20% de score (decisão prática: campanha para
    # os 20% mais propensos)
    threshold = np.quantile(y_prob, 0.80)
    y_top20 = (y_prob >= threshold).astype(int)
    tp = ((y_top20 == 1) & (y_test == 1)).sum()
    fp = ((y_top20 == 1) & (y_test == 0)).sum()
    fn = ((y_top20 == 0) & (y_test == 1)).sum()

    recall_top20 = tp / (tp + fn) if (tp + fn) > 0 else 0
    precisao_top20 = tp / (tp + fp) if (tp + fp) > 0 else 0

    metricas = {
        "modelo": nome,
        "roc_auc": round(auc, 3),
        "avg_precision": round(avg_precision, 3),
        "recall_top20": round(recall_top20, 3),
        "precisao_top20": round(precisao_top20, 3),
    }

    print(f"\n=== {nome} ===")
    print(f"ROC AUC:           {auc:.3f}")
    print(f"Avg Precision:     {avg_precision:.3f}")
    print(f"Recall (top 20%):  {recall_top20:.3f}")
    print(f"Precisão (top 20%):{precisao_top20:.3f}")
    print(classification_report(y_test, y_pred, target_names=["fica", "churn"]))

    return metricas


def salvar_modelo(model, nome: str = "modelo_final.pkl"):
    """Persiste modelo em disco."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    caminho = MODELS_DIR / nome
    with open(caminho, "wb") as f:
        pickle.dump(model, f)
    return caminho


def carregar_modelo(nome: str = "modelo_final.pkl"):
    caminho = MODELS_DIR / nome
    with open(caminho, "rb") as f:
        return pickle.load(f)


def main():
    print("Carregando dados...")
    df = carregar()
    df_feat = build_features(df)
    X, y = get_X_y(df_feat)
    X_train, X_test, y_train, y_test = split(X, y)

    print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")
    print(f"Taxa de churn (treino): {y_train.mean():.1%}")

    resultados = []
    for nome, fn in [
        ("Logistic Regression", train_logistic),
        ("Random Forest", train_random_forest),
        ("Gradient Boosting", train_gradient_boosting),
    ]:
        model = fn(X_train, y_train)
        resultados.append(avaliar(model, X_test, y_test, nome))
        if nome == "Gradient Boosting":
            caminho = salvar_modelo(model)
            print(f"Modelo final salvo em: {caminho}")

    print("\n=== Resumo ===")
    print(pd.DataFrame(resultados).to_string(index=False))


if __name__ == "__main__":
    main()
