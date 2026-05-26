"""
Engenharia de features para o modelo de churn.

Princípios:
1. Toda transformação é função pura (recebe df, retorna df) — facilita
   teste e composição.
2. Features que dependem do alvo (data leak) são removidas
   explicitamente em remove_leak_features().
3. Encoding de categóricas via pd.get_dummies (não usamos
   LabelEncoder em variáveis nominais — gera ordinalidade falsa).
"""
from __future__ import annotations

import pandas as pd


# Features que vazam informação do futuro (capturadas após o evento de churn).
# Em produção, essas colunas NÃO estariam disponíveis 30 dias antes do churn.
LEAK_FEATURES = ["status_pagamento_atual"]


def remove_leak_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove colunas que causam data leak."""
    cols_existentes = [c for c in LEAK_FEATURES if c in df.columns]
    return df.drop(columns=cols_existentes)


def add_variacao_uso(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula variação % de uso recente vs. média de 30 dias.

    Valor positivo = caiu o uso (sinal de alerta).
    Valor negativo = aumentou o uso.
    """
    df = df.copy()
    media_diaria_30d = df["logins_30d"] / 30
    media_diaria_7d = df["logins_7d"] / 7

    # Proteção contra divisão por zero
    df["variacao_uso_pct"] = (
        (media_diaria_30d - media_diaria_7d)
        / media_diaria_30d.replace(0, 1e-9)
    ).clip(-2, 2).round(3)

    df["queda_uso_significativa"] = (df["variacao_uso_pct"] > 0.4).astype(int)
    return df


def add_ratio_valor_plano(df: pd.DataFrame) -> pd.DataFrame:
    """Razão entre valor pago e valor médio do plano. Detecta descontos atípicos."""
    df = df.copy()
    valor_medio_plano = df.groupby("plano")["valor_mensal"].transform("median")
    df["ratio_valor_plano"] = (df["valor_mensal"] / valor_medio_plano).round(3)
    return df


def add_flag_pagamento_problematico(df: pd.DataFrame) -> pd.DataFrame:
    """Flag binária para clientes com histórico de atraso."""
    df = df.copy()
    df["teve_atraso_pagamento"] = (df["pagamentos_atrasados_90d"] >= 1).astype(int)
    return df


def add_nps_categorico(df: pd.DataFrame) -> pd.DataFrame:
    """Classifica NPS em Detrator (0-6), Neutro (7-8), Promotor (9-10)."""
    df = df.copy()
    df["nps_categoria"] = pd.cut(
        df["nps"],
        bins=[-1, 6, 8, 10],
        labels=["detrator", "neutro", "promotor"],
    )
    return df


def add_segmento_tenure(df: pd.DataFrame) -> pd.DataFrame:
    """Segmenta tenure em faixas que tipicamente têm comportamento distinto."""
    df = df.copy()
    df["segmento_tenure"] = pd.cut(
        df["tenure_meses"],
        bins=[0, 6, 12, 24, 48, 100],
        labels=["onboarding", "novo", "estabelecido", "fiel", "veterano"],
    )
    return df


def encode_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encoding de variáveis categóricas. Não toca em numéricas."""
    return pd.get_dummies(
        df,
        columns=["plano", "metodo_pagamento", "nps_categoria", "segmento_tenure"],
        drop_first=True,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo de feature engineering.

    Aplica todas as transformações em ordem. Removendo leak ANTES das
    outras transformações para não usá-lo acidentalmente em derivados.
    """
    return (
        df
        .pipe(remove_leak_features)
        .pipe(add_variacao_uso)
        .pipe(add_ratio_valor_plano)
        .pipe(add_flag_pagamento_problematico)
        .pipe(add_nps_categorico)
        .pipe(add_segmento_tenure)
        .pipe(encode_categoricas)
    )


def get_X_y(df: pd.DataFrame, target: str = "churn"):
    """Separa features e target. Remove cliente_id (não é feature)."""
    cols_drop = [target, "cliente_id"]
    X = df.drop(columns=[c for c in cols_drop if c in df.columns])
    y = df[target] if target in df.columns else None
    return X, y
