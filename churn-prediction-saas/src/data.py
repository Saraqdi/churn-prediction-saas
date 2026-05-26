"""
Geração de dataset sintético de churn para SaaS.

Cria 7000 clientes com features realistas, churn em torno de 24%, e
introduz padrões coerentes (variação de uso, NPS, tenure) para que o
modelo tenha sinal suficiente para aprender — mas não tão fácil que
um classificador trivial resolva.

Roda como módulo: `python -m src.data`
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
N_CLIENTES = 7000
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def gerar_dataset(n: int = N_CLIENTES, seed: int = SEED) -> pd.DataFrame:
    """Gera DataFrame sintético com features de churn em SaaS."""
    rng = np.random.default_rng(seed)

    # Atributos demográficos / contratuais
    tenure_meses = rng.integers(1, 73, size=n)
    plano = rng.choice(["Basico", "Padrao", "Premium"], n, p=[0.5, 0.35, 0.15])
    valor_mensal = np.where(
        plano == "Basico",
        rng.normal(45, 8, n),
        np.where(plano == "Padrao", rng.normal(89, 12, n), rng.normal(179, 25, n)),
    ).round(2)
    valor_mensal = np.clip(valor_mensal, 20, 350)

    metodo_pagamento = rng.choice(
        ["Cartao", "Boleto", "Pix", "Debito"], n, p=[0.55, 0.15, 0.20, 0.10]
    )
    tem_dependentes = rng.choice([0, 1], n, p=[0.7, 0.3])

    # Uso da plataforma
    logins_30d = rng.poisson(lam=22, size=n).clip(0, 90)
    logins_7d = (logins_30d / 30 * 7 + rng.normal(0, 2, n)).clip(0, 30).round().astype(int)
    funcionalidades_usadas = rng.integers(1, 12, n)
    horas_uso_30d = (logins_30d * rng.normal(0.7, 0.3, n)).clip(0, 100).round(1)

    # Suporte
    chamados_suporte_90d = rng.poisson(0.6, n).clip(0, 12)
    pagamentos_atrasados_90d = rng.choice([0, 1, 2, 3], n, p=[0.78, 0.14, 0.06, 0.02])

    # NPS (0-10)
    nps_base = rng.normal(7.2, 1.8, n)
    nps = np.clip(nps_base, 0, 10).round().astype(int)

    # Construção do alvo churn com padrões realistas
    # Fatores que aumentam probabilidade de churn:
    # - tenure baixo
    # - queda no uso recente
    # - NPS baixo
    # - muitos chamados de suporte
    # - pagamentos atrasados
    # - plano Basico
    queda_uso = (logins_30d - logins_7d * (30 / 7)) / np.maximum(logins_30d, 1)
    # queda_uso > 0 significa uso recente menor que média

    score_churn = (
        0.30 * (queda_uso > 0.4).astype(float)
        + 0.25 * (nps <= 5).astype(float)
        + 0.15 * (tenure_meses <= 6).astype(float)
        + 0.12 * (chamados_suporte_90d >= 3).astype(float)
        + 0.10 * (pagamentos_atrasados_90d >= 2).astype(float)
        + 0.08 * (plano == "Basico").astype(float)
        - 0.10 * (tenure_meses > 36).astype(float)
        - 0.08 * (nps >= 9).astype(float)
        + rng.normal(0, 0.10, n)  # ruído
    )

    # Calibrar limiar para que churn fique em torno de 24%
    limiar = np.quantile(score_churn, 0.76)
    churn = (score_churn > limiar).astype(int)

    # status_pagamento_atual: COLUNA COM LEAK INTENCIONAL
    # É fortemente correlacionada com churn porque é capturada
    # depois do evento. O notebook de EDA detecta e remove.
    status_pagamento_atual = np.where(
        churn == 1,
        rng.choice(["em_atraso", "ok"], n, p=[0.7, 0.3]),
        rng.choice(["em_atraso", "ok"], n, p=[0.05, 0.95]),
    )

    df = pd.DataFrame(
        {
            "cliente_id": np.arange(1, n + 1),
            "tenure_meses": tenure_meses,
            "plano": plano,
            "valor_mensal": valor_mensal,
            "metodo_pagamento": metodo_pagamento,
            "tem_dependentes": tem_dependentes,
            "logins_30d": logins_30d,
            "logins_7d": logins_7d,
            "funcionalidades_usadas": funcionalidades_usadas,
            "horas_uso_30d": horas_uso_30d,
            "chamados_suporte_90d": chamados_suporte_90d,
            "pagamentos_atrasados_90d": pagamentos_atrasados_90d,
            "nps": nps,
            "status_pagamento_atual": status_pagamento_atual,
            "churn": churn,
        }
    )

    return df


def salvar(df: pd.DataFrame, destino: Path = None) -> Path:
    """Salva o dataset em CSV. Cria o diretório se não existir."""
    destino = destino or DATA_DIR / "clientes.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destino, index=False)
    return destino


def carregar(origem: Path = None) -> pd.DataFrame:
    """Carrega o dataset salvo."""
    origem = origem or DATA_DIR / "clientes.csv"
    return pd.read_csv(origem)


if __name__ == "__main__":
    df = gerar_dataset()
    caminho = salvar(df)
    print(f"Dataset gerado: {caminho}")
    print(f"Linhas: {len(df):,}")
    print(f"Taxa de churn: {df['churn'].mean():.1%}")
    print(f"\nDistribuição por plano:")
    print(df.groupby("plano")["churn"].agg(["count", "mean"]).round(3))
