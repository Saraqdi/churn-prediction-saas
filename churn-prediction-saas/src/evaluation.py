"""
Avaliação do business case: traduz métricas técnicas em R$.

Compara dois cenários:
1. Status quo: cupom para TODOS os clientes.
2. Modelo: cupom apenas para os top N% mais propensos a churn.

Premissas (parametrizáveis):
- valor médio mensal por cliente
- horizonte de retenção considerado (meses)
- custo do cupom por cliente abordado
- taxa de aceite do cupom entre os abordados
- redução de churn entre os que aceitam o cupom
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class ParametrosCampanha:
    """Parâmetros financeiros da campanha de retenção."""

    custo_cupom_por_cliente: float = 30.0
    taxa_aceite: float = 0.25  # 25% dos abordados aceitam
    reducao_churn_aceitantes: float = 0.50  # cupom evita 50% dos churns entre aceitantes
    valor_medio_mensal: float = 89.0
    horizonte_meses: int = 12


def avaliar_cenario(
    y_true: np.ndarray,
    abordados: np.ndarray,
    params: ParametrosCampanha,
) -> Dict:
    """
    Calcula resultado financeiro de um cenário.

    Args:
        y_true: array binário com 1 = cliente realmente churnou.
        abordados: array binário com 1 = cliente recebeu cupom.
        params: parâmetros financeiros.
    """
    n_abordados = abordados.sum()
    custo_total = n_abordados * params.custo_cupom_por_cliente

    # Entre os abordados que realmente iam churnar, uma fração aceita
    # o cupom e, dessa fração, uma fração é efetivamente retida.
    iam_churnar_abordados = ((y_true == 1) & (abordados == 1)).sum()
    aceitaram = iam_churnar_abordados * params.taxa_aceite
    retidos = aceitaram * params.reducao_churn_aceitantes

    receita_salva = (
        retidos * params.valor_medio_mensal * params.horizonte_meses
    )

    lucro = receita_salva - custo_total
    roi = receita_salva / custo_total if custo_total > 0 else 0

    return {
        "n_abordados": int(n_abordados),
        "iam_churnar_no_grupo": int(iam_churnar_abordados),
        "retidos_estimados": round(retidos, 1),
        "custo_total": round(custo_total, 2),
        "receita_salva": round(receita_salva, 2),
        "lucro": round(lucro, 2),
        "roi": round(roi, 2),
    }


def comparar_cenarios(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    percentil_top: float = 0.20,
    params: ParametrosCampanha = None,
) -> pd.DataFrame:
    """Compara campanha massiva vs. campanha guiada pelo modelo."""
    params = params or ParametrosCampanha()

    # Cenário A: aborda todo mundo
    todos = np.ones_like(y_true)
    cenario_a = avaliar_cenario(y_true, todos, params)
    cenario_a["cenario"] = "Status quo (todos)"

    # Cenário B: aborda só o top N%
    threshold = np.quantile(y_prob, 1 - percentil_top)
    top = (y_prob >= threshold).astype(int)
    cenario_b = avaliar_cenario(y_true, top, params)
    cenario_b["cenario"] = f"Modelo (top {int(percentil_top*100)}%)"

    df = pd.DataFrame([cenario_a, cenario_b])
    # Reordena colunas
    cols = [
        "cenario",
        "n_abordados",
        "iam_churnar_no_grupo",
        "retidos_estimados",
        "custo_total",
        "receita_salva",
        "lucro",
        "roi",
    ]
    return df[cols]


def curva_roi_por_corte(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cortes: list = None,
    params: ParametrosCampanha = None,
) -> pd.DataFrame:
    """Calcula ROI para múltiplos cortes de top%. Útil para encontrar o ponto ótimo."""
    cortes = cortes or [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]
    params = params or ParametrosCampanha()

    resultados = []
    for c in cortes:
        threshold = np.quantile(y_prob, 1 - c)
        abordados = (y_prob >= threshold).astype(int)
        r = avaliar_cenario(y_true, abordados, params)
        r["top_pct"] = c
        resultados.append(r)

    return pd.DataFrame(resultados)
