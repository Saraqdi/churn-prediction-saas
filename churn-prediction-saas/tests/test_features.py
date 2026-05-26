"""
Testes do módulo de features.

Filosofia: testar transformações pontuais. Não tentar testar o modelo
em si (isso é trabalho de validação cruzada).
"""
import numpy as np
import pandas as pd
import pytest

from src.features import (
    LEAK_FEATURES,
    add_flag_pagamento_problematico,
    add_ratio_valor_plano,
    add_variacao_uso,
    build_features,
    remove_leak_features,
)


@pytest.fixture
def df_minimo():
    """DataFrame mínimo viável para os testes."""
    return pd.DataFrame(
        {
            "cliente_id": [1, 2, 3],
            "tenure_meses": [3, 24, 60],
            "plano": ["Basico", "Padrao", "Premium"],
            "valor_mensal": [50.0, 90.0, 180.0],
            "metodo_pagamento": ["Cartao", "Pix", "Boleto"],
            "tem_dependentes": [0, 1, 0],
            "logins_30d": [30, 15, 9],
            "logins_7d": [3, 5, 2],
            "funcionalidades_usadas": [3, 7, 11],
            "horas_uso_30d": [20.0, 12.0, 8.0],
            "chamados_suporte_90d": [4, 0, 1],
            "pagamentos_atrasados_90d": [2, 0, 0],
            "nps": [3, 8, 10],
            "status_pagamento_atual": ["em_atraso", "ok", "ok"],
            "churn": [1, 0, 0],
        }
    )


def test_remove_leak_features_apaga_colunas_esperadas(df_minimo):
    out = remove_leak_features(df_minimo)
    for col in LEAK_FEATURES:
        assert col not in out.columns


def test_remove_leak_features_preserva_outras_colunas(df_minimo):
    out = remove_leak_features(df_minimo)
    assert "tenure_meses" in out.columns
    assert "churn" in out.columns


def test_remove_leak_features_idempotente(df_minimo):
    """Chamar a função duas vezes não deve dar erro."""
    out1 = remove_leak_features(df_minimo)
    out2 = remove_leak_features(out1)
    pd.testing.assert_frame_equal(out1, out2)


def test_add_variacao_uso_detecta_queda(df_minimo):
    out = add_variacao_uso(df_minimo)
    # Cliente 1: 30 logins/30d (1/dia) vs 3 logins/7d (0.43/dia) -> queda forte
    assert out.loc[0, "variacao_uso_pct"] > 0.4
    assert out.loc[0, "queda_uso_significativa"] == 1


def test_add_variacao_uso_sem_divisao_por_zero():
    """Cliente sem logins não deve quebrar a função."""
    df = pd.DataFrame({"logins_30d": [0], "logins_7d": [0]})
    out = add_variacao_uso(df)
    assert pd.notna(out.loc[0, "variacao_uso_pct"])


def test_add_ratio_valor_plano(df_minimo):
    out = add_ratio_valor_plano(df_minimo)
    # Cada plano tem só 1 cliente, então ratio deve ser 1.0 para todos
    assert all(out["ratio_valor_plano"] == 1.0)


def test_add_flag_pagamento_problematico(df_minimo):
    out = add_flag_pagamento_problematico(df_minimo)
    # Cliente 1 tem 2 atrasos, cliente 2 e 3 têm 0
    assert out.loc[0, "teve_atraso_pagamento"] == 1
    assert out.loc[1, "teve_atraso_pagamento"] == 0
    assert out.loc[2, "teve_atraso_pagamento"] == 0


def test_build_features_pipeline_completo(df_minimo):
    """Pipeline completo deve rodar sem erro e produzir colunas esperadas."""
    out = build_features(df_minimo)

    # Colunas esperadas após pipeline
    assert "variacao_uso_pct" in out.columns
    assert "ratio_valor_plano" in out.columns
    assert "teve_atraso_pagamento" in out.columns

    # Leak deve ter sido removido
    assert "status_pagamento_atual" not in out.columns

    # Categóricas devem ter sido encoded (não devem aparecer mais)
    assert "plano" not in out.columns
    # Mas devem aparecer como dummies
    cols_plano = [c for c in out.columns if c.startswith("plano_")]
    assert len(cols_plano) >= 1


def test_build_features_preserva_target(df_minimo):
    """O target churn não pode sumir durante o pipeline."""
    out = build_features(df_minimo)
    assert "churn" in out.columns
    assert (out["churn"] == df_minimo["churn"]).all()


def test_build_features_nao_modifica_input(df_minimo):
    """Funções devem ser puras — não modificar o DataFrame de entrada."""
    df_original = df_minimo.copy()
    _ = build_features(df_minimo)
    pd.testing.assert_frame_equal(df_minimo, df_original)
