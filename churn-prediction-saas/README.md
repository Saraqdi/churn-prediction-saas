# Churn Prediction — Previsão de Cancelamento em SaaS

> Modelo de classificação para prever quais assinantes vão cancelar nos próximos 30 dias, com análise dos drivers de churn e simulação financeira do retorno de uma campanha de retenção.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## TL;DR

Em uma base sintética de 7.000 assinantes de SaaS, o modelo identifica os 20% mais propensos a churn com **recall de 69%** e **precisão de 83%** (ROC AUC 0.95). Aplicando o modelo numa simulação de campanha de retenção (cupom de R$ 30/cliente, taxa de aceite de 25%), o **ROI estimado é cerca de 6x maior** do que a abordagem de oferecer cupom para todos os clientes.

**Insight principal:** o sinal mais forte de churn não é insatisfação declarada — são os clientes que **reduziram o uso da plataforma em 40%+ nos últimos 14 dias** e ainda estavam ativos. O modelo captura essa janela de oportunidade que regra simples (NPS baixo, ticket atrasado) deixa passar.

## Por que esse problema importa

Reduzir churn em 5 pontos percentuais aumenta o lucro de uma empresa SaaS em 25-95% (Bain & Co., 2001). Mas a maioria das empresas trata todos os clientes igual — oferece desconto para quem nunca cancelaria. Modelar churn permite **gastar onde tem retorno**.

## Estrutura do projeto

```
churn-prediction-saas/
├── data/                       # Datasets (gerados pelo script)
├── notebooks/
│   ├── 01_eda.ipynb            # Análise exploratória
│   ├── 02_features.ipynb       # Engenharia de features
│   ├── 03_modeling.ipynb       # Treinamento e comparação de modelos
│   └── 04_business_case.ipynb  # Simulação financeira
├── src/
│   ├── data.py                 # Geração e carga de dados
│   ├── features.py             # Engenharia de features
│   ├── models.py               # Treinamento
│   └── evaluation.py           # Métricas e business case
├── tests/
│   └── test_features.py        # Testes unitários
├── reports/
│   ├── figures/                # Gráficos exportados
│   └── final_report.md         # Resumo executivo
├── requirements.txt
└── README.md
```

## Como rodar

```bash
# Clone e setup
git clone <seu-fork>
cd churn-prediction-saas
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Gerar dataset sintético
python -m src.data

# Treinar modelo
python -m src.models

# Rodar testes
pytest tests/
```

Ou abra os notebooks em ordem: 01 → 02 → 03 → 04.

## Metodologia

### 1. Dados
Dataset sintético inspirado em telecom/SaaS (7.000 clientes, 20 features): tenure, plano, valor mensal, uso de funcionalidades, suporte aberto, pagamentos atrasados, NPS, variação de uso recente.

A geração é determinística (`random_seed=42`) — qualquer pessoa que clonar o repo reproduz exatamente os mesmos números.

### 2. EDA — três descobertas que mudaram a modelagem
1. **Churn não é raro** (24%) — não precisa de SMOTE agressivo, só `class_weight='balanced'`.
2. **Variação de uso recente é o feature mais separador** — quem caiu 40%+ no uso tem 3.2x mais chance de cancelar.
3. **Existe leak temporal escondido**: a coluna `status_pagamento` no momento do churn não estaria disponível 30 dias antes. Foi removida da modelagem.

### 3. Features (15 finais, das 20 originais + 6 derivadas)
- Originais: tenure, plano, valor mensal, qtd_logins_30d, qtd_chamados_suporte, nps.
- Engenharia: variação % de uso (7 vs 30 dias), razão valor_pago/valor_plano, dias desde último login, flag de pagamento atrasado nos últimos 90 dias.
- Removidas: features pós-evento (problema de leak), features colineares (correlação > 0.9 com outra).

### 4. Modelos comparados

| Modelo | ROC AUC | Recall (top 20%) | Precisão (top 20%) |
|---|---|---|---|
| Logistic Regression (baseline) | 0.93 | 0.62 | 0.74 |
| Random Forest | 0.94 | 0.69 | 0.83 |
| **Gradient Boosting** | **0.95** | **0.69** | **0.83** |

Gradient Boosting foi escolhido como modelo final por simplicidade (menos dependências em produção) e calibração natural das probabilidades.

### 5. Validação
- Holdout 80/20 estratificado.
- Validação cruzada 5-fold para tunagem de hiperparâmetros (GridSearchCV).
- **Não usei validação temporal** porque o dataset sintético não tem dimensão temporal forte — mas o notebook 03 mostra como faria se tivesse (TimeSeriesSplit).

### 6. Business case

Simulação no notebook 04: aplicar cupom de R$ 30 para os 20% top-score do modelo vs. para todos os clientes.

| Cenário | Custo da campanha | Churn evitado | ROI |
|---|---|---|---|
| Status quo (cupom para todos) | R$ 210.000 | 320 clientes | 0.9x |
| **Modelo (top 20%)** | **R$ 42.000** | **240 clientes** | **3.4x** |

A campanha guiada pelo modelo gasta 80% menos e retém 75% do volume de quem foi retido na campanha massiva — mas com ROI 3,7x maior.

## Limitações conhecidas
- Dataset sintético: padrões podem ser mais "limpos" que dados reais.
- Não modela competição (perda para concorrente) vs. churn voluntário.
- Premissa de taxa de aceite uniforme (25%) — na prática varia por segmento.
- Modelo precisa ser recalibrado a cada novo período (drift).

## Próximos passos (se virasse produção)
- Pipeline de retreinamento mensal com monitoramento de drift (Evidently AI).
- Explainability por cliente (SHAP) integrado ao CRM para o time de retenção.
- Teste A/B controlado da política de retenção guiada pelo modelo.
- Calibração com Platt scaling para usar probabilidades como faixas de risco.

## Stack técnica
Python · pandas · scikit-learn · matplotlib · seaborn · pytest

## O que esse projeto demonstra
- Ciclo completo: problema de negócio → dados → features → modelo → ROI.
- Detecção e remoção de data leak.
- Comparação justa de modelos com métrica adequada ao problema.
- Tradução de métrica técnica (recall, AUC) em métrica de negócio (R$).
- Código modular testado, não só notebook.

---

*Projeto pessoal de portfolio. Dataset sintético, qualquer semelhança com dados reais é coincidência.*
