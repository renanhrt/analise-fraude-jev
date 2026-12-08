# Análise de fraude de crédito com Jev

[![CI](https://github.com/renanhrt/analise-fraude-jev/actions/workflows/ci.yml/badge.svg)](https://github.com/renanhrt/analise-fraude-jev/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Jev](https://img.shields.io/badge/modelo-Jev%20(TypeSafe%20AI)-purple)

Detecção de fraude em transações de cartão de crédito comparando um modelo clássico de
machine learning com o **Jev**, o modelo de decisão da [TypeSafe AI](https://typesafe.ai).
O Jev não gera texto: ele recebe um JSON e devolve respostas tipadas com probabilidades.

## Abordagens comparadas

| Abordagem | Como funciona |
|---|---|
| **XGBoost** | Treinado com transações rotuladas, que é o padrão do mercado |
| **Jev** | Sem treino: recebe a transação em JSON e responde perguntas tipadas |
| **Híbrido** | Média ponderada das duas probabilidades (`--peso-jev`) |

Para cada transação, o Jev responde três perguntas numa única chamada:

| Pergunta | Tipo | Resposta |
|---|---|---|
| `fraude` | Noul (sim/não) | probabilidade de fraude, de 0 a 1 |
| `padrao` | Choice | `teste_de_cartao`, `cartao_clonado`, `conta_tomada` ou `nenhum` |
| `acao` | Choice | `aprovar`, `pedir_2fa`, `fila_analista` ou `bloquear` |

```mermaid
flowchart LR
    T[Transação JSON] --> X[XGBoost<br/>probabilidade]
    T --> J[Jev<br/>fraude · padrão · ação]
    X --> H[Híbrido]
    J --> H
    H --> D{Decisão}
```

## Dados

`src/gerar_dados.py` gera transações **sintéticas**, com cerca de 2% de fraude em três padrões:

- **Teste de cartão:** várias tentativas de valor baixo, online, em poucos minutos
- **Cartão clonado:** compra presencial longe do cliente, pouco depois de outra compra
- **Conta tomada:** dispositivo novo, senha errada, valor muito acima da média, madrugada

Há fraudes que imitam o comportamento normal do cliente, compras legítimas incomuns
(viagens, compras grandes) e um pouco de ruído nos rótulos, para o problema não ficar trivial.
Como os dados são inventados, dá para mandá-los à API sem nenhum problema de LGPD.

## Como rodar

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
copy .env.example .env    # coloque sua chave em TYPESAFE_API_KEY

.\.venv\Scripts\python src\gerar_dados.py      # 30 mil transações em dados/
.\.venv\Scripts\python src\modelo_xgb.py       # treina e avalia o XGBoost
.\.venv\Scripts\python src\avaliar.py --legitimas 20 --max-fraudes 10   # teste rápido com o Jev
.\.venv\Scripts\python src\avaliar.py          # comparação completa (~500 chamadas)
```

As respostas do Jev ficam em `dados/cache_jev.jsonl`. Se você rodar de novo, o que já foi
analisado não é enviado outra vez para a API.

### Testes

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
```

Os testes simulam a API do Jev (`httpx2.MockTransport`) e nunca usam a chave real. A CI roda
lint, testes e o pipeline do XGBoost a cada push.

## Estrutura

```
src/
  gerar_dados.py   dataset sintético com padrões de fraude
  modelo_xgb.py    features, treino e avaliação do XGBoost
  jev_fraude.py    perguntas ao Jev, chamadas assíncronas e cache
  avaliar.py       comparação XGBoost x Jev x Híbrido
  metricas.py      PR-AUC, ROC-AUC, precisão, recall
tests/             testes com a API simulada
```

## Como ler os resultados

- **Use PR-AUC, não acurácia.** Com 2% de fraude, um modelo que diz "nunca é fraude" teria 98% de acurácia.
- A amostra do `avaliar.py` traz todas as fraudes do teste e só uma parte das legítimas, para
  gastar poucas chamadas. Por isso ela tem mais fraude que a realidade. Compare os modelos
  entre si, não com o resultado do XGBoost no teste completo.
- O XGBoost aprende com os rótulos e o Jev não. A pergunta interessante é onde o Jev ajuda:
  no híbrido, ao identificar o padrão e ao sugerir a ação.

## Resultados (dezembro de 2026, `jev-1.14.0`)

Amostra com 500 transações do conjunto de teste (166 fraudes e 334 legítimas), rodada com
`python src/avaliar.py --limiar-jev 0.25`.

| Modelo | PR-AUC | ROC-AUC | Recall com precisão ≥ 90% | Fraudes pegas | Alarmes falsos |
|---|---|---|---|---|---|
| XGBoost (limiar 0,5) | **0,991** | **0,996** | **0,994** | 142 | 3 |
| Jev sem treino (limiar 0,25) | 0,842 | 0,878 | 0,651 | 118 | 26 |
| Híbrido (limiar 0,375) | 0,982 | 0,991 | 0,946 | 143 | 3 |

Recall por padrão de fraude:

| Padrão | XGBoost | Jev |
|---|---|---|
| Cartão clonado | 98% | 76% |
| Conta tomada | 77% | **85%** |
| Teste de cartão | 89% | 43% |

**Conclusões:**

- **Nestes dados, o XGBoost vence com folga.** Ele foi treinado com cerca de 21 mil exemplos
  rotulados, gerados a partir das mesmas colunas que ele recebe. A média com o Jev não melhora
  o resultado, e só baixar o limiar do XGBoost para 0,2 já pega 92% das fraudes com 4 alarmes falsos.
- **Sem nenhum exemplo rotulado, o Jev chegou a ROC-AUC 0,88.** Isso é útil quando ainda não
  existe histórico de fraudes, o chamado *cold start*.
- **Conta tomada é onde o Jev se sai melhor** (85% contra 77%). Das 24 fraudes que o XGBoost
  perdeu, o Jev sugeriu 2FA ou bloqueio em 19.
- **As perguntas de padrão e ação funcionam:** o padrão certo em 75% das fraudes, e
  `bloquear` acertou em 77 de 81 casos (95% de precisão).
- **Velocidade e custo:** latência mediana de 198 ms, p95 de 257 ms, cerca de 900 tokens por transação.
- **Ponto fraco:** o teste de cartão "sutil" (poucas tentativas, valor normal) passa despercebido pelo Jev.

Para o Jev mostrar vantagem de verdade, o próximo experimento precisa de dados em que ele
tenha algo a ganhar: texto livre (mensagens do cliente, descrições) ou poucos rótulos para treinar.

## Próximos passos

- [ ] Trocar os dados sintéticos por um dataset público (IEEE-CIS ou PaySim)
- [ ] Mandar a nota do XGBoost dentro do `state` do Jev, em vez de só fazer a média
- [ ] Escolher o limiar pelo custo (perder uma fraude custa mais que um alarme falso)
- [ ] Explicar as decisões com SHAP
