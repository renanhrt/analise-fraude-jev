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

Experimento 2 (texto livre + poucos rótulos):

```powershell
.\.venv\Scripts\python src\gerar_dados_texto.py              # 20 mil transações com mensagem do cliente
.\.venv\Scripts\python src\experimento_texto.py --sem-jev     # só o XGBoost, sem chamar a API
.\.venv\Scripts\python src\experimento_texto.py               # completo (~580 chamadas ao Jev)
```

Experimento 3 (fraudes reais do IEEE-CIS): baixe os dados da competição
[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) no Kaggle
(é preciso aceitar as regras) e extraia `train_transaction.csv` e `train_identity.csv` em `dados/ieee/`.

```powershell
.\.venv\Scripts\python src\experimento_ieee.py --sem-jev     # só o XGBoost
.\.venv\Scripts\python src\experimento_ieee.py               # completo (~1.500 chamadas ao Jev)
```

Experimento 4 (híbridos; precisa dos dados dos experimentos 2 e 3):

```powershell
.\.venv\Scripts\python src\experimento_hibrido.py            # ~8.400 chamadas ao Jev (avaliação vem do cache)
```

### Testes

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check .
```

Os testes simulam a API do Jev (`httpx2.MockTransport`) e nunca usam a chave real. A CI roda
lint, testes e os dois experimentos sem o Jev a cada push.

## Estrutura

```
src/
  gerar_dados.py   dataset sintético com padrões de fraude
  modelo_xgb.py    features, treino e avaliação do XGBoost
  jev_fraude.py    perguntas ao Jev, chamadas assíncronas e cache
  avaliar.py       experimento 1: comparação XGBoost x Jev x Híbrido
  gerar_dados_texto.py  dataset com mensagem do cliente e golpes de engenharia social
  experimento_texto.py  experimento 2: texto livre, poucos rótulos e golpes inéditos
  experimento_ieee.py   experimento 3: fraudes reais (IEEE-CIS), divisão temporal
  experimento_hibrido.py  experimento 4: média x empilhamento x cascata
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

## Experimento 1: só colunas numéricas e categóricas (dezembro de 2026, `jev-1.14.0`)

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

## Experimento 2: texto livre, poucos rótulos e golpes inéditos

Cada transação traz `mensagem_cliente`, o que o cliente escreveu no chat do app nas 24h
anteriores. Entra um quarto padrão de fraude, o **golpe de engenharia social**: o próprio cliente
faz um Pix porque foi enganado (falso funcionário do banco, falso parente, prêmio, investimento
milagroso...). Aparelho, local e horário são os de sempre, então o sinal está quase todo no texto.
Também há mensagens legítimas com as mesmas palavras ("recebi uma ligação do banco, desliguei",
"meu filho trocou de número, como atualizo?").

- **Poucos rótulos:** o XGBoost é treinado com 10, 25, 50, 100 ou todas as 352 fraudes rotuladas
  (sempre com todas as legítimas), com 3 sorteios por orçamento.
- **Golpes inéditos:** 4 dos 10 roteiros de golpe nunca aparecem no treino, só na avaliação,
  porque na vida real os golpistas mudam de roteiro o tempo todo.
- **XGB tabular+texto** usa TF-IDF da mensagem. O **híbrido** faz a média dos rankings de
  XGB tabular+texto e Jev.
- A avaliação tem 576 transações do teste: 176 fraudes, das quais 78 são golpes e 30 usam
  roteiros inéditos.

PR-AUC (média dos 3 sorteios):

| Fraudes rotuladas | XGB tabular | XGB tabular+texto | **Jev (sem treino)** | Híbrido |
|---|---|---|---|---|
| 10 | 0,774 | 0,854 | **0,872** | **0,913** |
| 25 | 0,899 | 0,925 | 0,872 | **0,947** |
| 50 | 0,932 | 0,950 | 0,872 | **0,957** |
| 100 | 0,970 | **0,974** | 0,872 | 0,966 |
| 352 (todas) | 0,985 | **0,987** | 0,872 | 0,967 |

PR-AUC só nos golpes (golpes x legítimas):

| Fraudes rotuladas | XGB tabular | XGB tabular+texto | **Jev** | Híbrido |
|---|---|---|---|---|
| 10 | 0,541 | 0,777 | **0,964** | 0,930 |
| 100 | 0,891 | 0,912 | 0,964 | **0,981** |
| 352 (todas) | 0,948 | 0,947 | 0,964 | **0,984** |

PR-AUC só nos **golpes de roteiro inédito**:

| Fraudes rotuladas | XGB tabular | XGB tabular+texto | **Jev** | Híbrido |
|---|---|---|---|---|
| 10 | 0,379 | 0,558 | **0,920** | 0,856 |
| 100 | 0,789 | 0,541 | 0,920 | **0,947** |
| 352 (todas) | 0,909 | 0,703 | 0,920 | **0,952** |

**Conclusões:**

- **Nos golpes, o Jev sem treino ganha de qualquer XGBoost.** Ele identificou o padrão certo
  em 78 de 78 golpes, não aprovou nenhum e mandou bloquear 72.
- **Golpes inéditos são o ponto forte do Jev.** O XGBoost com TF-IDF decora as palavras dos
  roteiros que viu e piora nos novos: PR-AUC 0,70 com todos os rótulos, abaixo até do XGBoost
  sem texto. O Jev entende a situação, e não as palavras, e fica em 0,92.
- **As mensagens que imitam golpe não enganaram o Jev.** As 53 legítimas com "ligação do banco",
  "filho", "sorteio" etc. tiveram probabilidade média de 0,17, igual à das legítimas sem
  mensagem (0,16), e só 2 foram bloqueadas.
- **Com poucos rótulos (até ~50 fraudes), o híbrido é o melhor no geral.** A partir de ~100
  fraudes rotuladas, o XGBoost sozinho passa à frente no PR-AUC geral, mas o híbrido continua
  melhor nos golpes.
- **No geral, o Jev acertou o padrão em 89% das fraudes.** Ele continua fraco em teste de cartão
  sutil e em parte dos cartões clonados.
- **Custo de atrito:** o Jev mandou 143 das 400 legítimas para 2FA e bloqueou 15, quase sempre
  por valor muito acima da média ou aparelho novo. Num sistema real, o limiar de 2FA precisaria
  de ajuste.
- **Velocidade:** mediana de 201 ms, p95 de 261 ms, cerca de 1.000 tokens por transação.

**Ressalvas:** os dados e as mensagens são sintéticos, feitos a partir de modelos de frase. As
instruções enviadas ao Jev descrevem o que é um golpe de engenharia social, ou seja, levam
conhecimento de especialista que o XGBoost só tira dos rótulos. Isso é justo, porque escrever
essas instruções é o "treino" do Jev, mas precisa ficar claro ao comparar.

## Experimento 3: fraudes reais (IEEE-CIS)

590.540 compras online reais da Vesta ([IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection),
3,4% de fraude no período de teste).

- **Divisão temporal:** treino com os primeiros 80% do tempo e teste com os 20% finais.
- **Amostra:** o Jev recebeu 1.500 transações do teste (400 fraudes e 1.100 legítimas). Todas as
  métricas foram **reponderadas para a proporção real de fraude**.
- **O que cada modelo vê:**
  - *XGB completo* usa todas as colunas, menos V1-V339.
  - *XGB legível* e o *Jev* veem só as 19 colunas com significado conhecido: valor, horário,
    bandeira, tipo de cartão, domínio do e-mail, dispositivo e histórico do cartão.
- **Instruções do Jev:** só explicam os campos, sem descrever padrões de fraude.

| Fraudes rotuladas | XGB completo | XGB legível | **Jev (sem treino)** | Híbrido (completo + Jev) |
|---|---|---|---|---|
| 100 | 0,247 | 0,081 | 0,049 | 0,083 |
| 1.000 | 0,431 | 0,171 | 0,049 | 0,123 |
| 16.599 (todas) | **0,545** | 0,258 | 0,049 | 0,156 |

PR-AUC na proporção real. Um palpite aleatório teria 0,034. ROC-AUC do Jev: 0,583.

**Conclusões:**

- **Em fraude real de e-commerce, o Jev sem treino ficou só um pouco melhor que o acaso.** Um
  XGBoost treinado com apenas 100 fraudes rotuladas, usando as mesmas colunas, já foi melhor.
  Misturar o Jev no híbrido piorou todos os XGBoost.
- **Na proporção real, bloquear pelo Jev seria inviável.** As transações que ele mandou bloquear
  teriam cerca de 20 clientes legítimos para cada fraude.
- **O motivo é que o Jev usa a intuição de manual, e nestes dados ela aponta para o lado errado.**
  Correlações de Spearman na amostra:

  | Campo | Peso para o Jev | Relação real com fraude |
  |---|---|---|
  | distância entre endereços | +0,48 | −0,01 |
  | verificações que não conferem | +0,45 | **−0,26** |
  | valor da compra | +0,29 | +0,03 |
  | dias desde o início do cartão | −0,40 | −0,21 |

- **O sinal mais forte é anônimo.** O código de produto "C" teve 60% de fraude na amostra, contra
  17% no "W", mas o Jev não tem como saber o que esses códigos significam. Cartão de crédito
  também é bem mais arriscado que débito, e o Jev quase não diferenciou os dois.
- **Parte do erro foi minha.** O significado das colunas M1-M9 não é divulgado. Eu as descrevi
  como "verificações que conferem / não conferem", mas na prática o campo estar preenchido indica
  *menos* fraude, seja qual for o valor. Isso confundiu o Jev nesse campo. Corrigir essa descrição
  agora, olhando o resultado do teste, seria ajustar o modelo ao teste, então deixei como está.
- **Velocidade:** mediana de 199 ms, p95 de 275 ms, cerca de 900 tokens por transação.

## Experimento 4: o jeito certo de combinar XGBoost e Jev

Nos experimentos 2 e 3, o híbrido era a **média** das notas, com peso fixo. Quando o Jev erra,
como nos dados reais, a média só atrapalha. Aqui foram testadas duas alternativas:

- **Empilhado:** as respostas do Jev (probabilidade de fraude, probabilidades de cada ação e
  padrão) viram **colunas do XGBoost**, que aprende com os rótulos o quanto confiar nelas.
- **Cascata:** o XGBoost dá nota a tudo, e só a fração mais suspeita do tráfego vai para o Jev
  e passa a usar o modelo empilhado.

Para a comparação ser justa, o XGBoost com e sem as colunas do Jev treina **nas mesmas
transações e com os mesmos rótulos**. É um "pool" de treino anotado pelo Jev: 3.352 transações
no cenário com texto e 5.000 no IEEE-CIS. A avaliação usa as mesmas amostras dos experimentos 2
e 3, com as métricas reponderadas para a proporção real de fraude.

**Com texto (dados do experimento 2), PR-AUC na proporção real:**

| Fraudes rotuladas | XGB tabular+texto | Jev | Média | **XGB tabular + Jev (empilhado)** |
|---|---|---|---|---|
| 25 | 0,674 | 0,640 | 0,759 | **0,794** |
| 100 | 0,850 | 0,640 | 0,827 | **0,904** |
| 352 (todas) | 0,913 | 0,640 | 0,845 | **0,967** |

Golpes de roteiro inédito (PR-AUC):

| Fraudes rotuladas | XGB tabular+texto | **XGB tabular + Jev (empilhado)** |
|---|---|---|
| 25 | 0,172 | **0,839** |
| 352 (todas) | 0,236 | **0,917** |

**Fraudes reais (IEEE-CIS), PR-AUC na proporção real:**

| Fraudes rotuladas | XGB completo | Média | Empilhado |
|---|---|---|---|
| 100 | **0,328** | 0,112 | 0,317 |
| 1.000 | **0,457** | 0,143 | 0,423 |

**Cascata no cenário com texto (PR-AUC conforme a fração do tráfego enviada ao Jev):**

| Fraudes rotuladas | 0% (só XGB) | 2% | 5% | **10%** | 25% | 100% |
|---|---|---|---|---|---|---|
| 25 | 0,674 | 0,686 | 0,731 | **0,784** | 0,802 | 0,804 |
| 352 (todas) | 0,913 | 0,913 | 0,939 | **0,957** | 0,960 | 0,960 |

**Conclusões:**

- **O empilhamento é o híbrido certo quando há texto.** Ele superou todos os outros modelos em
  todos os orçamentos de rótulos, e a média ficou sempre abaixo dele. Com todos os rótulos, o
  PR-AUC subiu de 0,913 para 0,967.
- **A divisão de trabalho funciona.** O melhor modelo foi o XGBoost só com as colunas numéricas
  mais as colunas do Jev: o TF-IDF deixou de ser necessário, porque o Jev lê o texto melhor.
- **Golpes inéditos:** o XGBoost com TF-IDF decora palavras e fica em 0,24. Com as colunas do
  Jev, chega a 0,92.
- **Cascata: mandar só os 10% mais suspeitos ao Jev já captura quase todo o ganho.** Com todos os
  rótulos, o PR-AUC fica em 0,957 contra 0,960, com 90% menos chamadas à API.
- **Nos dados reais sem texto, o empilhamento quase não atrapalha, mas também não ajuda.** Ficou
  entre 0,01 e 0,03 abaixo do XGBoost sozinho, enquanto a média derrubou o PR-AUC pela metade.
  Ou seja, o XGBoost aprendeu a quase ignorar o Jev. Ainda assim, sem um sinal que o Jev entenda,
  chamá-lo é só custo.
- **Recomendação prática:** use o XGBoost como base. Se houver texto (mensagens, descrições,
  conversas), envie ao Jev só a fração mais suspeita do tráfego, cerca de 10%, e use as respostas
  dele como colunas do modelo. Sem texto, não vale a pena chamar o Jev.

**Ressalvas:** o cenário com texto continua sintético. O pool de treino tem menos legítimas que
nos experimentos 2 e 3, então os números absolutos não são comparáveis com as tabelas anteriores.
Compare os modelos dentro de cada tabela. Com 1.000 fraudes no IEEE-CIS houve só uma repetição.

## O que os experimentos mostram juntos

| | Dados sintéticos com regras de manual | Texto e golpes inéditos | Fraude real de e-commerce |
|---|---|---|---|
| Jev sem treino | bom (ROC-AUC 0,88) | **melhor que o XGBoost** nos golpes | quase aleatório (0,58) |
| XGBoost + Jev empilhado | — | **melhor de todos** (0,967) | um pouco abaixo do XGBoost (o Jev é quase ignorado) |

O Jev funciona quando o sinal está em algo que ele **entende**: texto, intenção, contexto e regras
que um especialista explicaria. Ele não substitui um modelo treinado quando o sinal está em
estatísticas específicas do negócio, como colunas anônimas, códigos internos e padrões que só
aparecem nos rótulos. Na prática, o que funciona é dividir o trabalho: o XGBoost cuida das
colunas numéricas e o Jev lê texto, como mensagens, descrições e conversas. As respostas do Jev
entram como colunas do XGBoost (empilhamento), não numa média, e só para a fração mais suspeita
do tráfego (cascata).

## Próximos passos

- [x] Texto livre, poucos rótulos e golpes inéditos (experimento 2)
- [x] Fraudes reais do IEEE-CIS (experimento 3)
- [x] Híbridos: média x empilhamento x cascata (experimento 4)
- [ ] Testar o empilhamento com texto real (mensagens escritas por pessoas)
- [ ] Usar mensagens reais (anonimizadas) ou escritas por pessoas, não por modelos de frase
- [ ] Mandar a nota do XGBoost dentro do `state` do Jev, em vez de só fazer a média
- [ ] Escolher o limiar pelo custo (perder uma fraude custa mais que um alarme falso)
- [ ] Explicar as decisões com SHAP
