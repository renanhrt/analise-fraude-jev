"""Análise de transações com o Jev (TypeSafe AI).

Cada transação vai como JSON (`state`) com três perguntas tipadas numa única chamada:
  - fraude: Noul  -> probabilidade de ser fraude (0 a 1)
  - padrao: Choice -> qual padrão de fraude parece ser
  - acao:   Choice -> o que fazer com a transação

A chave é lida da variável de ambiente TYPESAFE_API_KEY (ou do arquivo .env).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, TypeSafeAPIConnectionError, TypeSafeAPIError

# Colunas que NÃO vão para o Jev: rótulos e identificadores.
OCULTAS = {"fraude", "padrao_fraude", "historia_golpe", "transacao_id", "cliente_id", "prob_xgb"}

PERGUNTAS = {
    "fraude": Noul(
        instructions=(
            "Você é um analista de prevenção a fraudes de cartão de crédito. "
            "Avalie se esta transação é fraudulenta, comparando-a com o comportamento normal do cliente "
            "(media_cliente_30d, estado_cliente). Sinais típicos: muitas tentativas na última hora, valor muito "
            "acima da média, dispositivo novo com senha errada, compra presencial longe em pouco tempo "
            "desde a última (deslocamento impossível), madrugada. Um sinal isolado nem sempre é fraude."
        ),
        criteria={
            "true": "A transação foi feita por um fraudador, não pelo dono do cartão.",
            "false": "A transação é legítima, feita pelo próprio cliente.",
        },
    ),
    "padrao": Choice(
        instructions="Qual padrão de fraude esta transação mais se parece?",
        criteria={
            "teste_de_cartao": "Várias tentativas de valor baixo em pouco tempo para testar se o cartão funciona.",
            "cartao_clonado": "Compra presencial em local distante do cliente, pouco tempo após outra compra.",
            "conta_tomada": "Acesso online por dispositivo novo, senha errada, valor alto ou horário incomum.",
            "nenhum": "Transação compatível com o comportamento normal do cliente.",
        },
    ),
    "acao": Choice(
        instructions="Qual ação o sistema antifraude deve tomar com esta transação?",
        criteria={
            "aprovar": "Risco baixo: aprovar normalmente.",
            "pedir_2fa": "Risco moderado: pedir confirmação ao cliente (app/SMS) antes de aprovar.",
            "fila_analista": "Caso ambíguo: mandar para revisão humana.",
            "bloquear": "Risco alto e claro: bloquear e avisar o cliente.",
        },
    ),
}


# Experimento 2: transações com mensagem do cliente e golpes de engenharia social.
PERGUNTAS_TEXTO = {
    "fraude": Noul(
        instructions=(
            "Você é um analista de prevenção a fraudes de um banco. Avalie se esta transação é fraude, "
            "comparando-a com o comportamento normal do cliente (media_cliente_30d, estado_cliente) e lendo a "
            "mensagem_cliente, que é o que o cliente escreveu no chat do app nas 24h anteriores (vazia se não "
            "escreveu). Conta como fraude tanto um fraudador usando o cartão ou a conta quanto um golpe em que o "
            "próprio cliente foi enganado e está fazendo a transferência para um golpista. Nesses golpes o "
            "dispositivo, o local e o horário parecem normais, e a mensagem costuma revelar pressão, urgência, "
            "sigilo ou alguém se passando por banco, parente ou empresa. Mensagens comuns ou em que o cliente "
            "percebeu e evitou um golpe não indicam fraude."
        ),
        criteria={
            "true": "Fraude: feita por um fraudador, ou o cliente está sendo vítima de um golpe.",
            "false": "Transação legítima, feita pelo próprio cliente por vontade própria.",
        },
    ),
    "padrao": Choice(
        instructions="Qual padrão de fraude esta transação mais se parece?",
        criteria={
            **PERGUNTAS["padrao"].criteria,
            "golpe_engenharia_social": "O próprio cliente transfere dinheiro porque foi enganado por um golpista.",
        },
    ),
    "acao": PERGUNTAS["acao"],
}


def montar_estado(transacao: dict[str, Any]) -> dict[str, Any]:
    estado = {}
    for k, v in transacao.items():
        if k in OCULTAS:
            continue
        if isinstance(v, float) and math.isnan(v):
            v = "" if k == "mensagem_cliente" else None  # célula vazia do CSV vira NaN no pandas
        estado[k] = v
    if "dispositivo_novo" in estado:
        estado["dispositivo_novo"] = bool(estado["dispositivo_novo"])
    return estado


async def _analisar_uma(
    client: AsyncTypeSafeClient, sem: asyncio.Semaphore, transacao: dict[str, Any], perguntas: dict[str, Any]
) -> dict[str, Any]:
    async with sem:
        inicio = time.perf_counter()
        try:
            r = await client.system_one(state=montar_estado(transacao), questions=perguntas)
        except (TypeSafeAPIError, TypeSafeAPIConnectionError) as erro:
            return {"transacao_id": transacao["transacao_id"], "erro": f"{type(erro).__name__}: {erro}"}
        ms = (time.perf_counter() - inicio) * 1000
        item = {
            "transacao_id": transacao["transacao_id"],
            "prob_jev": r.nouls["fraude"].noul,
            "latencia_ms": round(ms, 1),
            "modelo": r.model,
            "tokens_entrada": r.usage.input_tokens,
        }
        # `padrao` e `acao` são opcionais: nem todo experimento faz essas perguntas.
        if "padrao" in r.choices:
            item["padrao_jev"] = r.choices["padrao"].choice
            item["padrao_confianca"] = r.choices["padrao"].confidence
        if "acao" in r.choices:
            item["acao_jev"] = r.choices["acao"].choice
            item["acao_probs"] = r.choices["acao"].probabilities
        return item


async def analisar(
    transacoes: list[dict[str, Any]],
    cache: Path,
    concorrencia: int = 8,
    cliente: AsyncTypeSafeClient | None = None,
    perguntas: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Analisa as transações, reaproveitando o que já está no cache (arquivo JSONL).

    `cliente` permite injetar um cliente já configurado (usado nos testes com API simulada).
    `perguntas` troca o conjunto de perguntas (padrão: PERGUNTAS, do experimento 1).
    Use um arquivo de cache diferente para cada conjunto de perguntas.
    """
    perguntas = perguntas or PERGUNTAS
    feitos: dict[str, dict[str, Any]] = {}
    if cache.exists():
        for linha in cache.read_text(encoding="utf-8").splitlines():
            item = json.loads(linha)
            if "erro" not in item:
                feitos[item["transacao_id"]] = item

    pendentes = [t for t in transacoes if t["transacao_id"] not in feitos]
    if pendentes:
        print(f"Chamando o Jev para {len(pendentes)} transações ({len(feitos)} já estavam no cache)...")
        sem = asyncio.Semaphore(concorrencia)
        cache.parent.mkdir(parents=True, exist_ok=True)
        async with cliente or AsyncTypeSafeClient() as client:
            tarefas = [_analisar_uma(client, sem, t, perguntas) for t in pendentes]
            with cache.open("a", encoding="utf-8") as f:
                for i, futuro in enumerate(asyncio.as_completed(tarefas), 1):
                    item = await futuro
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    if "erro" in item:
                        print(f"  erro em {item['transacao_id']}: {item['erro']}")
                    else:
                        feitos[item["transacao_id"]] = item
                    if i % 50 == 0:
                        print(f"  {i}/{len(pendentes)}")
    return feitos
