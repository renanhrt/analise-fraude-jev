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
import time
from pathlib import Path
from typing import Any

from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, TypeSafeAPIConnectionError, TypeSafeAPIError

# Colunas que NÃO vão para o Jev: rótulos e identificadores.
OCULTAS = {"fraude", "padrao_fraude", "transacao_id", "cliente_id", "prob_xgb"}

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


def montar_estado(transacao: dict[str, Any]) -> dict[str, Any]:
    estado = {k: v for k, v in transacao.items() if k not in OCULTAS}
    estado["dispositivo_novo"] = bool(estado["dispositivo_novo"])
    return estado


async def _analisar_uma(
    client: AsyncTypeSafeClient, sem: asyncio.Semaphore, transacao: dict[str, Any]
) -> dict[str, Any]:
    async with sem:
        inicio = time.perf_counter()
        try:
            r = await client.system_one(state=montar_estado(transacao), questions=PERGUNTAS)
        except (TypeSafeAPIError, TypeSafeAPIConnectionError) as erro:
            return {"transacao_id": transacao["transacao_id"], "erro": f"{type(erro).__name__}: {erro}"}
        ms = (time.perf_counter() - inicio) * 1000
        return {
            "transacao_id": transacao["transacao_id"],
            "prob_jev": r.nouls["fraude"].noul,
            "padrao_jev": r.choices["padrao"].choice,
            "padrao_confianca": r.choices["padrao"].confidence,
            "acao_jev": r.choices["acao"].choice,
            "acao_probs": r.choices["acao"].probabilities,
            "latencia_ms": round(ms, 1),
            "modelo": r.model,
            "tokens_entrada": r.usage.input_tokens,
        }


async def analisar(
    transacoes: list[dict[str, Any]],
    cache: Path,
    concorrencia: int = 8,
    cliente: AsyncTypeSafeClient | None = None,
) -> dict[str, dict[str, Any]]:
    """Analisa as transações, reaproveitando o que já está no cache (arquivo JSONL).

    `cliente` permite injetar um cliente já configurado (usado nos testes com API simulada).
    """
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
            tarefas = [_analisar_uma(client, sem, t) for t in pendentes]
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
