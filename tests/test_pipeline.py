"""Testes do pipeline. Nenhum teste chama a API real: o Jev é simulado com MockTransport."""

from __future__ import annotations

import asyncio
import json

import httpx2
import numpy as np
import pytest
from typesafe_sdk import AsyncTypeSafeClient

from gerar_dados import gerar
from jev_fraude import OCULTAS, PERGUNTAS, analisar, montar_estado
from metricas import calcular
from modelo_xgb import preparar


@pytest.fixture(scope="module")
def dados():
    return gerar(n=3000, taxa_fraude=0.05, seed=1)


def test_dados_tem_fraude_e_padroes(dados):
    assert len(dados) == 3000
    assert 0.02 < dados.fraude.mean() < 0.08
    assert set(dados.padrao_fraude) == {"nenhum", "teste_de_cartao", "cartao_clonado", "conta_tomada"}
    assert (dados.loc[dados.fraude == 0, "padrao_fraude"] == "nenhum").all()


def test_dados_reprodutiveis():
    assert gerar(200, 0.05, seed=7).equals(gerar(200, 0.05, seed=7))


def test_features_sem_valores_vazios(dados):
    x = preparar(dados)
    assert len(x) == len(dados)
    assert not x.isna().any().any()
    assert "fraude" not in x.columns


def test_estado_do_jev_nao_vaza_rotulo(dados):
    estado = montar_estado(dados.iloc[0].to_dict())
    assert not OCULTAS & estado.keys()
    json.dumps(estado)  # precisa ser serializável


def test_metricas_modelo_perfeito():
    y = np.array([0, 0, 1, 1])
    m = calcular(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["pr_auc"] == 1.0 and m["recall"] == 1.0 and m["fp"] == 0


def _resposta_falsa(req: httpx2.Request) -> httpx2.Response:
    corpo = json.loads(req.content)
    assert set(corpo["questions"]) == set(PERGUNTAS)
    assert not OCULTAS & corpo["state"].keys()
    prob = 0.9 if corpo["state"]["tentativas_ultima_hora"] >= 4 else 0.1
    return httpx2.Response(200, json={
        "model": "jev-mock",
        "usage": {"input_tokens": 300, "output_tokens": 0},
        "answers": {
            "fraude": {"type": "noul", "noul": prob},
            "padrao": {"type": "choice", "choice": "nenhum", "confidence": 0.8,
                       "probabilities": {"teste_de_cartao": 0.1, "cartao_clonado": 0.05,
                                         "conta_tomada": 0.05, "nenhum": 0.8}},
            "acao": {"type": "choice", "choice": "aprovar", "confidence": 0.8,
                     "probabilities": {"aprovar": 0.8, "pedir_2fa": 0.1, "fila_analista": 0.05, "bloquear": 0.05}},
        },
    })


def test_analisar_com_api_simulada_e_cache(dados, tmp_path):
    transacoes = dados.head(12).to_dict("records")
    cache = tmp_path / "cache.jsonl"

    def cliente():
        return AsyncTypeSafeClient(api_key="falsa", transport=httpx2.MockTransport(_resposta_falsa))

    resultado = asyncio.run(analisar(transacoes, cache, concorrencia=4, cliente=cliente()))
    assert len(resultado) == 12
    item = next(iter(resultado.values()))
    assert 0 <= item["prob_jev"] <= 1 and item["acao_jev"] == "aprovar" and item["modelo"] == "jev-mock"
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 12

    # Segunda rodada: tudo vem do cache, nenhuma chamada nova.
    def sem_rede(_req):
        raise AssertionError("não deveria chamar a API")

    bloqueado = AsyncTypeSafeClient(api_key="falsa", transport=httpx2.MockTransport(sem_rede))
    assert len(asyncio.run(analisar(transacoes, cache, cliente=bloqueado))) == 12
