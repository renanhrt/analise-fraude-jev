"""Testes do experimento 4 (híbridos). O Jev é simulado; nenhuma chamada real."""

from __future__ import annotations

import json

import httpx2
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from test_experimento_ieee import _ieee_falso
from typesafe_sdk import AsyncTypeSafeClient

import experimento_hibrido as hib
import jev_fraude
from gerar_dados_texto import gerar_com_texto


def test_colunas_jev():
    itens = [{"prob_jev": 0.7, "acao_probs": {"aprovar": 0.1, "pedir_2fa": 0.2, "fila_analista": 0.3,
                                               "bloquear": 0.4}, "padrao_jev": "conta_tomada"},
             {"prob_jev": 0.1, "acao_probs": {"aprovar": 0.9}}]
    cols = hib.colunas_jev(itens)
    assert cols.loc[0, "jev_prob_fraude"] == 0.7 and cols.loc[0, "jev_acao_bloquear"] == 0.4
    assert cols.loc[0, "jev_padrao_conta_tomada"] == 1.0 and cols.loc[0, "jev_padrao_nenhum"] == 0.0
    assert np.isnan(cols.loc[1, "jev_acao_bloquear"]) and np.isnan(cols.loc[1, "jev_padrao_conta_tomada"])


def test_anexar_dataframe_e_esparsa():
    jev = pd.DataFrame({"jev_prob_fraude": [0.1, 0.9]})
    df = hib.anexar(pd.DataFrame({"a": [1, 2]}, index=[10, 20]), jev)
    assert list(df.columns) == ["a", "jev_prob_fraude"] and df["jev_prob_fraude"].tolist() == [0.1, 0.9]
    esp = hib.anexar(csr_matrix(np.array([[1.0], [2.0]])), jev)
    assert esp.shape == (2, 2) and esp[1, 1] == 0.9


def test_cascata_manda_so_os_mais_suspeitos():
    p_base = np.array([0.9, 0.1, 0.5, 0.2])
    p_emp = np.array([0.0, 0.8, 0.1, 0.3])
    peso = np.ones(4)
    final, fracao = hib.cascata(p_base, p_emp, peso, 0.25)
    assert fracao == 0.25 and final[0] == 1.0 and (final[1:] == p_base[1:]).all()
    tudo, fracao = hib.cascata(p_base, p_emp, peso, 1.0)
    assert fracao == 1.0 and (np.argsort(tudo) == np.argsort(p_emp)).all()


def test_sortear_no_pool():
    y = np.array([1, 0, 1, 0, 0, 1])
    sel = hib.sortear(y, k=2, seed=0)
    assert y[sel].sum() == 2 and (y[sel] == 0).sum() == 3
    assert hib.sortear(y, k=None, seed=0).tolist() == list(range(6))


def _responder(req):
    corpo = json.loads(req.content)
    estado = corpo["state"]
    suspeito = "golpista" in json.dumps(estado) or estado.get("dominio_email_destinatario") == "anonymous.com" \
        or "pix" in str(estado.get("mensagem_cliente", "")).lower() and "urgente" in str(estado.get("mensagem_cliente"))
    prob = 0.8 if suspeito else 0.2
    respostas = {
        "fraude": {"type": "noul", "noul": prob},
        "acao": {"type": "choice", "choice": "aprovar", "confidence": 0.7,
                 "probabilities": {"aprovar": 1 - prob, "pedir_2fa": prob / 2, "fila_analista": 0.0,
                                   "bloquear": prob / 2}},
    }
    if "padrao" in corpo["questions"]:
        respostas["padrao"] = {"type": "choice", "choice": "nenhum", "confidence": 0.6,
                               "probabilities": {p: 0.2 for p in hib.PADROES}}
    return httpx2.Response(200, json={"model": "jev-mock", "usage": {"input_tokens": 500, "output_tokens": 0},
                                      "answers": respostas})


@pytest.fixture
def jev_simulado(monkeypatch, tmp_path):
    monkeypatch.setattr(jev_fraude, "AsyncTypeSafeClient",
                        lambda: AsyncTypeSafeClient(api_key="falsa", transport=httpx2.MockTransport(_responder)))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _conferir(res, casc, bases):
    esperados = {"Jev (sem treino)"} | {f"{b}{s}" for b in bases for s in ["", " + Jev (média)", " + Jev (empilhado)"]}
    assert set(res.modelo) == esperados
    # com pesos, um resultado perfeito pode sair 1.0000000000000002 por arredondamento
    assert res.pr_auc.between(0, 1 + 1e-9).all() and res.roc_auc.between(0, 1 + 1e-9).all()
    um = casc[casc.fracao_alvo == 1.0]
    assert (um.fracao_ao_jev == 1.0).all()
    assert casc.fracao_ao_jev.le(casc.fracao_alvo + 1e-9).all()


def test_rodar_cenario_texto(jev_simulado):
    caminho = jev_simulado / "texto.csv"
    gerar_com_texto(n=3000, taxa_fraude=0.03, taxa_golpe=0.03, seed=5).to_csv(caminho, index=False)
    c = hib.cenario_texto(caminho, legitimas_pool=300, seed=0)
    assert not set(c.pool) & set(c.aval)  # treino e avaliação nunca se misturam
    assert not c.subconjuntos["golpe_inedito"][c.y[c.aval] == 0].any()
    res, casc = hib.rodar(c, [10, None], repeticoes=1, concorrencia=4)
    _conferir(res, casc, ["XGB tabular", "XGB tabular+texto"])
    assert {"pr_auc_golpe", "pr_auc_golpe_inedito"} <= set(res.columns)
    # o cache foi usado: uma segunda rodada não chama a API
    monkey_bloqueio = AsyncTypeSafeClient(api_key="falsa", transport=httpx2.MockTransport(
        lambda r: (_ for _ in ()).throw(AssertionError("chamou a API"))))
    jev_fraude.AsyncTypeSafeClient = lambda: monkey_bloqueio
    hib.rodar(c, [None], repeticoes=1, concorrencia=4)


def test_rodar_cenario_ieee(jev_simulado):
    pasta = jev_simulado / "ieee"
    _ieee_falso(pasta, n=4000)
    c = hib.cenario_ieee(pasta, fraudes_pool=60, legitimas_pool=400, seed=0)
    assert c.pool.max() < c.aval.min()  # pool vem do período de treino, antes do teste
    res, casc = hib.rodar(c, [20, None], repeticoes=1, concorrencia=4)
    _conferir(res, casc, ["XGB completo", "XGB legível"])
