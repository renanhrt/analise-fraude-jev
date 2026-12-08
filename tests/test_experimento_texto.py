"""Testes do experimento 2 (texto + poucos rótulos). Não chamam a API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from experimento_texto import GOLPE, resumir, sortear_treino
from gerar_dados_texto import GOLPE_HISTORIAS, LEGITIMAS, gerar_com_texto
from jev_fraude import OCULTAS, PERGUNTAS_TEXTO, montar_estado


@pytest.fixture(scope="module")
def dados():
    return gerar_com_texto(n=4000, taxa_fraude=0.02, taxa_golpe=0.02, seed=3)


def test_golpes_tem_roteiro_e_mensagem(dados):
    golpes = dados[dados.padrao_fraude == GOLPE]
    assert len(golpes) == 80 and (golpes.fraude == 1).all()
    assert golpes.historia_golpe.between(0, len(GOLPE_HISTORIAS) - 1).all()
    assert (dados.loc[dados.padrao_fraude != GOLPE, "historia_golpe"] == -1).all()
    conta_golpe = golpes.apply(lambda g: g.mensagem_cliente.lower().startswith(
        GOLPE_HISTORIAS[g.historia_golpe].lower()), axis=1)
    assert 0.15 < conta_golpe.mean() < 0.45  # ~30% das vítimas contam a história
    # golpe parece normal fora do texto: aparelho conhecido e sem senha errada
    assert not golpes.dispositivo_novo.any() and (golpes.senha_errada_24h == 0).all()


def test_mensagens_de_golpe_nao_sao_cortadas():
    # Regressão: um array de texto do numpy tem tamanho fixo e cortava as mensagens longas.
    df = gerar_com_texto(n=3000, taxa_fraude=0.01, taxa_golpe=0.05, seed=11, golpes_com_mensagem=1.0)
    golpes = df[df.padrao_fraude == GOLPE]
    for _, g in golpes.iterrows():
        assert g.mensagem_cliente.lower().startswith(GOLPE_HISTORIAS[g.historia_golpe].lower() + ".")
    assert golpes.mensagem_cliente.str.len().max() > max(map(len, LEGITIMAS))
    assert golpes.mensagem_cliente.nunique() > 100


def test_ids_nao_colidem_com_experimento_1(dados):
    assert dados.transacao_id.str.startswith("X").all()


def test_estado_esconde_roteiro_e_trata_celula_vazia(dados):
    linha = dados.iloc[0].to_dict() | {"mensagem_cliente": float("nan")}
    estado = montar_estado(linha)
    assert not OCULTAS & estado.keys()
    assert estado["mensagem_cliente"] == ""


def test_perguntas_de_texto_incluem_golpe():
    assert GOLPE in PERGUNTAS_TEXTO["padrao"].criteria
    assert set(PERGUNTAS_TEXTO) == {"fraude", "padrao", "acao"}


def test_sortear_treino_respeita_orcamento(dados):
    idx = sortear_treino(dados, k=5, seed=0)
    sub = dados.loc[idx]
    assert sub.fraude.sum() == 5
    assert (sub.fraude == 0).sum() == (dados.fraude == 0).sum()
    assert sortear_treino(dados, k=None, seed=0).size == len(dados)


def test_resumir_separa_golpes_ineditos():
    y = np.array([0, 0, 0, 1, 1])
    padrao = np.array(["nenhum"] * 3 + [GOLPE, "conta_tomada"])
    inedito = np.array([False, False, False, True, False])
    m = resumir(y, np.array([0.1, 0.2, 0.3, 0.9, 0.25]), padrao, inedito)
    assert m["pr_auc_golpe"] == 1.0 and m["pr_auc_golpe_inedito"] == 1.0 and m["pr_auc"] < 1.0
    assert np.isnan(resumir(y, np.array([0.1, 0.2, 0.3, 0.9, 0.8]), padrao, inedito & False)["pr_auc_golpe_inedito"])


def test_ruido_de_tipo_pandas(dados):
    # O CSV relido pelo pandas vira NaN nas mensagens vazias; montar_estado precisa aguentar.
    relido = pd.read_csv(pd.io.common.StringIO(dados.head(20).to_csv(index=False)))
    for linha in relido.to_dict("records"):
        assert isinstance(montar_estado(linha)["mensagem_cliente"], str)
