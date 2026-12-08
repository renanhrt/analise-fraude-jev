"""Testes do experimento 3 com dados falsos no mesmo formato do IEEE-CIS. Não chamam a API."""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd
import pytest

import experimento_ieee as exp


def _ieee_falso(pasta, n=3000, seed=0):
    """Escreve train_transaction.csv e train_identity.csv com o esquema do IEEE-CIS."""
    rng = np.random.default_rng(seed)
    fraude = (rng.random(n) < 0.08).astype(int)
    tx = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n),
        "isFraud": fraude,
        "TransactionDT": rng.permutation(np.arange(86_400, 86_400 + n * 600, 600)),
        "TransactionAmt": np.round(rng.lognormal(4, 1, n) * (1 + 2 * fraude), 2),
        "ProductCD": rng.choice(list("WCRHS"), n),
        "card1": rng.integers(1000, 1100, n), "card2": rng.choice([111.0, np.nan], n), "card3": 150.0,
        "card4": rng.choice(["visa", "mastercard", None], n), "card5": 226.0,
        "card6": rng.choice(["debit", "credit"], n),
        "addr1": rng.choice([315.0, 325.0], n), "addr2": 87.0,
        "dist1": rng.choice([0.0, 12.0, np.nan], n), "dist2": np.nan,
        "P_emaildomain": rng.choice(["gmail.com", "anonymous.com", None], n),
        "R_emaildomain": np.where(fraude == 1, "anonymous.com", None),
        "C1": rng.integers(1, 5, n), "D1": rng.choice([0.0, 30.0, np.nan], n),
        **{f"M{i}": rng.choice(["T", "F", None], n) for i in range(1, 10)},
        "V1": 1.0, "V2": 0.0, "V3": 1.0,
    })
    ident = tx[["TransactionID"]].sample(frac=0.3, random_state=seed).assign(
        id_01=-5.0, id_30=rng.choice(["Windows 10", "iOS 11.1.2"], int(n * 0.3)),
        id_31="chrome 63.0", DeviceType=rng.choice(["desktop", "mobile"], int(n * 0.3)), DeviceInfo="Windows")
    pasta.mkdir(parents=True, exist_ok=True)
    tx.to_csv(pasta / "train_transaction.csv", index=False)
    ident.to_csv(pasta / "train_identity.csv", index=False)
    return tx


@pytest.fixture(scope="module")
def pasta(tmp_path_factory):
    p = tmp_path_factory.mktemp("ieee")
    _ieee_falso(p)
    return p


def test_carregar_tira_colunas_v_por_padrao(pasta):
    sem_v, com_v = exp.carregar(pasta, colunas_v=False), exp.carregar(pasta, colunas_v=True)
    assert not any(c.startswith("V") and c[1:].isdigit() for c in sem_v.columns)
    assert {"V1", "V2", "V3"} <= set(com_v.columns)
    assert "DeviceType" in sem_v.columns and len(sem_v) == 3000


def test_historico_do_cartao_usa_so_o_passado():
    df = pd.DataFrame({
        "TransactionID": [3, 1, 2], "isFraud": [0, 0, 1], "TransactionDT": [7200.0, 0.0, 3600.0],
        "TransactionAmt": [30.0, 10.0, 20.0], "card1": 1.0, "card2": np.nan, "card3": 1.0, "card5": 1.0,
        "addr1": 1.0, **{m: "T" for m in exp.VERIFICACOES},
    })
    out = exp.preparar(df)
    assert out.TransactionID.tolist() == [1, 2, 3]  # ordenado no tempo
    assert out.compras_anteriores.tolist() == [0, 1, 2]
    assert math.isnan(out.valor_medio_anterior[0])
    assert out.valor_medio_anterior[1:].tolist() == [10.0, 15.0]
    assert out.minutos_desde_anterior[1:].tolist() == [60.0, 60.0]
    assert out.razao_valor_media[2] == 2.0
    assert out.verificacoes_ok.tolist() == [8, 8, 8]


def test_registros_do_jev_sem_rotulo_e_sem_nan(pasta):
    df = exp.preparar(exp.carregar(pasta, colunas_v=False))
    regs = exp.registros_jev(df.head(50))
    assert all(r["transacao_id"].startswith("I") for r in regs)
    assert set(regs[0]) == {"transacao_id", *exp.LEGIVEIS}
    for r in regs:
        for v in r.values():
            assert v is None or isinstance(v, (str, int, float)) and not (isinstance(v, float) and math.isnan(v))


def test_sortear_treino():
    y = np.array([1] * 10 + [0] * 100)
    idx = exp.sortear_treino(y, k=3, legitimas=40, seed=0)
    assert y[idx].sum() == 3 and (y[idx] == 0).sum() == 40
    assert exp.sortear_treino(y, k=None, legitimas=10**6, seed=0).size == 110


def test_metricas_reponderadas():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.2, 0.3, 0.1])
    sem_peso = exp.resumir(y, prob, np.ones(4))
    real = exp.resumir(y, prob, np.array([1, 1, 50, 50]))  # muito mais legítimas na realidade
    assert real["pr_auc"] < sem_peso["pr_auc"]
    assert sem_peso["roc_auc"] == pytest.approx(real["roc_auc"])


def test_main_sem_jev(pasta, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["experimento_ieee.py", "--pasta", str(pasta), "--sem-jev",
                                      "--orcamentos", "20,todas", "--repeticoes", "1",
                                      "--fraudes-amostra", "30", "--legitimas-amostra", "100",
                                      "--legitimas-treino", "1000"])
    exp.main()
    res = pd.read_csv(tmp_path / "dados" / "experimento_ieee.csv")
    assert set(res.modelo) == {"XGB completo", "XGB legível"}
    assert res.pr_auc.between(0, 1 + 1e-9).all()  # tolera arredondamento das métricas com peso
    assert "proporção real" in capsys.readouterr().out


def test_main_com_jev_simulado(pasta, tmp_path, monkeypatch, capsys):
    import json

    import httpx2
    from typesafe_sdk import AsyncTypeSafeClient

    import jev_fraude

    def responder(req):
        corpo = json.loads(req.content)
        assert set(corpo["questions"]) == {"fraude", "acao"}
        assert "isFraud" not in corpo["state"] and "valor_usd" in corpo["state"]
        prob = 0.8 if corpo["state"]["dominio_email_destinatario"] == "anonymous.com" else 0.1
        return httpx2.Response(200, json={
            "model": "jev-mock", "usage": {"input_tokens": 400, "output_tokens": 0},
            "answers": {"fraude": {"type": "noul", "noul": prob},
                        "acao": {"type": "choice", "choice": "aprovar", "confidence": 0.9,
                                 "probabilities": {"aprovar": 0.9, "pedir_2fa": 0.05,
                                                   "fila_analista": 0.03, "bloquear": 0.02}}}})

    monkeypatch.setattr(jev_fraude, "AsyncTypeSafeClient",
                        lambda: AsyncTypeSafeClient(api_key="falsa", transport=httpx2.MockTransport(responder)))
    monkeypatch.setenv("TYPESAFE_API_KEY", "falsa")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["experimento_ieee.py", "--pasta", str(pasta), "--orcamentos", "todas",
                                      "--repeticoes", "1", "--fraudes-amostra", "30", "--legitimas-amostra", "100",
                                      "--legitimas-treino", "1000"])
    exp.main()
    res = pd.read_csv(tmp_path / "dados" / "experimento_ieee.csv")
    assert {"Jev (sem treino)", "Híbrido (XGB legível + Jev)", "Híbrido (XGB completo + Jev)"} <= set(res.modelo)
    # no dado falso, "anonymous.com" no destinatário marca todas as fraudes: o Jev simulado acerta tudo
    assert res.loc[res.modelo == "Jev (sem treino)", "pr_auc"].iloc[0] > 0.95
    assert "Latência" in capsys.readouterr().out
