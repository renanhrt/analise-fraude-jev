"""Experimento 3: fraudes REAIS (IEEE-CIS, Vesta). O Jev funciona fora dos dados sintéticos?

Dados: competição "IEEE-CIS Fraud Detection" do Kaggle (590 mil compras online reais,
~3,5% de fraude). Baixe e coloque `train_transaction.csv` e `train_identity.csv` em
`dados/ieee/`. Grande parte das colunas é anônima (C*, D*, M*, V*, id_*), mas algumas
têm significado: valor, bandeira, tipo de cartão, domínio do e-mail, dispositivo...

Modelos:
  - XGB completo:  todas as colunas (menos V1-V339, a não ser com --colunas-v)
  - XGB legível:   só as colunas com significado, as mesmas que o Jev recebe
  - Jev:           sem treino, recebe as colunas legíveis com nomes descritivos
  - Híbridos:      média dos rankings de cada XGB com o Jev

Cuidados para a comparação ser honesta:
  - divisão temporal: treina nos primeiros 80% do tempo e testa nos 20% finais
  - o histórico do cartão usa só compras anteriores, nunca rótulos
  - a amostra avaliada tem mais fraude que a realidade, então as métricas são
    recalculadas com pesos para a proporção real do período de teste
  - as instruções do Jev só explicam os campos; não descrevem padrões tirados dos dados
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from typesafe_sdk import Noul
from xgboost import XGBClassifier

from jev_fraude import PERGUNTAS, analisar
from metricas import recall_com_precisao

VERIFICACOES = ["M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9"]

# nome descritivo (o que o Jev e o "XGB legível" veem) -> coluna calculada em preparar()
LEGIVEIS = {
    "valor_usd": "TransactionAmt",
    "hora_do_dia": "hora",
    "codigo_produto": "ProductCD",
    "bandeira_cartao": "card4",
    "tipo_cartao": "card6",
    "dominio_email_comprador": "P_emaildomain",
    "dominio_email_destinatario": "R_emaildomain",
    "distancia_endereco": "dist1",
    "tipo_dispositivo": "DeviceType",
    "dispositivo": "DeviceInfo",
    "sistema_operacional": "id_30",
    "navegador": "id_31",
    "dias_desde_inicio_cartao": "D1",
    "compras_anteriores_do_cartao": "compras_anteriores",
    "valor_medio_anterior_do_cartao": "valor_medio_anterior",
    "razao_valor_sobre_media": "razao_valor_media",
    "minutos_desde_compra_anterior_do_cartao": "minutos_desde_anterior",
    "verificacoes_que_conferem": "verificacoes_ok",
    "verificacoes_que_nao_conferem": "verificacoes_falha",
}
CATEGORICAS_LEGIVEIS = ["codigo_produto", "bandeira_cartao", "tipo_cartao", "dominio_email_comprador",
                        "dominio_email_destinatario", "tipo_dispositivo", "dispositivo",
                        "sistema_operacional", "navegador"]

PERGUNTAS_IEEE = {
    "fraude": Noul(
        instructions=(
            "Você é um analista de prevenção a fraudes de um e-commerce. Avalie se esta compra online com "
            "cartão é fraudulenta. Campos: valor_usd (valor em dólares), hora_do_dia (0-23, fuso aproximado), "
            "codigo_produto (categoria de produto anonimizada), bandeira e tipo do cartão, domínios de e-mail "
            "de quem compra e de quem recebe, distancia_endereco (distância entre endereços do cadastro, "
            "anonimizada), dados do dispositivo, dias_desde_inicio_cartao, e o histórico deste mesmo cartão "
            "neste lojista: compras anteriores, valor médio anterior, razão entre o valor atual e a média, e "
            "minutos desde a compra anterior. verificacoes_que_conferem / _que_nao_conferem contam checagens "
            "do tipo 'nome confere com o endereço do cartão'. Campos null não foram coletados."
        ),
        criteria={
            "true": "A compra foi feita por um fraudador (cartão roubado, conta tomada, identidade falsa).",
            "false": "A compra é legítima, feita pelo dono do cartão.",
        },
    ),
    "acao": PERGUNTAS["acao"],
}


def carregar(pasta: Path, colunas_v: bool) -> pd.DataFrame:
    arq_tx, arq_id = pasta / "train_transaction.csv", pasta / "train_identity.csv"
    for arq in (arq_tx, arq_id):
        if not arq.exists():
            sys.exit(f"Arquivo não encontrado: {arq}. Baixe o IEEE-CIS no Kaggle e extraia em {pasta}.")
    cabecalho = pd.read_csv(arq_tx, nrows=0).columns
    usar = [c for c in cabecalho if colunas_v or not (c.startswith("V") and c[1:].isdigit())]
    texto = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", *[f"M{i}" for i in range(1, 10)]}
    tipos = {c: ("string" if c in texto else "float32") for c in usar if c not in ("TransactionID", "isFraud")}
    tx = pd.read_csv(arq_tx, usecols=usar, dtype=tipos)
    ident = pd.read_csv(arq_id)
    ident = ident.astype({c: "float32" for c in ident.select_dtypes("float64").columns})
    return tx.merge(ident, on="TransactionID", how="left")


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena no tempo e cria as colunas de histórico do cartão (só com o passado)."""
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    df["hora"] = ((df["TransactionDT"] // 3600) % 24).astype("float32")
    # "cartão" = combinação de campos do cartão e endereço de cobrança (o ID real não é divulgado)
    g = df.groupby(["card1", "card2", "card3", "card5", "addr1"], sort=False, dropna=False)
    df["compras_anteriores"] = g.cumcount().astype("float32")
    soma_anterior = g["TransactionAmt"].cumsum() - df["TransactionAmt"]
    df["valor_medio_anterior"] = (soma_anterior / df["compras_anteriores"].replace(0, np.nan)).astype("float32")
    df["razao_valor_media"] = (df["TransactionAmt"] / df["valor_medio_anterior"]).astype("float32")
    df["minutos_desde_anterior"] = (g["TransactionDT"].diff() / 60).astype("float32")
    m = df[VERIFICACOES]
    df["verificacoes_ok"] = (m == "T").sum(axis=1).astype("float32")
    df["verificacoes_falha"] = (m == "F").sum(axis=1).astype("float32")
    return df


def matrizes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(XGB completo, XGB legível) com texto convertido em categoria para o XGBoost."""
    completo = df.drop(columns=["TransactionID", "isFraud", "TransactionDT"])
    for c in completo.columns:
        if not pd.api.types.is_numeric_dtype(completo[c]):
            completo[c] = completo[c].astype("category")
    legivel = pd.DataFrame({nome: df[col] for nome, col in LEGIVEIS.items()})
    for c in CATEGORICAS_LEGIVEIS:
        legivel[c] = legivel[c].astype("category")
    return completo, legivel


def registros_jev(df: pd.DataFrame) -> list[dict]:
    estado = pd.DataFrame({nome: df[col] for nome, col in LEGIVEIS.items()})
    num = estado.select_dtypes("number").columns
    estado[num] = estado[num].astype("float64").round(2)
    estado = estado.astype(object).where(estado.notna(), None)
    estado.insert(0, "transacao_id", "I" + df["TransactionID"].astype(str).to_numpy())
    return estado.to_dict("records")


def amostra_teste(y: np.ndarray, teste: np.ndarray, n_fraudes: int, n_legitimas: int,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Amostra enriquecida do teste e os pesos que a levam de volta à proporção real de fraude."""
    n_f, n_l = int(y[teste].sum()), int((y[teste] == 0).sum())
    rng = np.random.default_rng(seed)
    aval = np.sort(np.concatenate([
        rng.choice(teste[y[teste] == 1], size=min(n_fraudes, n_f), replace=False),
        rng.choice(teste[y[teste] == 0], size=min(n_legitimas, n_l), replace=False),
    ]))
    y_av = y[aval]
    peso = np.where(y_av == 1, n_f / (y_av == 1).sum(), n_l / (y_av == 0).sum())
    return aval, peso


def sortear_treino(y: np.ndarray, k: int | None, legitimas: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fraudes, legit = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if k is not None and k < len(fraudes):
        fraudes = rng.choice(fraudes, size=k, replace=False)
    if legitimas < len(legit):
        legit = rng.choice(legit, size=legitimas, replace=False)
    return np.sort(np.concatenate([fraudes, legit]))


def treinar_e_prever(x_tr: pd.DataFrame, y_tr: np.ndarray, x_av: pd.DataFrame, seed: int) -> np.ndarray:
    peso = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    modelo = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.6, scale_pos_weight=peso, tree_method="hist",
                           enable_categorical=True, max_cat_to_onehot=1, eval_metric="aucpr",
                           random_state=seed, n_jobs=-1)
    modelo.fit(x_tr, y_tr)
    return modelo.predict_proba(x_av)[:, 1]


def resumir(y: np.ndarray, prob: np.ndarray, peso: np.ndarray) -> dict[str, float]:
    """Métricas na proporção real de fraude (amostra reponderada)."""
    return {
        "pr_auc": average_precision_score(y, prob, sample_weight=peso),
        "roc_auc": roc_auc_score(y, prob, sample_weight=peso),
        "recall_p50": recall_com_precisao(y, prob, 0.5, peso),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pasta", type=Path, default=Path("dados/ieee"))
    ap.add_argument("--colunas-v", action="store_true", help="inclui V1-V339 no XGB completo (usa bem mais RAM)")
    ap.add_argument("--fraudes-amostra", type=int, default=400, help="fraudes do teste enviadas ao Jev")
    ap.add_argument("--legitimas-amostra", type=int, default=1100, help="legítimas do teste enviadas ao Jev")
    ap.add_argument("--legitimas-treino", type=int, default=150_000, help="legítimas sorteadas para treinar")
    ap.add_argument("--orcamentos", default="100,1000,todas", help="fraudes rotuladas no treino do XGBoost")
    ap.add_argument("--repeticoes", type=int, default=2)
    ap.add_argument("--cache", type=Path, default=Path("dados/cache_jev_ieee.jsonl"))
    ap.add_argument("--concorrencia", type=int, default=8)
    ap.add_argument("--sem-jev", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("Carregando dados...")
    df = preparar(carregar(args.pasta, args.colunas_v))
    completo, legivel = matrizes(df)
    y = df["isFraud"].to_numpy()
    corte = int(len(df) * 0.8)  # divisão temporal
    treino, teste = np.arange(corte), np.arange(corte, len(df))
    n_fraude_teste = int(y[teste].sum())
    print(f"{len(df)} transações | treino: {len(treino)} ({int(y[treino].sum())} fraudes) | "
          f"teste: {len(teste)} ({n_fraude_teste} fraudes, {n_fraude_teste / len(teste):.2%})")

    aval, peso = amostra_teste(y, teste, args.fraudes_amostra, args.legitimas_amostra, args.seed)
    y_av = y[aval]
    print(f"Amostra avaliada: {len(aval)} ({int(y_av.sum())} fraudes); métricas reponderadas para a proporção real\n")

    orcamentos = [None if o == "todas" else int(o) for o in args.orcamentos.split(",")]
    linhas, probs_xgb = [], []
    for k in orcamentos:
        for rep in range(args.repeticoes if k is not None else 1):
            idx = treino[sortear_treino(y[treino], k, args.legitimas_treino, seed=rep)]
            for nome, x in [("XGB completo", completo), ("XGB legível", legivel)]:
                prob = treinar_e_prever(x.iloc[idx], y[idx], x.iloc[aval], seed=rep)
                probs_xgb.append((nome, k, rep, prob))
                linhas.append({"modelo": nome, "fraudes_rotuladas": k, "rep": rep, **resumir(y_av, prob, peso)})
                print(f"  {nome:13s} | {k or 'todas'} fraudes | rep {rep} | PR-AUC {linhas[-1]['pr_auc']:.3f}")

    if not args.sem_jev:
        load_dotenv()
        if not os.environ.get("TYPESAFE_API_KEY", "").strip():
            sys.exit("Defina TYPESAFE_API_KEY no .env (ou use --sem-jev).")
        registros = registros_jev(df.iloc[aval])
        resultados = asyncio.run(analisar(registros, args.cache, args.concorrencia, perguntas=PERGUNTAS_IEEE))
        ids = [r["transacao_id"] for r in registros]
        if missing := [i for i in ids if i not in resultados]:
            sys.exit(f"{len(missing)} transações sem resposta do Jev; rode de novo para completar o cache.")
        jev = pd.DataFrame([resultados[i] for i in ids])
        prob_jev = jev["prob_jev"].to_numpy()
        for k in orcamentos:
            linhas.append({"modelo": "Jev (sem treino)", "fraudes_rotuladas": k, "rep": 0,
                           **resumir(y_av, prob_jev, peso)})
        for nome, k, rep, prob in probs_xgb:
            hib = (rankdata(prob) + rankdata(prob_jev)) / (2 * len(prob))
            linhas.append({"modelo": f"Híbrido ({nome} + Jev)", "fraudes_rotuladas": k, "rep": rep,
                           **resumir(y_av, hib, peso)})

        acao = pd.crosstab(jev["acao_jev"].to_numpy(), np.where(y_av == 1, "fraude", "legítima"),
                           rownames=["ação"], colnames=["real"])
        print(f"\nAção sugerida pelo Jev x rótulo real (amostra, sem pesos):\n{acao.to_string()}")
        print(f"\nLatência: mediana {jev.latencia_ms.median():.0f} ms | p95 {jev.latencia_ms.quantile(.95):.0f} ms | "
              f"{jev.tokens_entrada.mean():.0f} tokens por transação | modelo {jev.modelo.iloc[0]}")

    res = pd.DataFrame(linhas)
    res["fraudes_rotuladas"] = res["fraudes_rotuladas"].fillna(int(y[treino].sum())).astype(int)
    metricas = ["pr_auc", "roc_auc", "recall_p50"]
    print("\n=== Resultado na proporção real de fraude (média entre repetições) ===")
    print(res.groupby(["fraudes_rotuladas", "modelo"])[metricas].agg(["mean", "std"]).round(3).to_string())
    print(f"\nReferência: um modelo aleatório teria PR-AUC ~{n_fraude_teste / len(teste):.3f}")

    saida = Path("dados/experimento_ieee.csv")
    saida.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(saida, index=False)
    print(f"Resultados salvos em {saida}")


if __name__ == "__main__":
    main()
