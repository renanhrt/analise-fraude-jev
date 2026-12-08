"""Experimento 2: texto livre + poucos rótulos. XGBoost aprendendo do zero x Jev sem treino.

Pergunta: quantas fraudes rotuladas o XGBoost precisa para alcançar o Jev, que não
treina nada? E nos golpes de engenharia social, cujo sinal está no texto?

Golpistas inventam roteiros novos o tempo todo. Por isso alguns roteiros de golpe
(`--historias-ineditas`) são tirados do treino e só aparecem na avaliação: a métrica
`pr_auc_golpe_inedito` mede se o modelo reconhece um golpe que nunca viu.

Modelos (todos avaliados na mesma amostra do teste):
  - XGB tabular:       só as colunas numéricas/categóricas
  - XGB tabular+texto: + TF-IDF da mensagem do cliente
  - Jev:               sem treino, perguntas de jev_fraude.PERGUNTAS_TEXTO
  - Híbrido:           média dos rankings de XGB tabular+texto e Jev

O XGBoost é treinado com k fraudes rotuladas (k = orçamento) e todas as legítimas do
treino, que são baratas de rotular. Cada orçamento é repetido com sorteios diferentes.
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
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from jev_fraude import PERGUNTAS_TEXTO, analisar
from metricas import recall_com_precisao
from modelo_xgb import preparar

GOLPE = "golpe_engenharia_social"


METRICAS = ["pr_auc", "recall_p90", "pr_auc_golpe", "pr_auc_golpe_inedito"]


def resumir(y: np.ndarray, prob: np.ndarray, padrao: np.ndarray, inedito: np.ndarray) -> dict[str, float]:
    """Métricas sem limiar: geral, golpes x legítimas e golpes de roteiro inédito x legítimas."""
    golpe = (padrao == GOLPE) | (y == 0)
    novo = inedito | (y == 0)
    return {
        "pr_auc": average_precision_score(y, prob),
        "recall_p90": recall_com_precisao(y, prob, 0.9),
        "pr_auc_golpe": average_precision_score(y[golpe], prob[golpe]),
        "pr_auc_golpe_inedito": average_precision_score(y[novo], prob[novo]) if inedito.any() else np.nan,
    }


def sortear_treino(treino: pd.DataFrame, k: int | None, seed: int) -> pd.Index:
    """Índices de treino com k fraudes (None = todas) e todas as legítimas."""
    fraudes = treino.index[treino.fraude == 1]
    if k is not None and k < len(fraudes):
        fraudes = pd.Index(np.random.default_rng(seed).choice(fraudes, size=k, replace=False))
    return fraudes.append(treino.index[treino.fraude == 0])


def treinar_e_prever(x_tr, y_tr, x_av, seed: int) -> np.ndarray:
    peso = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    modelo = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
                           colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
                           random_state=seed, n_jobs=-1)
    modelo.fit(x_tr, y_tr)
    return modelo.predict_proba(x_av)[:, 1]


def rodar_xgb(df: pd.DataFrame, idx_treino: pd.Index, idx_aval: pd.Index, orcamentos: list[int | None],
              repeticoes: int) -> pd.DataFrame:
    tab = preparar(df).astype(float)
    textos = df["mensagem_cliente"].fillna("")
    y = df["fraude"].to_numpy()
    treino = df.loc[idx_treino]
    linhas = []
    for k in orcamentos:
        for rep in range(repeticoes if k is not None else 1):
            idx = sortear_treino(treino, k, seed=rep)
            tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(textos.loc[idx])
            x_tab_tr, x_tab_av = csr_matrix(tab.loc[idx].to_numpy()), csr_matrix(tab.loc[idx_aval].to_numpy())
            x_txt_tr = hstack([x_tab_tr, tfidf.transform(textos.loc[idx])]).tocsr()
            x_txt_av = hstack([x_tab_av, tfidf.transform(textos.loc[idx_aval])]).tocsr()
            y_tr = y[df.index.get_indexer(idx)]
            for nome, xtr, xav in [("XGB tabular", x_tab_tr, x_tab_av), ("XGB tabular+texto", x_txt_tr, x_txt_av)]:
                linhas.append({"modelo": nome, "fraudes_rotuladas": k, "rep": rep,
                               "prob": treinar_e_prever(xtr, y_tr, xav, seed=rep)})
    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", type=Path, default=Path("dados/transacoes_texto.csv"))
    ap.add_argument("--legitimas", type=int, default=400, help="legítimas do teste na amostra avaliada")
    ap.add_argument("--orcamentos", default="10,25,50,100,todas",
                    help="quantas fraudes rotuladas o XGBoost recebe ('todas' = todas do treino)")
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--historias-ineditas", default="6,7,8,9",
                    help="roteiros de golpe (índices de GOLPE_HISTORIAS) que ficam fora do treino")
    ap.add_argument("--cache", type=Path, default=Path("dados/cache_jev_texto.jsonl"))
    ap.add_argument("--concorrencia", type=int, default=8)
    ap.add_argument("--sem-jev", action="store_true", help="roda só o XGBoost (não usa a API)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    orcamentos = [None if o == "todas" else int(o) for o in args.orcamentos.split(",")]
    df = pd.read_csv(args.dados)
    df["mensagem_cliente"] = df["mensagem_cliente"].fillna("")
    idx_treino, idx_teste = train_test_split(df.index, test_size=0.3, stratify=df["fraude"], random_state=args.seed)
    ineditas = [int(h) for h in args.historias_ineditas.split(",") if h.strip()]
    eh_inedito = df["historia_golpe"].isin(ineditas)
    idx_treino = idx_treino[~eh_inedito.loc[idx_treino].to_numpy()]  # o treino nunca vê esses roteiros
    teste = df.loc[idx_teste]
    amostra = pd.concat([teste[teste.fraude == 1],
                         teste[teste.fraude == 0].sample(args.legitimas, random_state=args.seed)])
    idx_aval = amostra.index
    y = amostra["fraude"].to_numpy()
    padrao = amostra["padrao_fraude"].to_numpy()
    inedito = eh_inedito.loc[idx_aval].to_numpy()
    n_fraudes_treino = int(df.loc[idx_treino, "fraude"].sum())
    print(f"Treino: {len(idx_treino)} transações ({n_fraudes_treino} fraudes) | "
          f"Avaliação: {len(amostra)} ({int(y.sum())} fraudes, {int((padrao == GOLPE).sum())} golpes, "
          f"{int(inedito.sum())} de roteiro inédito)\n")

    print("Treinando XGBoost com cada orçamento de rótulos...")
    xgb = rodar_xgb(df, idx_treino, idx_aval, orcamentos, args.repeticoes)

    linhas = [{**r, **resumir(y, r["prob"], padrao, inedito)} for r in xgb.to_dict("records")]

    if not args.sem_jev:
        load_dotenv()
        if not os.environ.get("TYPESAFE_API_KEY", "").strip():
            sys.exit("Defina TYPESAFE_API_KEY no .env (ou use --sem-jev).")
        resultados = asyncio.run(analisar(amostra.to_dict("records"), args.cache, args.concorrencia,
                                          perguntas=PERGUNTAS_TEXTO))
        jev = pd.DataFrame(resultados.values()).set_index("transacao_id")
        faltando = set(amostra.transacao_id) - set(jev.index)
        if faltando:
            sys.exit(f"{len(faltando)} transações sem resposta do Jev; rode de novo para completar o cache.")
        jev = jev.loc[amostra.transacao_id]
        prob_jev = jev["prob_jev"].to_numpy()
        for k in orcamentos:
            linhas.append({"modelo": "Jev (sem treino)", "fraudes_rotuladas": k, "rep": 0,
                           **resumir(y, prob_jev, padrao, inedito)})
        for r in xgb[xgb.modelo == "XGB tabular+texto"].to_dict("records"):
            hib = (rankdata(r["prob"]) + rankdata(prob_jev)) / (2 * len(prob_jev))
            linhas.append({"modelo": "Híbrido (XGB+texto + Jev)", "fraudes_rotuladas": r["fraudes_rotuladas"],
                           "rep": r["rep"], **resumir(y, hib, padrao, inedito)})

        fr = amostra.assign(padrao_jev=jev["padrao_jev"].to_numpy(), acao_jev=jev["acao_jev"].to_numpy())
        fr = fr[fr.fraude == 1]
        print(f"\nJev acertou o padrão em {(fr.padrao_jev == fr.padrao_fraude).mean():.1%} das fraudes")
        print(pd.crosstab(fr.padrao_fraude, fr.padrao_jev, rownames=["real"], colnames=["jev"]).to_string())
        print("\nAção sugerida pelo Jev x rótulo real:")
        rotulo = amostra["padrao_fraude"].where(amostra.fraude == 1, "legítima").to_numpy()
        print(pd.crosstab(jev["acao_jev"].to_numpy(), rotulo, rownames=["ação"], colnames=["real"]).to_string())
        print(f"\nLatência: mediana {jev.latencia_ms.median():.0f} ms | p95 {jev.latencia_ms.quantile(.95):.0f} ms | "
              f"{jev.tokens_entrada.mean():.0f} tokens por transação | modelo {jev.modelo.iloc[0]}")

    res = pd.DataFrame(linhas).drop(columns="prob", errors="ignore")
    res["fraudes_rotuladas"] = res["fraudes_rotuladas"].fillna(n_fraudes_treino).astype(int)
    tabela = (res.groupby(["fraudes_rotuladas", "modelo"])[METRICAS]
              .agg(["mean", "std"]).round(3))
    print("\n=== Resultado (média e desvio entre repetições) ===")
    print(tabela.to_string())

    saida = Path("dados/experimento_texto.csv")
    res.to_csv(saida, index=False)
    md = res.groupby(["fraudes_rotuladas", "modelo"])[METRICAS].mean().round(3)
    md = md.reset_index()
    linhas_md = ["| " + " | ".join(md.columns) + " |", "|" + "---|" * len(md.columns)]
    linhas_md += ["| " + " | ".join(str(v) for v in linha) + " |" for linha in md.itertuples(index=False)]
    saida.with_suffix(".md").write_text("\n".join(linhas_md) + "\n", encoding="utf-8")
    print(f"\nResultados salvos em {saida} e {saida.with_suffix('.md')}")


if __name__ == "__main__":
    main()
