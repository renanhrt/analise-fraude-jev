"""Experimento 4: qual é o jeito certo de combinar XGBoost e Jev?

Compara três formas de híbrido, nos dados com texto (experimento 2) e nas fraudes
reais do IEEE-CIS (experimento 3):

  - média:      média dos rankings do XGBoost e do Jev (o híbrido dos experimentos 2 e 3)
  - empilhado:  as respostas do Jev (probabilidade de fraude, ação e padrão) viram colunas
                do XGBoost, que aprende com os rótulos quanto confiar nelas
  - cascata:    o XGBoost dá a nota de tudo; só a fração mais suspeita do tráfego vai para
                o Jev e passa a usar o modelo empilhado

Para comparar de forma justa, o XGBoost com e sem as colunas do Jev treina exatamente
nas mesmas transações (um "pool" de treino anotado pelo Jev), com os mesmos rótulos.
As amostras de avaliação são as mesmas dos experimentos 2 e 3, então as respostas do
Jev para elas vêm do cache. As métricas são reponderadas para a proporção real de fraude.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import experimento_ieee as ieee
from jev_fraude import PERGUNTAS_TEXTO, analisar
from metricas import recall_com_precisao
from modelo_xgb import preparar as preparar_tabular

ACOES = ["aprovar", "pedir_2fa", "fila_analista", "bloquear"]
PADROES = ["teste_de_cartao", "cartao_clonado", "conta_tomada", "nenhum", "golpe_engenharia_social"]
GOLPE = "golpe_engenharia_social"
FRACOES_CASCATA = [0.02, 0.05, 0.10, 0.25, 1.0]


@dataclass
class Cenario:
    nome: str
    y: np.ndarray                         # rótulos de todas as transações
    pool: np.ndarray                      # transações de treino anotadas pelo Jev
    aval: np.ndarray                      # transações avaliadas
    peso: np.ndarray                      # pesos da avaliação (proporção real)
    registros: Callable[[np.ndarray], list[dict]]
    perguntas: dict
    cache: Path
    bases: dict[str, Callable[[np.ndarray], tuple]]  # nome -> f(idx_treino) -> (x_treino, x_aval)
    principal: str                        # base usada na cascata
    subconjuntos: dict[str, np.ndarray] = field(default_factory=dict)  # máscaras extras na avaliação


def colunas_jev(itens: list[dict]) -> pd.DataFrame:
    """Respostas do Jev viram colunas numéricas para o XGBoost."""
    linhas = []
    for it in itens:
        linha = {"jev_prob_fraude": it["prob_jev"]}
        probs = it.get("acao_probs") or {}
        linha |= {f"jev_acao_{a}": probs.get(a, np.nan) for a in ACOES}
        if "padrao_jev" in it:
            linha |= {f"jev_padrao_{p}": float(it["padrao_jev"] == p) for p in PADROES}
        linhas.append(linha)
    return pd.DataFrame(linhas)


def anexar(x, jev: pd.DataFrame):
    """Acrescenta as colunas do Jev a uma matriz (DataFrame ou esparsa)."""
    if isinstance(x, pd.DataFrame):
        return pd.concat([x.reset_index(drop=True), jev.reset_index(drop=True)], axis=1)
    return hstack([x, csr_matrix(jev.to_numpy(dtype=float))]).tocsr()


def cascata(p_base: np.ndarray, p_emp: np.ndarray, peso: np.ndarray, fracao: float) -> tuple[np.ndarray, float]:
    """A fração mais suspeita do tráfego (pelo XGBoost) usa o modelo empilhado; o resto fica com o XGBoost."""
    ordem = np.argsort(-p_base, kind="stable")
    acumulado = np.cumsum(peso[ordem]) / peso.sum()
    zona = np.zeros(len(p_base), dtype=bool)
    zona[ordem[acumulado <= fracao + 1e-9]] = True
    final = np.where(zona, 1.0 + p_emp, p_base)  # quem foi ao Jev fica acima de quem não foi
    return final, float(peso[zona].sum() / peso.sum())


def avaliar(c: Cenario, prob: np.ndarray) -> dict[str, float]:
    y, w = c.y[c.aval], c.peso
    m = {"pr_auc": average_precision_score(y, prob, sample_weight=w),
         "roc_auc": roc_auc_score(y, prob, sample_weight=w),
         "recall_p50": recall_com_precisao(y, prob, 0.5, w)}
    for nome, mascara in c.subconjuntos.items():
        sub = mascara | (y == 0)
        m[f"pr_auc_{nome}"] = average_precision_score(y[sub], prob[sub], sample_weight=w[sub])
    return m


def sortear(y_pool: np.ndarray, k: int | None, seed: int) -> np.ndarray:
    """Posições dentro do pool: k fraudes (None = todas) e todas as legítimas."""
    fraudes, legit = np.flatnonzero(y_pool == 1), np.flatnonzero(y_pool == 0)
    if k is not None and k < len(fraudes):
        fraudes = np.random.default_rng(seed).choice(fraudes, size=k, replace=False)
    return np.sort(np.concatenate([fraudes, legit]))


def cenario_texto(caminho: Path, legitimas_pool: int, seed: int) -> Cenario:
    df = pd.read_csv(caminho)
    df["mensagem_cliente"] = df["mensagem_cliente"].fillna("")
    y = df["fraude"].to_numpy()
    # mesma divisão e mesma amostra do experimento 2 (as respostas do Jev vêm do cache)
    idx_treino, idx_teste = train_test_split(df.index, test_size=0.3, stratify=df["fraude"], random_state=42)
    inedito = df["historia_golpe"].isin([6, 7, 8, 9]).to_numpy()
    treino = np.asarray(idx_treino)[~inedito[np.asarray(idx_treino)]]
    teste = df.loc[idx_teste]
    aval = pd.concat([teste[teste.fraude == 1], teste[teste.fraude == 0].sample(400, random_state=42)]).index
    aval = np.sort(aval.to_numpy())
    n_f, n_l = int(y[idx_teste].sum()), int((y[idx_teste] == 0).sum())
    peso = np.where(y[aval] == 1, n_f / (y[aval] == 1).sum(), n_l / (y[aval] == 0).sum())

    rng = np.random.default_rng(seed)
    legit = treino[y[treino] == 0]
    pool = np.sort(np.concatenate([treino[y[treino] == 1],
                                   rng.choice(legit, size=min(legitimas_pool, len(legit)), replace=False)]))
    tab = preparar_tabular(df).astype(float).to_numpy()
    textos = df["mensagem_cliente"]

    def xgb_tabular(idx):
        return csr_matrix(tab[idx]), csr_matrix(tab[aval])

    def xgb_texto(idx):
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(textos.iloc[idx])
        return (hstack([csr_matrix(tab[idx]), tfidf.transform(textos.iloc[idx])]).tocsr(),
                hstack([csr_matrix(tab[aval]), tfidf.transform(textos.iloc[aval])]).tocsr())

    padrao = df["padrao_fraude"].to_numpy()[aval]
    return Cenario(
        nome="texto", y=y, pool=pool, aval=aval, peso=peso,
        registros=lambda idx: df.iloc[idx].to_dict("records"),
        perguntas=PERGUNTAS_TEXTO, cache=Path("dados/cache_jev_texto.jsonl"),
        bases={"XGB tabular": xgb_tabular, "XGB tabular+texto": xgb_texto}, principal="XGB tabular+texto",
        subconjuntos={"golpe": padrao == GOLPE, "golpe_inedito": inedito[aval]},
    )


def cenario_ieee(pasta: Path, fraudes_pool: int, legitimas_pool: int, seed: int) -> Cenario:
    df = ieee.preparar(ieee.carregar(pasta, colunas_v=False))
    completo, legivel = ieee.matrizes(df)
    y = df["isFraud"].to_numpy()
    corte = int(len(df) * 0.8)
    treino, teste = np.arange(corte), np.arange(corte, len(df))
    aval, peso = ieee.amostra_teste(y, teste, 400, 1100, seed=42)  # mesma amostra do experimento 3
    rng = np.random.default_rng(seed)
    f, leg = treino[y[treino] == 1], treino[y[treino] == 0]
    pool = np.sort(np.concatenate([rng.choice(f, size=min(fraudes_pool, len(f)), replace=False),
                                   rng.choice(leg, size=min(legitimas_pool, len(leg)), replace=False)]))
    return Cenario(
        nome="ieee", y=y, pool=pool, aval=aval, peso=peso,
        registros=lambda idx: ieee.registros_jev(df.iloc[idx]),
        perguntas=ieee.PERGUNTAS_IEEE, cache=Path("dados/cache_jev_ieee.jsonl"),
        bases={"XGB completo": lambda idx: (completo.iloc[idx], completo.iloc[aval]),
               "XGB legível": lambda idx: (legivel.iloc[idx], legivel.iloc[aval])},
        principal="XGB completo",
    )


def rodar(c: Cenario, orcamentos: list[int | None], repeticoes: int, concorrencia: int):
    regs_pool, regs_aval = c.registros(c.pool), c.registros(c.aval)
    print(f"\n[{c.nome}] pool de treino: {len(c.pool)} ({int(c.y[c.pool].sum())} fraudes) | "
          f"avaliação: {len(c.aval)} ({int(c.y[c.aval].sum())} fraudes)")
    respostas = asyncio.run(analisar(regs_pool + regs_aval, c.cache, concorrencia, perguntas=c.perguntas))
    faltando = [r["transacao_id"] for r in regs_pool + regs_aval if r["transacao_id"] not in respostas]
    if faltando:
        sys.exit(f"{len(faltando)} transações sem resposta do Jev; rode de novo para completar o cache.")
    jev_pool = colunas_jev([respostas[r["transacao_id"]] for r in regs_pool])
    jev_aval = colunas_jev([respostas[r["transacao_id"]] for r in regs_aval])
    prob_jev = jev_aval["jev_prob_fraude"].to_numpy()

    y_pool = c.y[c.pool]
    linhas, casc = [], []
    for k in orcamentos:
        rotulos = int(y_pool.sum()) if k is None else min(k, int(y_pool.sum()))
        linhas.append({"cenario": c.nome, "modelo": "Jev (sem treino)", "fraudes_rotuladas": rotulos, "rep": 0,
                       **avaliar(c, prob_jev)})
        reps = 1 if rotulos == int(y_pool.sum()) else repeticoes
        for rep in range(reps):
            sel = sortear(y_pool, k, seed=rep)
            idx = c.pool[sel]
            for nome, montar in c.bases.items():
                x_tr, x_av = montar(idx)
                p_base = ieee.treinar_e_prever(x_tr, c.y[idx], x_av, seed=rep)
                p_emp = ieee.treinar_e_prever(anexar(x_tr, jev_pool.iloc[sel]), c.y[idx],
                                              anexar(x_av, jev_aval), seed=rep)
                p_media = (rankdata(p_base) + rankdata(prob_jev)) / (2 * len(p_base))
                for modelo, p in [(nome, p_base), (f"{nome} + Jev (média)", p_media),
                                  (f"{nome} + Jev (empilhado)", p_emp)]:
                    linhas.append({"cenario": c.nome, "modelo": modelo, "fraudes_rotuladas": rotulos, "rep": rep,
                                   **avaliar(c, p)})
                if nome == c.principal:
                    for fr in FRACOES_CASCATA:
                        final, real = cascata(p_base, p_emp, c.peso, fr)
                        casc.append({"cenario": c.nome, "fraudes_rotuladas": rotulos, "rep": rep,
                                     "fracao_alvo": fr, "fracao_ao_jev": real, **avaliar(c, final)})
            print(f"  {rotulos} fraudes rotuladas, rep {rep}: ok")
    return pd.DataFrame(linhas), pd.DataFrame(casc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cenarios", default="texto,ieee")
    ap.add_argument("--dados-texto", type=Path, default=Path("dados/transacoes_texto.csv"))
    ap.add_argument("--pasta-ieee", type=Path, default=Path("dados/ieee"))
    ap.add_argument("--orcamentos-texto", default="25,100,todas")
    ap.add_argument("--orcamentos-ieee", default="100,todas")
    ap.add_argument("--legitimas-pool-texto", type=int, default=3000)
    ap.add_argument("--fraudes-pool-ieee", type=int, default=1000)
    ap.add_argument("--legitimas-pool-ieee", type=int, default=4000)
    ap.add_argument("--repeticoes", type=int, default=3)
    ap.add_argument("--concorrencia", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    load_dotenv()
    if not os.environ.get("TYPESAFE_API_KEY", "").strip():
        sys.exit("Defina TYPESAFE_API_KEY no .env.")

    def orc(texto: str) -> list[int | None]:
        return [None if o == "todas" else int(o) for o in texto.split(",")]

    resultados, cascatas = [], []
    for nome in args.cenarios.split(","):
        if nome == "texto":
            c = cenario_texto(args.dados_texto, args.legitimas_pool_texto, args.seed)
            r, k = rodar(c, orc(args.orcamentos_texto), args.repeticoes, args.concorrencia)
        elif nome == "ieee":
            print("\nCarregando IEEE-CIS...")
            c = cenario_ieee(args.pasta_ieee, args.fraudes_pool_ieee, args.legitimas_pool_ieee, args.seed)
            r, k = rodar(c, orc(args.orcamentos_ieee), args.repeticoes, args.concorrencia)
        else:
            sys.exit(f"Cenário desconhecido: {nome}")
        resultados.append(r)
        cascatas.append(k)

    res, casc = pd.concat(resultados), pd.concat(cascatas)
    metricas = [m for m in res.columns if m.startswith(("pr_auc", "roc_auc", "recall"))]
    pd.set_option("display.width", 200)
    for cen, g in res.groupby("cenario", sort=False):
        cols = [m for m in metricas if g[m].notna().any()]
        print(f"\n=== {cen}: proporção real de fraude, média entre repetições ===")
        print(g.groupby(["fraudes_rotuladas", "modelo"])[cols].mean().round(3).to_string())
    print("\n=== Cascata: só a fração mais suspeita do tráfego vai ao Jev (PR-AUC) ===")
    tab = casc.groupby(["cenario", "fraudes_rotuladas", "fracao_alvo"])[["fracao_ao_jev", "pr_auc"]].mean()
    print(tab.round(3).to_string())

    Path("dados").mkdir(exist_ok=True)
    res.to_csv("dados/experimento_hibrido.csv", index=False)
    casc.to_csv("dados/experimento_hibrido_cascata.csv", index=False)
    print("\nResultados salvos em dados/experimento_hibrido.csv e dados/experimento_hibrido_cascata.csv")


if __name__ == "__main__":
    main()
