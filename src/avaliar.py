"""Compara XGBoost, Jev e o híbrido (média dos dois) na mesma amostra do teste.

A amostra pega todas as fraudes do teste e um número de transações legítimas
sorteadas, para gastar poucas chamadas de API. Como a amostra tem mais fraude que
a vida real, compare os modelos entre si, e não com os números do teste completo.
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

from jev_fraude import analisar
from metricas import imprimir_metricas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teste", type=Path, default=Path("dados/teste_xgb.csv"))
    ap.add_argument("--legitimas", type=int, default=334, help="quantas transações legítimas sortear")
    ap.add_argument("--max-fraudes", type=int, default=None, help="limita as fraudes (para um teste rápido)")
    ap.add_argument("--cache", type=Path, default=Path("dados/cache_jev.jsonl"))
    ap.add_argument("--concorrencia", type=int, default=8)
    ap.add_argument("--peso-jev", type=float, default=0.5, help="peso do Jev no híbrido (0 a 1)")
    ap.add_argument("--limiar-jev", type=float, default=0.5,
                    help="limiar de decisão do Jev; as probabilidades dele são conservadoras, teste ~0.25")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    load_dotenv()
    if not os.environ.get("TYPESAFE_API_KEY", "").strip():
        sys.exit("Defina a variável TYPESAFE_API_KEY (ou crie o arquivo .env a partir do .env.example).")

    teste = pd.read_csv(args.teste)
    fraudes = teste[teste.fraude == 1]
    if args.max_fraudes:
        fraudes = fraudes.sample(min(args.max_fraudes, len(fraudes)), random_state=args.seed)
    legit = teste[teste.fraude == 0].sample(args.legitimas, random_state=args.seed)
    amostra = pd.concat([fraudes, legit]).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    print(f"Amostra: {len(amostra)} transações ({len(fraudes)} fraudes, {len(legit)} legítimas)\n")

    resultados = asyncio.run(analisar(amostra.to_dict("records"), args.cache, args.concorrencia))
    jev = pd.DataFrame(resultados.values())
    df = amostra.merge(jev, on="transacao_id", how="inner")
    if len(df) < len(amostra):
        print(f"Atenção: {len(amostra) - len(df)} transações ficaram sem resposta do Jev e foram excluídas.\n")

    y = df.fraude.to_numpy()
    df["prob_hibrido"] = (1 - args.peso_jev) * df.prob_xgb + args.peso_jev * df.prob_jev

    # O limiar do híbrido acompanha a mistura: média ponderada dos limiares dos dois modelos.
    limiar_hibrido = (1 - args.peso_jev) * 0.5 + args.peso_jev * args.limiar_jev
    modelos = [("XGBoost", "prob_xgb", 0.5), ("Jev (sem treino)", "prob_jev", args.limiar_jev),
               ("Híbrido", "prob_hibrido", limiar_hibrido)]
    linhas = {}
    for nome, coluna, limiar in modelos:
        linhas[nome] = imprimir_metricas(nome, y, df[coluna].to_numpy(), limiar)

    print("=== Resumo ===")
    resumo = pd.DataFrame(linhas).T[["pr_auc", "roc_auc", "recall_p90", "precisao", "recall", "vp", "fn", "fp"]]
    print(resumo.round(3).to_string(), "\n")

    fr = df[df.fraude == 1]
    acerto_padrao = (fr.padrao_jev == fr.padrao_fraude).mean()
    print(f"Jev acertou o padrão de fraude em {acerto_padrao:.1%} das fraudes")
    print(pd.crosstab(fr.padrao_fraude, fr.padrao_jev, rownames=["real"], colnames=["jev"]).to_string(), "\n")

    print("Ação sugerida pelo Jev x rótulo real:")
    print(pd.crosstab(df.acao_jev, df.fraude.map({0: "legítima", 1: "fraude"})).to_string(), "\n")

    lat = df.latencia_ms.dropna()
    if len(lat):
        print(f"Latência do Jev: mediana {np.median(lat):.0f} ms | p95 {np.percentile(lat, 95):.0f} ms "
              f"(medida aqui, com {args.concorrencia} chamadas em paralelo) | modelo {df.modelo.iloc[0]}")

    saida = Path("dados/resultado_comparacao.csv")
    df.to_csv(saida, index=False)
    print(f"Resultado por transação salvo em {saida}")


if __name__ == "__main__":
    main()
