"""Baseline clássico: XGBoost treinado nas transações rotuladas.

Separa treino/teste (estratificado), treina, mostra as métricas e salva o conjunto
de teste com a probabilidade do XGBoost em `dados/teste_xgb.csv`, que é usado
depois pelo `avaliar.py` para comparar com o Jev.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from metricas import imprimir_metricas

CATEGORICAS = ["categoria", "canal", "estado_cliente", "estado_transacao"]
NUMERICAS = ["valor", "media_cliente_30d", "razao_valor_media", "hora", "distancia_ultima_compra_km",
             "minutos_desde_ultima_compra", "tentativas_ultima_hora", "dispositivo_novo",
             "senha_errada_24h", "idade_conta_dias"]


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    x = df[NUMERICAS].copy()
    x["dispositivo_novo"] = x["dispositivo_novo"].astype(int)
    x["fora_do_estado"] = (df["estado_cliente"] != df["estado_transacao"]).astype(int)
    x["madrugada"] = df["hora"].between(0, 5).astype(int)
    # "velocidade" implícita entre a última compra e esta (km/h); alta = deslocamento impossível
    x["velocidade_kmh"] = df["distancia_ultima_compra_km"] / (df["minutos_desde_ultima_compra"].clip(lower=1) / 60)
    x = x.join(pd.get_dummies(df[CATEGORICAS], dtype=int))
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dados", type=Path, default=Path("dados/transacoes.csv"))
    ap.add_argument("--saida", type=Path, default=Path("dados/teste_xgb.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.dados)
    x = preparar(df)
    y = df["fraude"]
    x_tr, x_te, y_tr, y_te, df_tr, df_te = train_test_split(x, y, df, test_size=0.3, stratify=y, random_state=args.seed)

    peso = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())  # compensa o desbalanceamento
    modelo = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                           colsample_bytree=0.8, scale_pos_weight=peso, eval_metric="aucpr",
                           random_state=args.seed, n_jobs=-1)
    modelo.fit(x_tr, y_tr)

    prob = modelo.predict_proba(x_te)[:, 1]
    imprimir_metricas("XGBoost (teste completo)", y_te.to_numpy(), prob)

    importancia = pd.Series(modelo.feature_importances_, index=x.columns).sort_values(ascending=False)
    print("Variáveis mais importantes:")
    print(importancia.head(10).round(3).to_string(), "\n")

    saida = df_te.copy()
    saida["prob_xgb"] = prob
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    saida.to_csv(args.saida, index=False)
    print(f"Conjunto de teste com probabilidades salvo em {args.saida}")


if __name__ == "__main__":
    main()
