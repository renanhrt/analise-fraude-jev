"""Métricas certas para fraude: dados muito desbalanceados, então acurácia não serve."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_com_precisao(y: np.ndarray, prob: np.ndarray, minimo: float = 0.9,
                        peso: np.ndarray | None = None) -> float:
    """Maior recall possível mantendo a precisão >= `minimo`, em qualquer limiar.

    Não depende de um limiar fixo, então compara de forma justa modelos com
    probabilidades em escalas diferentes (o Jev é bem mais conservador que o XGBoost).
    `peso` permite corrigir uma amostra enriquecida de fraudes para a proporção real.
    """
    precisao, recall, _ = precision_recall_curve(y, prob, sample_weight=peso)
    ok = precisao >= minimo
    return float(recall[ok].max()) if ok.any() else 0.0


def calcular(y: np.ndarray, prob: np.ndarray, limiar: float = 0.5) -> dict[str, float]:
    pred = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "recall_p90": recall_com_precisao(y, prob, 0.9),
        "vp": tp, "fp": fp, "fn": fn, "vn": tn,
    }


def imprimir_metricas(nome: str, y: np.ndarray, prob: np.ndarray, limiar: float = 0.5) -> dict[str, float]:
    m = calcular(y, prob, limiar)
    print(f"=== {nome} ===")
    print(f"PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f} | "
          f"precisão {m['precisao']:.3f} | recall {m['recall']:.3f} (limiar {limiar:g}) | "
          f"recall com precisão>=90%: {m['recall_p90']:.3f}")
    print(f"fraudes pegas {m['vp']} | fraudes perdidas {m['fn']} | alarmes falsos {m['fp']}\n")
    return m
