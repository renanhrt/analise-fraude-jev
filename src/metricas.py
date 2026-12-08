"""Métricas certas para fraude: dados muito desbalanceados, então acurácia não serve."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, roc_auc_score


def calcular(y: np.ndarray, prob: np.ndarray, limiar: float = 0.5) -> dict[str, float]:
    pred = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "vp": tp, "fp": fp, "fn": fn, "vn": tn,
    }


def imprimir_metricas(nome: str, y: np.ndarray, prob: np.ndarray, limiar: float = 0.5) -> dict[str, float]:
    m = calcular(y, prob, limiar)
    print(f"=== {nome} ===")
    print(f"PR-AUC {m['pr_auc']:.3f} | ROC-AUC {m['roc_auc']:.3f} | "
          f"precisão {m['precisao']:.3f} | recall {m['recall']:.3f} (limiar {limiar})")
    print(f"fraudes pegas {m['vp']} | fraudes perdidas {m['fn']} | alarmes falsos {m['fp']}\n")
    return m
