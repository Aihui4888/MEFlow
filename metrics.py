import numpy as np


def compute_metrics(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    oa = np.trace(cm) / np.maximum(np.sum(cm), 1)
    row_sum = cm.sum(axis=1)
    ca = np.divide(
        np.diag(cm),
        row_sum,
        out=np.zeros_like(row_sum, dtype=np.float64),
        where=row_sum > 0,
    )
    aa = np.mean(ca)
    total = np.sum(cm)
    pe = (cm.sum(axis=0) @ cm.sum(axis=1)) / np.maximum(total ** 2, 1)
    kappa = (oa - pe) / (1 - pe) if pe != 1 else 1.0

    return {
        "OA": oa,
        "AA": aa,
        "Kappa": kappa,
        "CA": ca,
        "confusion_matrix": cm,
    }