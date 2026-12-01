from __future__ import annotations
import numpy as np
from sklearn.metrics import cohen_kappa_score


def binary_metrics(pred_1_2: np.ndarray, gt_1_2: np.ndarray) -> dict:
    pred = np.asarray(pred_1_2).reshape(-1)
    true = np.asarray(gt_1_2).reshape(-1)
    keep = true != 0
    pred, true = pred[keep], true[keep]
    if pred.size == 0:
        raise ValueError('No valid target pixels for metric computation')
    tp = int(((true == 2) & (pred == 2)).sum())
    tn = int(((true == 1) & (pred == 1)).sum())
    fp = int(((true == 1) & (pred == 2)).sum())
    fn = int(((true == 2) & (pred == 1)).sum())
    total = tp + tn + fp + fn
    eps = 1e-12  # Same changed-class metric formula as demopatch.py.
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    f1 = 2 * p * r / (p + r + eps)
    kappa = float(cohen_kappa_score(true, pred, labels=[1,2]))
    if not np.isfinite(kappa):
        kappa = 0.
    return {'OA': (tp + tn) / total, 'Kappa': kappa, 'F1': f1,
            'P': p, 'R': r, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'N': total}
