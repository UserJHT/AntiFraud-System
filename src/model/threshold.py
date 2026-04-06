import numpy as np


def select_threshold_for_precision(y_true, p_calibrated, min_precision=0.95, steps=1001):
    thresholds = np.linspace(0.0, 1.0, steps)
    best_t = 1.0
    best_recall = 0.0
    y_true = np.asarray(y_true).astype(int)
    p_calibrated = np.asarray(p_calibrated).astype(float)
    for t in thresholds:
        pred = (p_calibrated >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision >= min_precision and recall > best_recall:
            best_t = t
            best_recall = recall
    return float(best_t)
