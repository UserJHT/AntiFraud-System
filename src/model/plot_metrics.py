import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, brier_score_loss
from sklearn.calibration import calibration_curve


def load_probs(path: Path):
    y = []
    p = []
    if not path.exists():
        return np.array(y), np.array(p)
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            obj = json.loads(line)
            y.append(int(obj['label']))
            p.append(float(obj['probability']))
        except Exception:
            continue
    return np.array(y), np.array(p)


def plot_pr(y, p, out_path: Path, title: str):
    if len(y) == 0:
        return
    precision, recall, _ = precision_recall_curve(y, p)
    plt.figure(figsize=(6, 4))
    plt.plot(recall, precision, label=title)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(title)
    plt.grid(True, linestyle='--', alpha=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120, bbox_inches='tight')
    plt.close()


def plot_reliability(y, p, out_path: Path, title: str, n_bins: int = 10):
    if len(y) == 0:
        return
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy='uniform')
    bs = brier_score_loss(y, p)
    plt.figure(figsize=(6, 4))
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.plot(mean_pred, frac_pos, marker='o')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title(f'{title} (Brier={bs:.4f})')
    plt.grid(True, linestyle='--', alpha=0.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120, bbox_inches='tight')
    plt.close()


def main():
    root = Path(__file__).resolve().parents[2]
    val_path = root / 'data' / 'pred' / 'val_probs.jsonl'
    test_path = root / 'data' / 'pred' / 'test_probs.jsonl'
    report_dir = root / 'data' / 'report'
    y_val, p_val = load_probs(val_path)
    y_test, p_test = load_probs(test_path)
    plot_pr(y_val, p_val, report_dir / 'pr_curve_val.png', 'PR Curve - Validation')
    plot_reliability(y_val, p_val, report_dir / 'reliability_val.png', 'Reliability - Validation')
    if len(y_test) > 0:
        plot_pr(y_test, p_test, report_dir / 'pr_curve_test.png', 'PR Curve - Test')
        plot_reliability(y_test, p_test, report_dir / 'reliability_test.png', 'Reliability - Test')


if __name__ == '__main__':
    main()

