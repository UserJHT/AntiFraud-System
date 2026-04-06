import json
from pathlib import Path


def load_thresholds(path: Path):
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        return float(data.get('high', 0.95)), float(data.get('medium', 0.5))
    return 0.95, 0.5


def load_probs(path: Path):
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            obj = json.loads(line)
            items.append({'label': int(obj['label']), 'probability': float(obj['probability'])})
        except Exception:
            continue
    return items


def metrics_at_threshold(items, t):
    tp = fp = fn = tn = 0
    for it in items:
        y = it['label']
        p = 1 if it['probability'] >= t else 0
        if p == 1 and y == 1:
            tp += 1
        elif p == 1 and y == 0:
            fp += 1
        elif p == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': acc}


def main():
    root = Path(__file__).resolve().parents[2]
    thresholds_path = root / 'models' / 'thresholds.json'
    val_probs_path = root / 'data' / 'pred' / 'val_probs.jsonl'
    report_path = root / 'data' / 'report' / 'metrics.json'
    test_probs_path = root / 'data' / 'pred' / 'test_probs.jsonl'
    test_report_path = root / 'data' / 'report' / 'test_metrics.json'
    t_high, t_med = load_thresholds(thresholds_path)
    items = load_probs(val_probs_path)
    m_high = metrics_at_threshold(items, t_high)
    m_med = metrics_at_threshold(items, t_med)
    report = {'thresholds': {'high': t_high, 'medium': t_med}, 'validation': {'high': m_high, 'medium': m_med}}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if test_probs_path.exists():
        test_items = load_probs(test_probs_path)
        tm_high = metrics_at_threshold(test_items, t_high)
        tm_med = metrics_at_threshold(test_items, t_med)
        t_report = {'thresholds': {'high': t_high, 'medium': t_med}, 'test': {'high': tm_high, 'medium': tm_med}}
        test_report_path.write_text(json.dumps(t_report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

