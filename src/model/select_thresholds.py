import json
from pathlib import Path


def precision_recall(y_true, y_pred):
    tp = 0
    fp = 0
    fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yp == 1 and yt == 1:
            tp += 1
        elif yp == 1 and yt == 0:
            fp += 1
        elif yp == 0 and yt == 1:
            fn += 1
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return p, r


def choose_thresholds(val_jsonl: Path, out_path: Path, min_precision=0.95):
    y_true = []
    probs = []
    for line in val_jsonl.read_text(encoding='utf-8').splitlines():
        obj = json.loads(line)
        y_true.append(int(obj['label']))
        probs.append(float(obj.get('probability', 0.0)))
    best_t = 1.0
    best_r = 0.0
    for i in range(0, 1001):
        t = i / 1000.0
        pred = [1 if p >= t else 0 for p in probs]
        p, r = precision_recall(y_true, pred)
        if p >= min_precision and r > best_r:
            best_t = t
            best_r = r
    m_candidate = best_t * 0.8
    if m_candidate >= best_t:
        m_candidate = max(0.0, best_t - 0.02)
    medium = round(m_candidate, 3)
    high = round(best_t, 3)
    if medium >= high:
        medium = round(max(0.0, high - 0.02), 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'high': high, 'medium': medium}), encoding='utf-8')
