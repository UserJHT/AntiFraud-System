import json
import random
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.service.detect import detect_url_risk


def load_clean(path: Path):
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            obj = json.loads(line)
            url = obj.get('url')
            label = int(obj.get('label', 0))
            if url:
                items.append({'url': url, 'label': label})
        except Exception:
            continue
    return items


def sample_items(items, k_pos=50, k_neg=50, seed=42):
    rng = random.Random(seed)
    pos = [it for it in items if it.get('label', 0) == 1]
    neg = [it for it in items if it.get('label', 0) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[:k_pos] + neg[:k_neg]


def main():
    root = Path(__file__).resolve().parents[2]
    val_path = root / 'data' / 'clean' / 'url' / 'val.jsonl'
    items = load_clean(val_path)
    samples = sample_items(items)
    out_path = root / 'data' / 'report' / 'sample_detect.jsonl'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = {'High': 0, 'Medium': 0, 'Low': 0, 'total': 0}
    with out_path.open('w', encoding='utf-8') as f:
        for it in samples:
            res = detect_url_risk(it['url'])
            rec = {'url': it['url'], 'label': it['label'], 'probability': res['probability'], 'risk_level': res['risk_level'], 'evidences': res['evidences']}
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            stats['total'] += 1
            stats[rec['risk_level']] = stats.get(rec['risk_level'], 0) + 1
    summary_path = root / 'data' / 'report' / 'sample_detect_summary.json'
    summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
