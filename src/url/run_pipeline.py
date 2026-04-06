import os
import csv
import json
from pathlib import Path
import sys
import re
import json as _json

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.url.pipeline import clean_normalize, split_sets, save_jsonl
from src.url.featureset import build_features
from src.model.train import train_linear
from src.model.predict_dataset import score_features_jsonl
from src.model.select_thresholds import choose_thresholds
try:
    from src.model.train_gbdt import train_gbdt
except Exception:
    train_gbdt = None

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / 'data' / 'raw'
CLEAN_DIR = ROOT_DIR / 'data' / 'clean' / 'url'
FEATURE_DIR = ROOT_DIR / 'data' / 'feature'
PRED_DIR = ROOT_DIR / 'data' / 'pred'
MODELS_DIR = ROOT_DIR / 'models'


POS_HINTS = ('openphish', 'phishtank', 'urlhaus', 'phish', 'positive')
NEG_HINTS = ('top', 'tranco', 'alexa', 'majestic', 'negative')


def detect_label_by_name(name: str) -> int:
    n = name.lower()
    for h in POS_HINTS:
        if h in n:
            return 1
    for h in NEG_HINTS:
        if h in n:
            return 0
    return 0


def detect_label_by_path(path: Path) -> int:
    parts = [p.lower() for p in path.parts]
    for h in POS_HINTS:
        if any(h in s for s in parts):
            return 1
    for h in NEG_HINTS:
        if any(h in s for s in parts):
            return 0
    return detect_label_by_name(path.name)


def load_label_overrides(root: Path):
    cfg = root / 'data' / 'label_overrides.json'
    if not cfg.exists():
        return {}
    try:
        return _json.loads(cfg.read_text(encoding='utf-8'))
    except Exception:
        return {}


def parse_csv(path: Path, label: int):
    items = []
    with path.open('r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        rows = list(reader)
        if not rows:
            return items
        header = rows[0]
        url_idx = None
        domain_idx = None
        domain_pat = re.compile(r'^[a-z0-9.-]+\.[a-z]{2,}$')
        for i, h in enumerate(header):
            if h.strip().lower() == 'url':
                url_idx = i
                break
            if h.strip().lower() in ('domain', 'host'):
                domain_idx = i
        if url_idx is None and len(rows) > 1:
            max_idx = 0
            max_hits = -1
            sample = rows[1: min(len(rows), 101)]
            for i in range(len(rows[0])):
                hits = 0
                for r in sample:
                    if i < len(r):
                        cell = r[i].strip()
                        if cell.startswith('http') or re.match(r'^https?://', cell):
                            hits += 1
                if hits > max_hits:
                    max_hits = hits
                    max_idx = i
            url_idx = max_idx
        if domain_idx is None and len(rows) > 1:
            max_idx = None
            max_hits = 0
            sample = rows[1: min(len(rows), 101)]
            for i in range(len(rows[0])):
                hits = 0
                for r in sample:
                    if i < len(r):
                        cell = r[i].strip().lower()
                        if domain_pat.match(cell) and not cell.startswith('http'):
                            hits += 1
                if hits > max_hits:
                    max_hits = hits
                    max_idx = i
            if max_hits > 0:
                domain_idx = max_idx
        start = 1 if header else 0
        for row in rows[start:]:
            u = ''
            if url_idx is not None and url_idx < len(row):
                u = row[url_idx].strip()
            if (not u or not (u.startswith('http') or re.match(r'^https?://', u))):
                if domain_idx is not None and domain_idx < len(row):
                    d = row[domain_idx].strip()
                    if domain_pat.match(d):
                        u = f'https://{d}/'
                elif not u and row:
                    if len(row) >= 2 and domain_pat.match(row[1].strip()):
                        d = row[1].strip()
                        u = f'https://{d}/'
                    else:
                        u = row[0].strip()
            if u:
                items.append({'url': u, 'label': label})
    return items


def parse_txt(path: Path, label: int):
    items = []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        u = line.strip()
        if not u:
            continue
        if not (u.startswith('http') or re.match(r'^https?://', u)):
            if re.match(r'^[a-z0-9.-]+\.[a-z]{2,}$', u.lower()):
                u = f'https://{u}/'
        items.append({'url': u, 'label': label})
    return items


def parse_jsonl(path: Path):
    items = []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            obj = json.loads(line)
            if 'url' in obj:
                label = int(obj.get('label', detect_label_by_name(path.name)))
                items.append({'url': obj['url'], 'label': label})
        except Exception:
            continue
    return items


def gather_raw_items():
    items = []
    if not RAW_DIR.exists():
        return items
    overrides = load_label_overrides(ROOT_DIR)
    for root, _, files in os.walk(RAW_DIR):
        for fname in files:
            p = Path(root) / fname
            override = overrides.get(str(p).replace('\\', '/')) or overrides.get(fname)
            label = int(override) if override is not None else detect_label_by_path(p)
            if fname.lower().endswith('.csv'):
                items.extend(parse_csv(p, label))
            elif fname.lower().endswith('.txt'):
                items.extend(parse_txt(p, label))
            elif fname.lower().endswith('.jsonl') or fname.lower().endswith('.json'):
                items.extend(parse_jsonl(p))
    return items


def main():
    raw_items = gather_raw_items()
    clean_items = clean_normalize(raw_items)
    train, val, test = split_sets(clean_items, seed=42, stratify=True)
    save_jsonl(CLEAN_DIR / 'train.jsonl', train)
    save_jsonl(CLEAN_DIR / 'val.jsonl', val)
    save_jsonl(CLEAN_DIR / 'test.jsonl', test)
    build_features(CLEAN_DIR / 'train.jsonl', FEATURE_DIR / 'train.jsonl')
    build_features(CLEAN_DIR / 'val.jsonl', FEATURE_DIR / 'val.jsonl')
    build_features(CLEAN_DIR / 'test.jsonl', FEATURE_DIR / 'test.jsonl')
    if train_gbdt is not None:
        try:
            train_gbdt(FEATURE_DIR / 'train.jsonl', FEATURE_DIR / 'val.jsonl', MODELS_DIR)
        except Exception:
            train_linear(FEATURE_DIR / 'train.jsonl', MODELS_DIR)
    else:
        train_linear(FEATURE_DIR / 'train.jsonl', MODELS_DIR)
    score_features_jsonl(FEATURE_DIR / 'val.jsonl', PRED_DIR / 'val_probs.jsonl', MODELS_DIR)
    score_features_jsonl(FEATURE_DIR / 'test.jsonl', PRED_DIR / 'test_probs.jsonl', MODELS_DIR)
    choose_thresholds(PRED_DIR / 'val_probs.jsonl', MODELS_DIR / 'thresholds.json', min_precision=0.95)
    pos = sum(1 for it in clean_items if it.get('label', 0) == 1)
    neg = sum(1 for it in clean_items if it.get('label', 0) == 0)
    raw_pos = sum(1 for it in raw_items if int(it.get('label', 0)) == 1)
    raw_neg = sum(1 for it in raw_items if int(it.get('label', 0)) == 0)
    tr_pos = sum(1 for it in train if it.get('label', 0) == 1)
    tr_neg = sum(1 for it in train if it.get('label', 0) == 0)
    va_pos = sum(1 for it in val if it.get('label', 0) == 1)
    va_neg = sum(1 for it in val if it.get('label', 0) == 0)
    te_pos = sum(1 for it in test if it.get('label', 0) == 1)
    te_neg = sum(1 for it in test if it.get('label', 0) == 0)
    summary = {
        'raw_count': len(raw_items),
        'raw_pos': raw_pos,
        'raw_neg': raw_neg,
        'clean_count': len(clean_items),
        'train_count': len(train),
        'val_count': len(val),
        'test_count': len(test),
        'clean_pos': pos,
        'clean_neg': neg,
        'train_pos': tr_pos,
        'train_neg': tr_neg,
        'val_pos': va_pos,
        'val_neg': va_neg,
        'test_pos': te_pos,
        'test_neg': te_neg
    }
    report_path = ROOT_DIR / 'data' / 'report' / 'dataset_summary.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    samples_dir = ROOT_DIR / 'data' / 'report'
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / 'val_samples_pos.jsonl').write_text('\n'.join(
        [json.dumps(it, ensure_ascii=False) for it in val if int(it.get('label', 0)) == 1][:50]
    ), encoding='utf-8')
    (samples_dir / 'val_samples_neg.jsonl').write_text('\n'.join(
        [json.dumps(it, ensure_ascii=False) for it in val if int(it.get('label', 0)) == 0][:50]
    ), encoding='utf-8')
    warnings = []
    if va_pos == 0 or va_neg == 0:
        warnings.append('validation_set_missing_class')
    if te_pos == 0 or te_neg == 0:
        warnings.append('test_set_missing_class')
    if warnings:
        (samples_dir / 'warnings.json').write_text(json.dumps({'warnings': warnings}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

