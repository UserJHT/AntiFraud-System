import json
from pathlib import Path
from typing import List, Dict, Tuple
from urllib.parse import urlparse
import random

from ..feature.normalize import normalize


def collect_sources(sources: List[Path]) -> List[Dict]:
    items = []
    for src in sources:
        if src.exists():
            for line in src.read_text(encoding='utf-8').splitlines():
                try:
                    obj = json.loads(line)
                    if 'url' in obj and 'label' in obj:
                        items.append(obj)
                except Exception:
                    continue
    return items


def clean_normalize(items: List[Dict]) -> List[Dict]:
    seen = set()
    out = []
    for it in items:
        u = it.get('url', '').strip()
        if not u:
            continue
        nu = normalize(u)
        p = urlparse(nu)
        if not p.hostname:
            continue
        key = nu
        if key in seen:
            continue
        seen.add(key)
        out.append({'url': nu, 'label': int(it.get('label', 0))})
    return out


def split_sets(items: List[Dict], train_ratio=0.8, val_ratio=0.1, seed=42, stratify=True) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    if not items:
        return [], [], []
    if not stratify:
        random.Random(seed).shuffle(items)
        n = len(items)
        train_n = int(n * train_ratio)
        val_n = int(n * val_ratio)
        train = items[:train_n]
        val = items[train_n:train_n + val_n]
        test = items[train_n + val_n:]
        return train, val, test
    pos = [it for it in items if int(it.get('label', 0)) == 1]
    neg = [it for it in items if int(it.get('label', 0)) == 0]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    def split_by_ratio(arr):
        n = len(arr)
        t = int(n * train_ratio)
        v = int(n * val_ratio)
        tr = arr[:t]
        va = arr[t:t+v]
        te = arr[t+v:]
        return tr, va, te
    tr_p, va_p, te_p = split_by_ratio(pos)
    tr_n, va_n, te_n = split_by_ratio(neg)
    train = tr_p + tr_n
    val = va_p + va_n
    test = te_p + te_n
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def save_jsonl(path: Path, items: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
