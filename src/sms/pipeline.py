import json
import random
import csv
import re
import hashlib
from pathlib import Path

def parse_uci_sms(path: Path):

    items = []
    if not path.exists():
        print(f"Warning: {path} not found")
        return items
        
    content = path.read_text(encoding='utf-8', errors='ignore')
    for line in content.splitlines():
        if not line.strip():
            continue
        parts = line.split('\t', 1)
        if len(parts) == 2:
            label_str, text = parts
            label = 1 if label_str.lower() == 'spam' else 0
            items.append({'text': text.strip(), 'label': label})
    return items

def parse_chifraud_csv(path: Path, max_chars: int = 200, convert_to_traditional: bool = True):
    items = []
    if not path.exists():
        print(f"Warning: {path} not found")
        return items

    converter = None
    if convert_to_traditional:
        try:
            import opencc
            converter = opencc.OpenCC('s2hk')
        except Exception:
            converter = None

    with path.open('r', encoding='utf-8-sig', errors='ignore', newline='') as f:
        header = f.readline()
        f.seek(0)
        delimiter = '\t' if '\t' in header else ','
        reader = csv.DictReader(f, delimiter=delimiter)
        for row in reader:
            text = (row.get('Text') or row.get('text') or '').strip()
            if not text:
                continue
            if max_chars and len(text) > max_chars:
                continue

            if converter is not None:
                text = converter.convert(text)

            try:
                label_id = int(row.get('Label_id', 0))
            except Exception:
                label_id = 0
            label = 0 if label_id == 0 else 1
            items.append({'text': text, 'label': label})
    return items

def deduplicate_items(items):
    seen = set()
    deduped = []
    for item in items:
        key = (item.get('text', ''), item.get('label', 0))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _normalize_text_for_simhash(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _char_ngrams(text: str, n: int = 2):
    if not text:
        return []
    if len(text) < n:
        return [text]
    return [text[i:i + n] for i in range(len(text) - n + 1)]


def _simhash64(text: str, ngram: int = 2) -> int:
    tokens = _char_ngrams(_normalize_text_for_simhash(text), n=ngram)
    if not tokens:
        return 0
    acc = [0] * 64
    for tok in tokens:
        # Stable 64-bit hash from md5.
        digest = hashlib.md5(tok.encode('utf-8', errors='ignore')).digest()[:8]
        val = int.from_bytes(digest, byteorder='big', signed=False)
        for i in range(64):
            bit = (val >> i) & 1
            acc[i] += 1 if bit else -1
    out = 0
    for i, score in enumerate(acc):
        if score >= 0:
            out |= (1 << i)
    return out


def _hamming_distance64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def deduplicate_items_simhash(items, max_hamming: int = 3, ngram: int = 2):
    """
    Near-duplicate removal for SMS texts using SimHash.
    Keep one sample among highly similar texts under the same label.
    """
    buckets = {}
    deduped = []
    for item in items:
        text = item.get('text', '')
        label = int(item.get('label', 0))
        fp = _simhash64(text, ngram=ngram)
        same_label_fps = buckets.setdefault(label, [])

        is_dup = False
        for existing_fp in same_label_fps:
            if _hamming_distance64(fp, existing_fp) <= max_hamming:
                is_dup = True
                break
        if is_dup:
            continue

        same_label_fps.append(fp)
        deduped.append(item)
    return deduped

def save_jsonl(path: Path, items: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for item in items:
            # Keep one JSON object per physical line in jsonl.
            if 'text' in item and isinstance(item['text'], str):
                item = dict(item)
                item['text'] = (
                    item['text']
                    .replace('\u2028', ' ')
                    .replace('\u2029', ' ')
                    .replace('\r', ' ')
                    .replace('\n', ' ')
                )
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def split_data(items, seed=42):
    random.seed(seed)
    random.shuffle(items)
    n = len(items)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train = items[:n_train]
    val = items[n_train:n_train+n_val]
    test = items[n_train+n_val:]
    return train, val, test
