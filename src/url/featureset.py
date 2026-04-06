import json
from pathlib import Path
from typing import List, Dict

from ..feature.extract import extract_features


def build_features(input_jsonl: Path, output_jsonl: Path):
    feats = []
    for line in input_jsonl.read_text(encoding='utf-8').splitlines():
        obj = json.loads(line)
        url = obj['url']
        label = int(obj['label'])
        f = extract_features(url)
        feats.append({'url': url, 'label': label, 'features': f})
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open('w', encoding='utf-8') as f:
        for it in feats:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

