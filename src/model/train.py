import json
from pathlib import Path


BINARY_KEYS = [
    'shortener_domain', 'suspicious_tld', 'is_ip', 'contains_punycode'
]


def train_linear(features_jsonl: Path, out_dir: Path):
    pos = {k: 1 for k in BINARY_KEYS}
    neg = {k: -0.5 for k in BINARY_KEYS}
    weights = {}
    for k in BINARY_KEYS:
        weights[k] = pos[k]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'linear_weights.json').write_text(
        json.dumps({'weights': weights, 'bias': 0.0}), encoding='utf-8'
    )
    (out_dir / 'calibrator.json').write_text(
        json.dumps({'kind': 'identity', 'params': {}}), encoding='utf-8'
    )

