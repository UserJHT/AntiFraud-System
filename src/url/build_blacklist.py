import json
from pathlib import Path
from urllib.parse import urlparse

from src.feature.normalize import decode_idn, normalize
from src.feature.dictionaries import SAFE_DOMAINS


COMMON_TLDS = {
    'com','net','org','info','biz','mo','cn','ru','de','uk','jp','br','au','it','fr','es','nl','ch','se','no','fi','pl','co'
}


def extract_domain(u: str) -> str:
    nu = normalize(u)
    p = urlparse(nu)
    host = decode_idn(p.hostname or '')
    if not host:
        return ''
    parts = host.split('.')
    if len(parts) < 2:
        return ''
    if len(parts) >= 3 and parts[-2] in {'co','com','net','org','gov','ac'} and parts[-1] in {'uk','jp','au'}:
        dom = '.'.join(parts[-3:])
    else:
        dom = '.'.join(parts[-2:])
    tail = parts[-1]
    if dom == tail or tail in COMMON_TLDS and parts[-2] in {'com','net','org','gov','ac','co'}:
        return ''

    if dom in SAFE_DOMAINS or any(dom.endswith('.' + d) for d in SAFE_DOMAINS):
        return ''
    return dom
    return host


def from_jsonl(path: Path):
    out = set()
    if not path.exists():
        return out
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            obj = json.loads(line)
            if int(obj.get('label', 0)) == 1:
                d = extract_domain(obj.get('url', ''))
                if d:
                    out.add(d)
        except Exception:
            continue
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    clean_dir = root / 'data' / 'clean' / 'url'
    bl_dir = root / 'data' / 'blacklist'
    domains = set()
    domains |= from_jsonl(clean_dir / 'train.jsonl')
    domains |= from_jsonl(clean_dir / 'val.jsonl')
    domains |= from_jsonl(clean_dir / 'test.jsonl')
    bl_dir.mkdir(parents=True, exist_ok=True)
    (bl_dir / 'domains.txt').write_text('\n'.join(sorted(domains)), encoding='utf-8')


if __name__ == '__main__':
    main()
