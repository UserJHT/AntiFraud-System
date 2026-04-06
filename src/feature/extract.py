import math
import re
from urllib.parse import urlparse, parse_qs

from .normalize import normalize, decode_idn
from .dictionaries import SUSPICIOUS_TLDS, SHORTENER_DOMAINS, RISK_KEYWORDS, BRANDS, HOSTING_SUSPICIOUS


def _is_ip(host: str) -> bool:
    if not host:
        return False
    if host.startswith('[') and host.endswith(']'):
        return True
    return bool(re.match(r"^(\d{1,3}\.){3}\d{1,3}$", host))


def _tld(host: str) -> str:
    if not host:
        return ''
    return host.split('.')[-1]


def _subdomain_count(host: str) -> int:
    if not host:
        return 0
    return max(0, len(host.split('.')) - 2)


def _contains_punycode(host: str) -> bool:
    return 'xn--' in host


def _shortener_domain(host: str) -> bool:
    return host in SHORTENER_DOMAINS


def _keyword_hits(text: str) -> int:
    hits = 0
    for k in RISK_KEYWORDS:
        if k in text.lower():
            hits += 1
    return hits


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    val = -sum((c / n) * math.log(c / n, 2) for c in freq.values())
    return max(0.0, float(val))


def _brand_impersonation(host: str, path: str) -> str:
    h = host.lower()
    p = path.lower()
    for brand, official_domains in BRANDS.items():
        if brand in h or brand in p:
            main = '.'.join(h.split('.')[-2:]) if '.' in h else h
            official = any(main == d or h.endswith('.' + d) for d in official_domains)
            if not official:
                return brand
    return ''


def _random_subdomain(host: str) -> bool:
    parts = host.split('.')
    subs = parts[:-2] if len(parts) > 2 else []
    for token in subs:
        if len(token) >= 6 and re.search(r'[a-zA-Z]', token) and re.search(r'\d', token):
            if token not in ('www', 'mail'):
                return True
    return False


def _hosting_suspicious(host: str) -> bool:
    for h in HOSTING_SUSPICIOUS:
        if host == h or host.endswith('.' + h):
            return True
    return False


def extract_features(url: str) -> dict:
    u = normalize(url)
    p = urlparse(u)
    host = decode_idn(p.hostname or '')
    path = p.path or '/'
    query = p.query or ''
    params = parse_qs(query, keep_blank_values=False)
    feats = {
        'length': len(u),
        'host_length': len(host),
        'path_length': len(path),
        'param_count': sum(len(v) for v in params.values()),
        'segment_count': len([s for s in path.split('/') if s]),
        'subdomain_count': _subdomain_count(host),
        'is_ip': int(_is_ip(host)),
        'contains_punycode': int(_contains_punycode(host)),
        'tld': _tld(host),
        'suspicious_tld': int(_tld(host) in SUSPICIOUS_TLDS),
        'shortener_domain': int(_shortener_domain(host)),
        'keyword_hits': _keyword_hits(u),
        'path_entropy': _entropy(path),
        'url_entropy': _entropy(u),
        'brand_impersonation': _brand_impersonation(host, path),
        'random_subdomain_flag': int(_random_subdomain(host)),
        'hosting_suspicious_domain': int(_hosting_suspicious(host)),
        'host': host
    }
    return feats
