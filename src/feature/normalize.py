import re
import codecs
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode


DEFAULT_PORTS = {"http": 80, "https": 443}


def decode_idn(host: str) -> str:
    labels = host.split('.')
    decoded = []
    for label in labels:
        try:
            if label.startswith('xn--'):
                decoded.append(codecs.decode(label, 'idna'))
            else:
                decoded.append(label)
        except Exception:
            decoded.append(label)
    return '.'.join(decoded)


def normalize(url: str) -> str:
    p = urlparse(url.strip())
    scheme = (p.scheme or 'http').lower()
    netloc = p.netloc or ''
    if '@' in netloc:
        netloc = netloc.split('@', 1)[-1]
    host, port = _split_host_port(netloc)
    host = host.lower()
    host = decode_idn(host)
    port_str = ''
    if port and DEFAULT_PORTS.get(scheme) != port:
        port_str = f":{port}"
    path = re.sub(r'/+', '/', p.path or '/')
    if len(path) > 1 and path.endswith('/'):
        path = path[:-1]
    query_pairs = parse_qsl(p.query, keep_blank_values=False)
    query_pairs.sort(key=lambda x: x[0])
    query = urlencode(query_pairs)
    fragment = ''
    return urlunparse((scheme, f"{host}{port_str}", path, '', query, fragment))


def _split_host_port(netloc: str):
    if not netloc:
        return '', None
    if netloc.startswith('['):
        idx = netloc.rfind(']')
        host = netloc[:idx + 1]
        rest = netloc[idx + 1:]
        if rest.startswith(':'):
            try:
                return host, int(rest[1:])
            except ValueError:
                return host, None
        return host, None
    if ':' in netloc:
        host, port = netloc.rsplit(':', 1)
        try:
            return host, int(port)
        except ValueError:
            return host, None
    return netloc, None

