import http.client
import ssl
import urllib.request


def resolve_redirects(url: str, max_redirects: int = 5, timeout: int = 5) -> str:
    current = url
    for _ in range(max_redirects):
        try:
            req = urllib.request.Request(current, method='GET')
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                final = resp.geturl()
                if final == current:
                    return final
                current = final
        except Exception:
            return current
    return current


def fetch_certificate_cn(host: str, port: int = 443, timeout: int = 5) -> str:
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(http.client.HTTPConnection(host, port, timeout=timeout).sock):
            return ''
    except Exception:
        return ''

