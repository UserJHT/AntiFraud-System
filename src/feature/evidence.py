from typing import List, Dict


def build_evidences(url: str, feats: dict, probability: float, model=None) -> List[Dict]:
    ev = []
    if feats.get('shortener_domain'):
        ev.append({'type': 'rule', 'message': 'Shortener domain detected, may hide real destination', 'snippet': url})
    if feats.get('suspicious_tld'):
        ev.append({'type': 'rule', 'message': 'TLD is in high-risk list', 'snippet': feats.get('tld')})
    if feats.get('is_ip'):
        ev.append({'type': 'rule', 'message': 'URL uses raw IP address instead of domain', 'snippet': url})
    if feats.get('contains_punycode'):
        ev.append({'type': 'rule', 'message': 'Punycode detected, possible homograph attack', 'snippet': url})
    if feats.get('keyword_hits', 0) > 0:
        ev.append({'type': 'rule', 'message': 'High-risk keywords found in path or parameters', 'snippet': str(feats.get('keyword_hits'))})
    brand = feats.get('brand_impersonation')
    if brand:
        ev.append({'type': 'rule', 'message': f'Suspected brand impersonation: {brand}', 'snippet': url})
    if feats.get('random_subdomain_flag'):
        ev.append({'type': 'rule', 'message': 'Subdomain contains random character pattern', 'snippet': feats.get('host', '')})
    if feats.get('hosting_suspicious_domain'):
        ev.append({'type': 'rule', 'message': 'Suspicious hosting domain detected', 'snippet': feats.get('host', '')})
    if len(ev) < 3:
        added = 0
        try:
            if model and getattr(model, 'booster', None) and getattr(model, 'feature_names', None):
                import numpy as np
                import shap
                vec = np.array([[float(feats.get(n, 0.0)) for n in model.feature_names]])
                explainer = shap.TreeExplainer(model.booster)
                shap_vals = explainer.shap_values(vec)
                vals = shap_vals[0] if isinstance(shap_vals, list) else shap_vals
                pairs = list(zip(model.feature_names, vals.tolist()))
                pairs.sort(key=lambda x: abs(x[1]), reverse=True)
                for name, val in pairs[:5]:
                    ev.append({'type': 'contrib', 'message': f'{name} (high)', 'snippet': f'{round(float(val), 4)}'})
                    added += 1
                    if len(ev) >= 5:
                        break
        except Exception:
            pass
        if added < 3:
            top = sorted(
                [('url_entropy', feats.get('url_entropy', 0)), ('subdomain_count', feats.get('subdomain_count', 0)), ('path_entropy', feats.get('path_entropy', 0))],
                key=lambda x: x[1], reverse=True
            )
            for k, v in top:
                val = round(float(v), 4)
                if val == -0.0:
                    val = 0.0
                ev.append({'type': 'contrib', 'message': f'{k} (high)', 'snippet': str(val)})
                if len(ev) >= 5:
                    break
    return ev[:5]
