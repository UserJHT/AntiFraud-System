import json
from pathlib import Path

from ..feature.extract import extract_features
from ..feature.dictionaries import SAFE_DOMAINS, MALICIOUS_DOMAINS
from ..model.pipeline import RiskModel, Calibrator


def _load_thresholds(model_dir: Path):
    cfg = model_dir / 'thresholds.json'
    if cfg.exists():
        data = json.loads(cfg.read_text(encoding='utf-8'))
        return float(data.get('high', 0.9)), float(data.get('medium', 0.6))
    return 0.9, 0.6


def map_level(probability: float, t_high: float, t_med: float) -> str:
    if probability >= t_high:
        return 'High'
    if probability >= t_med:
        return 'Medium'
    return 'Low'


def detect_url_risk(url: str, model_root: str = 'models') -> dict:
    model_dir = Path(model_root)
    feats = extract_features(url)
    host = feats.get('host', '')
    ext_blacklist = set()
    bl_path = Path('data/blacklist/domains.txt')
    if bl_path.exists():
        for line in bl_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            d = line.strip()
            if d:
                ext_blacklist.add(d)
    model = RiskModel.from_disk(model_dir)
    score = model.predict_proba(feats)
    calibrator = Calibrator.from_disk(model_dir)
    prob = float(calibrator.transform(score))
    t_high, t_med = _load_thresholds(model_dir)
    level = map_level(prob, t_high, t_med)
    
    # IMPORT DEFERRED TO AVOID CIRCULAR DEPENDENCY
    from ..feature.evidence import build_evidences
    
    evidences = build_evidences(url, feats, prob, model)
    prob_final = prob
    if host in SAFE_DOMAINS or any(host.endswith('.' + d) for d in SAFE_DOMAINS):
        level = 'Low'
        evidences.insert(0, {'type': 'rule', 'message': 'Official Whitelist Domain', 'snippet': host})
        prob_final = min(prob_final, max(0.0, t_med - 0.01))
    bl_all = set(MALICIOUS_DOMAINS) | ext_blacklist
    if host in bl_all or any(host.endswith('.' + d) for d in bl_all):
        level = 'High'
        evidences.insert(0, {'type': 'rule', 'message': 'Hit Blacklist', 'snippet': host})
        prob_final = max(prob_final, min(0.99, t_high + (1.0 - t_high) * 0.3))
    
    if level == 'High' and len(evidences) < 3:
        try:
            from .fetcher import resolve_redirects
            final_url = resolve_redirects(url)
            if final_url != url:
                evidences.append({'type': 'fetch', 'message': 'Redirects to different URL', 'snippet': final_url})
        except Exception:
            pass
            
    return {'probability': prob_final, 'risk_level': level, 'evidences': evidences}
