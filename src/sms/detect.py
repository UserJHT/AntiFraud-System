import re
import pickle
from pathlib import Path
from typing import List

from ..feature.dictionaries import RISK_KEYWORDS, SHORTENER_DOMAINS, BRANDS

SMS_HIGH_THRESHOLD = 0.8
SMS_MEDIUM_THRESHOLD = 0.31

URGENT_ACTION_KEYWORDS = {
    '立即', '马上', '盡快', '逾期', '凍結', '冻结', '解鎖', '解锁', '驗證碼', '验证码',
    '身份驗證', '身份验证', '重設', '重置', '匯款', '转账', '退款', '點擊連結', '点击链接'
}

CONTACT_CHANNEL_KEYWORDS = {
    '微信', 'vx', 'vx', 'v信', 'qq', 'telegram', 'tg', 'whatsapp', 'whats app', '客服'
}


def _find_urls(text: str) -> List[str]:
    pattern = r"https?://[\w\-\.]+(?:/[\w\-\./?%&=]*)?"
    return re.findall(pattern, text)


def _find_bare_domains(text: str) -> List[str]:
    # Capture domains without scheme, e.g. "abc-login.top/path".
    pattern = r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}(?:/[\w\-\./?%&=]*)?\b"
    matches = re.findall(pattern, text.lower())
    # Ignore obvious local files or accidental tokens.
    return [m for m in matches if not m.endswith(('.jpg', '.png', '.pdf'))]


def _count_keyword_hits(text: str) -> int:
    hits = 0
    for kw in RISK_KEYWORDS:
        if kw.lower() in text.lower():
            hits += 1
    return hits


def _brand_mention(text: str) -> bool:
    for _, domains in BRANDS.items():
        for d in domains:
            if d.lower() in text.lower():
                return True
    return False


def _shortener_mention(text: str) -> bool:
    for d in SHORTENER_DOMAINS:
        if d in text.lower():
            return True
    return False


def _build_evidences(text: str, urls: List[str], keyword_hits: int, brand_hit: bool, shortener_hit: bool, model_prob: float = None) -> List[dict]:
    ev = []
    if model_prob is not None:
        ev.append({'type': 'model', 'message': 'Predicted by ML model', 'snippet': f'prob={model_prob:.3f}'})
    if keyword_hits:
        ev.append({'type': 'keyword', 'message': 'High-risk keywords detected', 'snippet': str(keyword_hits)})
    if brand_hit:
        ev.append({'type': 'brand', 'message': 'Brand or domain mention', 'snippet': ''})
    if shortener_hit:
        ev.append({'type': 'shortener', 'message': 'URL shortener detected', 'snippet': ''})
    for u in urls[:3]:
        ev.append({'type': 'url', 'message': 'URL in message', 'snippet': u})
    return ev


def _contains_any(text: str, keywords: set[str]) -> bool:
    t = text.lower()
    for kw in keywords:
        if kw.lower() in t:
            return True
    return False


def _count_contact_tokens(text: str) -> int:
    t = text.lower()
    return sum(1 for kw in CONTACT_CHANNEL_KEYWORDS if kw in t)


def _rule_boosts(text: str, urls: List[str], keyword_hits: int, brand_hit: bool, shortener_hit: bool):
    boost = 0.0
    rule_evidences = []

    has_urgent = _contains_any(text, URGENT_ACTION_KEYWORDS)
    contact_hits = _count_contact_tokens(text)
    has_digit_bundle = re.search(r"\d{4,}", text) is not None

    # Common phishing pattern: impersonated brand + external link.
    if brand_hit and (shortener_hit or bool(urls)):
        boost += 0.20
        rule_evidences.append({'type': 'rule', 'message': 'Brand impersonation pattern', 'snippet': 'brand+link'})

    # Obfuscated malicious links are usually paired with action words.
    if shortener_hit and keyword_hits >= 1:
        boost += 0.20
        rule_evidences.append({'type': 'rule', 'message': 'Shortener + risk keyword', 'snippet': 'shortener+keyword'})

    # Multi-keyword fraud template.
    if keyword_hits >= 3:
        boost += 0.15
        rule_evidences.append({'type': 'rule', 'message': 'Multiple risk keywords', 'snippet': str(keyword_hits)})

    # Urgency + operation instruction + URL often indicates account-takeover scams.
    if has_urgent and bool(urls):
        boost += 0.12
        rule_evidences.append({'type': 'rule', 'message': 'Urgent action with URL', 'snippet': 'urgent+url'})

    # Contact takeover pattern (chat app handle + long digit id/phone).
    if contact_hits >= 1 and has_digit_bundle:
        boost += 0.12
        rule_evidences.append({'type': 'rule', 'message': 'Off-platform contact bait', 'snippet': 'contact+digits'})

    # Urgent account language without links is still suspicious for social engineering.
    if has_urgent and keyword_hits >= 2:
        boost += 0.10
        rule_evidences.append({'type': 'rule', 'message': 'Urgent account operation wording', 'snippet': 'urgent+keywords'})

    # Scam templates often use service-channel bait words with transaction/account terms.
    if contact_hits >= 1 and keyword_hits >= 1:
        boost += 0.08
        rule_evidences.append({'type': 'rule', 'message': 'Contact channel + risk keyword', 'snippet': 'contact+keyword'})

    if brand_hit and (has_urgent or keyword_hits >= 1):
        boost += 0.08
        rule_evidences.append({'type': 'rule', 'message': 'Brand + urgent/risk wording', 'snippet': 'brand+urgent'})

    return boost, rule_evidences


def _map_level(probability: float) -> str:
    if probability >= SMS_HIGH_THRESHOLD:
        return 'High'
    if probability >= SMS_MEDIUM_THRESHOLD:
        return 'Medium'
    return 'Low'


class SmsModelLoader:
    _model = None
    _loaded = False

    @classmethod
    def get_model(cls, model_root='models'):
        if cls._loaded:
            return cls._model

        # Prefer the SimHash-trained SMS model, then fallback to legacy SMS model.
        candidate_paths = [
            Path(model_root) / 'sms_simhash' / 'tfidf_model.pkl',
            Path(model_root) / 'sms' / 'tfidf_model.pkl',
        ]
        for path in candidate_paths:
            if not path.exists():
                continue
            try:
                with open(path, 'rb') as f:
                    cls._model = pickle.load(f)
                break
            except Exception:
                continue
        cls._loaded = True
        return cls._model


def detect_sms_risk(text: str, model_root: str = 'models') -> dict:
    urls = _find_urls(text)
    bare_domains = _find_bare_domains(text)
    all_links = list(dict.fromkeys(urls + bare_domains))
    keyword_hits = _count_keyword_hits(text)
    brand_hit = _brand_mention(text)
    shortener_hit = _shortener_mention(text)

    model = SmsModelLoader.get_model(model_root)
    model_prob = None
    rule_boost, rule_evidences = _rule_boosts(text, all_links, keyword_hits, brand_hit, shortener_hit)
    
    if model:
        try:
            probs = model.predict_proba([text])[0]
            model_prob = float(probs[1])
            prob = model_prob
        except Exception:
            model_prob = None

    if model_prob is not None:
        prob = model_prob

        if shortener_hit:
            prob = max(prob, 0.6) + 0.20

        if keyword_hits > 2:
            prob += 0.10

        if brand_hit:
            prob += 0.08

        prob += rule_boost
        prob = min(prob, 0.999)
    else:
        raw = 0.0
        raw += min(keyword_hits, 5) * 0.12
        if brand_hit:
            raw += 0.25
        if shortener_hit:
            raw += 0.25
        if all_links:
            raw += 0.2
        raw += rule_boost
        prob = max(0.0, min(raw, 1.0))
        
    level = _map_level(prob)
    evidences = _build_evidences(text, all_links, keyword_hits, brand_hit, shortener_hit, model_prob)
    evidences.extend(rule_evidences)
    return {'probability': prob, 'risk_level': level, 'evidences': evidences}
