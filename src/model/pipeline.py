import json
import math
from pathlib import Path


class RiskModel:
    def __init__(self, weights=None, bias=0.0, booster=None, model_type=None, feature_names=None):
        self.weights = weights or {}
        self.bias = bias
        self.booster = booster
        self.model_type = model_type
        self.feature_names = feature_names or []

    @staticmethod
    def from_disk(model_dir: Path):
        meta = model_dir / 'gbdt_meta.json'
        xgb = model_dir / 'xgb_model.json'
        lgb = model_dir / 'lgb_model.txt'
        if meta.exists() and (xgb.exists() or lgb.exists()):
            data = json.loads(meta.read_text(encoding='utf-8'))
            feature_names = data.get('feature_names', [])
            model_type = data.get('model_type', '')
            booster = None
            if model_type == 'xgb' and xgb.exists():
                try:
                    import xgboost as xgb_lib
                    booster = xgb_lib.Booster()
                    booster.load_model(str(xgb))
                    return RiskModel(booster=booster, model_type='xgb', feature_names=feature_names)
                except Exception:
                    pass
            if model_type == 'lgbm' and lgb.exists():
                try:
                    import lightgbm as lgb_lib
                    booster = lgb_lib.Booster(model_file=str(lgb))
                    return RiskModel(booster=booster, model_type='lgbm', feature_names=feature_names)
                except Exception:
                    pass
        cfg = model_dir / 'linear_weights.json'
        if cfg.exists():
            data = json.loads(cfg.read_text(encoding='utf-8'))
            return RiskModel(weights=data.get('weights', {}), bias=data.get('bias', 0.0))
        return RiskModel()

    def _heuristic_score(self, features: dict) -> float:
        s = 0.0
        s += 0.4 * float(features.get('shortener_domain', 0))
        s += 0.3 * float(features.get('suspicious_tld', 0))
        s += 0.2 * float(features.get('is_ip', 0))
        s += 0.1 * float(features.get('contains_punycode', 0))
        s += 0.05 * float(features.get('keyword_hits', 0))
        s += 0.02 * float(features.get('subdomain_count', 0))
        s += 0.02 * float(features.get('path_entropy', 0))
        s += 0.25 * float(features.get('hosting_suspicious_domain', 0))
        s += 0.1 * float(features.get('random_subdomain_flag', 0))
        return s

    def predict_proba(self, features: dict) -> float:
        if self.booster and self.model_type and self.feature_names:
            vec = [float(features.get(n, 0.0)) for n in self.feature_names]
            if self.model_type == 'xgb':
                try:
                    import xgboost as xgb_lib
                    dmat = xgb_lib.DMatrix([vec])
                    p = float(self.booster.predict(dmat)[0])
                    return p
                except Exception:
                    pass
            if self.model_type == 'lgbm':
                try:
                    p = float(self.booster.predict([vec])[0])
                    return p
                except Exception:
                    pass
        if self.weights:
            s = self.bias
            for k, w in self.weights.items():
                s += w * float(features.get(k, 0.0))
            return 1.0 / (1.0 + math.exp(-s))
        s = self._heuristic_score(features)
        return 1.0 / (1.0 + math.exp(-s))


class Calibrator:
    def __init__(self, kind='identity', params=None):
        self.kind = kind
        self.params = params or {}

    @staticmethod
    def from_disk(model_dir: Path):
        cfg = model_dir / 'calibrator.json'
        if cfg.exists():
            data = json.loads(cfg.read_text(encoding='utf-8'))
            return Calibrator(kind=data.get('kind', 'identity'), params=data.get('params', {}))
        return Calibrator()

    def transform(self, scores):
        if isinstance(scores, (int, float)):
            return self._transform_one(float(scores))
        return [self._transform_one(float(s)) for s in scores]

    def _transform_one(self, s: float) -> float:
        if self.kind == 'platt':
            a = float(self.params.get('a', 1.0))
            b = float(self.params.get('b', 0.0))
            return 1.0 / (1.0 + math.exp(a * s + b))
        return max(0.0, min(1.0, s))
