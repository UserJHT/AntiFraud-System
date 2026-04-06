import json
from pathlib import Path


def _load_features(path: Path):
    items = []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        obj = json.loads(line)
        items.append(obj)
    return items


def _build_matrix(items):
    cols = [
        'length', 'host_length', 'path_length', 'param_count', 'segment_count',
        'subdomain_count', 'is_ip', 'contains_punycode', 'suspicious_tld',
        'shortener_domain', 'keyword_hits', 'path_entropy', 'url_entropy',
        'brand_impersonation_flag', 'random_subdomain_flag', 'hosting_suspicious_domain'
    ]
    X = []
    y = []
    for it in items:
        f = it['features']
        row = []
        for c in cols:
            if c == 'brand_impersonation_flag':
                row.append(1.0 if f.get('brand_impersonation') else 0.0)
            else:
                row.append(float(f.get(c, 0.0)))
        X.append(row)
        y.append(int(it['label']))
    return cols, X, y


def train_xgb(train_path: Path, val_path: Path, out_dir: Path):
    import xgboost as xgb
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items = _load_features(train_path)
    val_items = _load_features(val_path)
    cols, X_train, y_train = _build_matrix(train_items)
    _, X_val, y_val = _build_matrix(val_items)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    params = {'objective': 'binary:logistic', 'eval_metric': 'logloss', 'max_depth': 6, 'eta': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8}
    booster = xgb.train(params, dtrain, num_boost_round=200, evals=[(dval, 'val')])
    booster.save_model(str(out_dir / 'xgb_model.json'))
    (out_dir / 'gbdt_meta.json').write_text(json.dumps({'model_type': 'xgb', 'feature_names': cols}), encoding='utf-8')
    p = booster.predict(dval)
    return list(map(float, p)), y_val


def train_lgbm(train_path: Path, val_path: Path, out_dir: Path):
    import lightgbm as lgb
    out_dir.mkdir(parents=True, exist_ok=True)
    train_items = _load_features(train_path)
    val_items = _load_features(val_path)
    cols, X_train, y_train = _build_matrix(train_items)
    _, X_val, y_val = _build_matrix(val_items)
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    params = {'objective': 'binary', 'metric': 'binary_logloss', 'num_leaves': 31, 'learning_rate': 0.1, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1}
    booster = lgb.train(params, dtrain, num_boost_round=500, valid_sets=[dval], verbose_eval=False)
    booster.save_model(str(out_dir / 'lgb_model.txt'))
    (out_dir / 'gbdt_meta.json').write_text(json.dumps({'model_type': 'lgbm', 'feature_names': cols}), encoding='utf-8')
    p = booster.predict(X_val)
    return list(map(float, p)), y_val


def fit_platt(probs, labels, out_dir: Path):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    X = np.array(probs).reshape(-1, 1)
    y = np.array(labels).astype(int)
    lr = LogisticRegression(solver='liblinear')
    lr.fit(X, y)
    a = float(-lr.coef_[0][0])
    b = float(-lr.intercept_[0])
    (out_dir / 'calibrator.json').write_text(json.dumps({'kind': 'platt', 'params': {'a': a, 'b': b}}), encoding='utf-8')


def train_gbdt(train_path: Path, val_path: Path, out_dir: Path):
    try:
        probs, labels = train_xgb(train_path, val_path, out_dir)
    except Exception:
        probs, labels = train_lgbm(train_path, val_path, out_dir)
    fit_platt(probs, labels, out_dir)
