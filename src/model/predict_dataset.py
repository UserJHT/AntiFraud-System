import json
from pathlib import Path

from .pipeline import RiskModel, Calibrator


def score_features_jsonl(in_path: Path, out_path: Path, model_dir: Path):
    model = RiskModel.from_disk(model_dir)
    calibrator = Calibrator.from_disk(model_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as wf:
        for line in in_path.read_text(encoding='utf-8').splitlines():
            obj = json.loads(line)
            feats = obj['features']
            raw = model.predict_proba(feats)
            prob = float(calibrator.transform(raw))
            wf.write(json.dumps({'url': obj['url'], 'label': int(obj['label']), 'probability': prob}, ensure_ascii=False) + "\n")

