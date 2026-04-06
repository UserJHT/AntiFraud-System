import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import shap
from src.model.pipeline import RiskModel

def load_data(jsonl_path: Path):
    items = []
    if not jsonl_path.exists():
        return [], []
    for line in jsonl_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            items.append(json.loads(line))
        except:
            continue
    return items

def main():
    root = Path(__file__).resolve().parents[2]
    model_dir = root / 'models'
    val_feat_path = root / 'data' / 'feature' / 'val.jsonl'
    
    # Load model
    model = RiskModel.from_disk(model_dir)
    if not model.booster or not model.feature_names:
        print("No GBDT model found, skipping SHAP summary.")
        return

    # Load validation features
    items = load_data(val_feat_path)
    if not items:
        print("No validation data found.")
        return
        
    # Prepare matrix (limit to 1000 samples for speed)
    sample_items = items[:1000]
    X = []
    for it in sample_items:
        feats = it.get('features', {})
        vec = [float(feats.get(n, 0.0)) for n in model.feature_names]
        X.append(vec)
    X = np.array(X)

    explainer = shap.TreeExplainer(model.booster)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, feature_names=model.feature_names, show=False)
    
    out_path = root / 'data' / 'report' / 'shap_summary.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches='tight', dpi=150)
    plt.close()
    print(f"SHAP summary plot saved to {out_path}")

if __name__ == '__main__':
    main()
