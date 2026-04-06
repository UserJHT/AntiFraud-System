import json
from pathlib import Path
from collections import Counter
from src.model.pipeline import RiskModel, Calibrator
from src.service.detect import map_level, _load_thresholds

def load_jsonl(path: Path):
    items = []
    if not path.exists():
        return items
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            items.append(json.loads(line))
        except:
            continue
    return items

def analyze_errors(items, model, calibrator, t_high, t_med):
    fp = []
    fn = []
    
    for it in items:
        url = it.get('url', '')
        label = int(it.get('label', 0))
        feats = it.get('features', {})

        score = model.predict_proba(feats)
        prob = float(calibrator.transform(score))
        level = map_level(prob, t_high, t_med)

        pred_pos = 1 if level in ('High', 'Medium') else 0
        
        if label == 0 and pred_pos == 1:
            fp.append(it)
        elif label == 1 and pred_pos == 0:
            fn.append(it)
            
    return fp, fn

def summarize_feats(items, top_k=5):
    stats = Counter()
    total = len(items)
    if total == 0:
        return "No samples"

    bin_feats = ['shortener_domain', 'suspicious_tld', 'is_ip', 'contains_punycode', 
                 'brand_impersonation_flag', 'random_subdomain_flag', 'hosting_suspicious_domain']
    
    report = []
    for f in bin_feats:
        count = sum(1 for it in items if float(it['features'].get(f, 0)) > 0)
        if count > 0:
            stats[f] = count
            report.append(f"- {f}: {count}/{total} ({count/total:.1%})")

    kw_hits = sum(1 for it in items if float(it['features'].get('keyword_hits', 0)) > 0)
    if kw_hits > 0:
        report.append(f"- keyword_hits > 0: {kw_hits}/{total} ({kw_hits/total:.1%})")
        
    return "\n".join(report)

def main():
    root = Path(__file__).resolve().parents[2]
    model_dir = root / 'models'
    val_feat_path = root / 'data' / 'feature' / 'val.jsonl'
    report_path = root / 'data' / 'report' / 'misclassification_report.txt'

    model = RiskModel.from_disk(model_dir)
    calibrator = Calibrator.from_disk(model_dir)
    t_high, t_med = _load_thresholds(model_dir)

    items = load_jsonl(val_feat_path)
    if not items:
        print("No validation data found.")
        return

    fp, fn = analyze_errors(items, model, calibrator, t_high, t_med)
    
    lines = [
        "# Misclassification Analysis Report",
        f"Validation Samples: {len(items)}",
        f"Thresholds: High={t_high}, Medium={t_med}",
        "",
        f"## False Positives (FP): {len(fp)}",
        "Normal URLs misclassified as High/Medium risk.",
        "Common features in FP:",
        summarize_feats(fp),
        "",
        "### FP Examples:",
    ]
    for it in fp[:5]:
        lines.append(f"- {it['url']} (prob={it.get('probability', 'N/A')})")
        
    lines.extend([
        "",
        f"## False Negatives (FN): {len(fn)}",
        "Phishing URLs misclassified as Low risk.",
        "Common features in FN (potential missing rules):",
        summarize_feats(fn),
        "",
        "### FN Examples:",
    ])
    for it in fn[:5]:
        lines.append(f"- {it['url']}")
        
    report_path.write_text("\n".join(lines), encoding='utf-8')
    print(f"Report saved to {report_path}")

if __name__ == '__main__':
    main()
