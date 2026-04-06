import json
from pathlib import Path


def read_json(path: Path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return {}


def fmt_metrics(name: str, block: dict):
    if not block:
        return f"## {name}\n无数据\n"
    hv = block.get('high', {})
    mv = block.get('medium', {})
    lines = [
        f"## {name}",
        f"- High: precision={hv.get('precision', 0):.6f}, recall={hv.get('recall', 0):.6f}, f1={hv.get('f1', 0):.6f}, accuracy={hv.get('accuracy', 0):.6f}",
        f"- Medium: precision={mv.get('precision', 0):.6f}, recall={mv.get('recall', 0):.6f}, f1={mv.get('f1', 0):.6f}, accuracy={mv.get('accuracy', 0):.6f}"
    ]
    return "\n".join(lines) + "\n"


def main():
    root = Path(__file__).resolve().parents[2]
    report_dir = root / 'data' / 'report'
    metrics = read_json(report_dir / 'metrics.json')
    test_metrics = read_json(report_dir / 'test_metrics.json')
    thresholds = metrics.get('thresholds', {})
    val_block = metrics.get('validation', {})
    test_block = test_metrics.get('test', {})
    lines = []
    lines.append(f"# URL Detection evaluate report")
    lines.append(f"\n**threshold**\n- high={thresholds.get('high', 0)}\n- medium={thresholds.get('medium', 0)}\n")
    lines.append(fmt_metrics('Validation', val_block))
    lines.append(fmt_metrics('Test', test_block))
    pr_val = report_dir / 'pr_curve_val.png'
    rel_val = report_dir / 'reliability_val.png'
    pr_test = report_dir / 'pr_curve_test.png'
    rel_test = report_dir / 'reliability_test.png'
    if pr_val.exists():
        lines.append(f"![PR Curve - Validation]({pr_val.name})\n")
    if rel_val.exists():
        lines.append(f"![Reliability - Validation]({rel_val.name})\n")
    if pr_test.exists():
        lines.append(f"![PR Curve - Test]({pr_test.name})\n")
    if rel_test.exists():
        lines.append(f"![Reliability - Test]({rel_test.name})\n")
    out_path = report_dir / 'summary.md'
    out_path.write_text("\n".join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()

