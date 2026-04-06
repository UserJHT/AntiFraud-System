import argparse
import json
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from .train import train_with_official_protocol
from .evaluate import evaluate_official_eval


def _report_paths():
    root = Path(__file__).resolve().parents[2]
    report_dir = root / "data" / "report" / "audio"
    report_dir.mkdir(parents=True, exist_ok=True)
    history_path = report_dir / "metrics_history.jsonl"
    plot_path = report_dir / "metrics_trend.png"
    return history_path, plot_path


def _append_metrics(history_path, args, eer, min_tdcf):
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": args.dataset_root,
        "save_path": args.save_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "device": args.device,
        "eval_mode": args.eval_mode,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma,
        "fusion_mode": args.fusion_mode,
        "save_metric": args.save_metric,
        "raw_model_name": args.raw_model_name,
        "feature_type": args.feature_type,
        "spec_channel_mode": args.spec_channel_mode,
        "n_lfcc": args.n_lfcc,
        "n_lfcc_filter": args.n_lfcc_filter,
        "cqt_n_bins": args.cqt_n_bins,
        "cqt_bins_per_octave": args.cqt_bins_per_octave,
        "cqt_fmin": args.cqt_fmin,
        "noise_prob": args.noise_prob,
        "reverb_prob": args.reverb_prob,
        "codec_prob": args.codec_prob,
        "noise_snr_db_min": args.noise_snr_db_min,
        "noise_snr_db_max": args.noise_snr_db_max,
        "rir_dir": args.rir_dir,
        "scene_noise_dir": args.scene_noise_dir,
        "scene_types": args.scene_types,
        "codec_formats": args.codec_formats,
        "eer": float(eer),
        "min_tdcf": float(min_tdcf),
    }
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_history(history_path):
    records = []
    if not history_path.exists():
        return records
    for line in history_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records


def _plot_metrics(records, plot_path):
    if not records:
        return
    x = list(range(1, len(records) + 1))
    eer_vals = [float(r.get("eer", 0.0)) for r in records]
    tdcf_vals = [float(r.get("min_tdcf", 0.0)) for r in records]
    plt.figure(figsize=(10, 5))
    plt.plot(x, eer_vals, marker="o", label="EER")
    plt.plot(x, tdcf_vals, marker="o", label="min-tDCF")
    plt.xlabel("Run Index")
    plt.ylabel("Metric Value")
    plt.title("Audio Evaluation Metrics Trend")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--save-path", default="models/audio/best_audio_model.pth")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-mode", choices=["strict", "robust"], default="strict")
    parser.add_argument("--loss-type", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--fusion-mode", choices=["concat", "gated"], default="concat")
    parser.add_argument("--save-metric", choices=["eer", "macro_f1"], default="macro_f1")
    parser.add_argument("--raw-model-name", default="facebook/wav2vec2-base")
    parser.add_argument("--feature-type", choices=["lfcc", "cqt"], default="cqt")
    parser.add_argument("--spec-channel-mode", choices=["base", "delta", "delta_delta"], default="delta_delta")
    parser.add_argument("--n-lfcc", type=int, default=64)
    parser.add_argument("--n-lfcc-filter", type=int, default=160)
    parser.add_argument("--cqt-n-bins", type=int, default=84)
    parser.add_argument("--cqt-bins-per-octave", type=int, default=12)
    parser.add_argument("--cqt-fmin", type=float, default=32.70319566257483)
    parser.add_argument("--noise-prob", type=float, default=0.5)
    parser.add_argument("--reverb-prob", type=float, default=0.3)
    parser.add_argument("--codec-prob", type=float, default=0.3)
    parser.add_argument("--noise-snr-db-min", type=float, default=5.0)
    parser.add_argument("--noise-snr-db-max", type=float, default=20.0)
    parser.add_argument("--rir-dir", default=None)
    parser.add_argument("--scene-noise-dir", default=None)
    parser.add_argument("--scene-types", default="office,street")
    parser.add_argument("--codec-formats", default="mulaw,alaw")
    parser.add_argument("--freeze-raw-backbone", action="store_true", help="Whether to freeze Wav2Vec2 backbone")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Number of steps for gradient accumulation")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    preprocess_config = {
        "feature_type": args.feature_type,
        "spec_channel_mode": args.spec_channel_mode,
        "n_lfcc": args.n_lfcc,
        "n_lfcc_filter": args.n_lfcc_filter,
        "cqt_n_bins": args.cqt_n_bins,
        "cqt_bins_per_octave": args.cqt_bins_per_octave,
        "cqt_fmin": args.cqt_fmin,
    }
    augment_config = {
        "noise_prob": args.noise_prob,
        "reverb_prob": args.reverb_prob,
        "codec_prob": args.codec_prob,
        "noise_snr_db_min": args.noise_snr_db_min,
        "noise_snr_db_max": args.noise_snr_db_max,
        "rir_dir": args.rir_dir,
        "scene_noise_dir": args.scene_noise_dir,
        "scene_types": args.scene_types,
        "codec_formats": args.codec_formats,
    }

    if not args.skip_train:
        train_with_official_protocol(
            dataset_root=args.dataset_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            save_path=args.save_path,
            num_workers=args.num_workers,
            loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        fusion_mode=args.fusion_mode,
        save_metric=args.save_metric,
        raw_model_name=args.raw_model_name,
        preprocess_config=preprocess_config,
        augment_config=augment_config,
        freeze_raw_backbone=args.freeze_raw_backbone,
        grad_accum_steps=args.grad_accum_steps,
    )

    eer, min_tdcf = evaluate_official_eval(
        dataset_root=args.dataset_root,
        model_path=args.save_path,
        batch_size=args.batch_size,
        device=args.device,
        num_workers=args.num_workers,
        eval_mode=args.eval_mode,
        fusion_mode=args.fusion_mode,
        raw_model_name=args.raw_model_name,
        preprocess_config=preprocess_config,
    )
    print(f"official_eval_eer={eer:.6f}")
    print(f"official_eval_min_tdcf={min_tdcf:.6f}")
    history_path, plot_path = _report_paths()
    _append_metrics(history_path, args, eer, min_tdcf)
    records = _load_history(history_path)
    _plot_metrics(records, plot_path)
    print(f"metrics_history={history_path}")
    print(f"metrics_trend_plot={plot_path}")


if __name__ == "__main__":
    main()
