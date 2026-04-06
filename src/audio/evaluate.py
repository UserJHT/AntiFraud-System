import torch
import numpy as np
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
import io
from contextlib import nullcontext
from torch.utils.data import DataLoader
from .dataset import AudioDataset
from .model import DualPathwayModel
from .protocol import load_asvspoof2019_la_official
from .preprocess import build_spec_channels, build_spec_transform, resolve_preprocess_config, sanitize_scores, sanitize_spectrogram, sanitize_waveform


def _resolve_device(device):
    if isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _resolve_eval_mode(eval_mode):
    mode = str(eval_mode).strip().lower()
    if mode not in {"strict", "robust"}:
        raise ValueError(f"Unsupported eval_mode: {eval_mode}")
    return mode


def _resolve_fusion_mode(fusion_mode):
    mode = str(fusion_mode).strip().lower()
    if mode not in {"concat", "gated"}:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
    return mode


def _resolve_spec_in_channels(spec_channel_mode):
    if spec_channel_mode == "base":
        return 1
    if spec_channel_mode == "delta":
        return 2
    if spec_channel_mode == "delta_delta":
        return 3
    raise ValueError(f"Unsupported spec_channel_mode: {spec_channel_mode}")


def compute_eer(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[finite_mask]
    y_score = y_score[finite_mask]
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    return eer, eer_threshold

def compute_min_tdcf(y_true, y_score, p_target=0.01, c_miss=1, c_fa=1):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    finite_mask = np.isfinite(y_true) & np.isfinite(y_score)
    y_true = y_true[finite_mask]
    y_score = y_score[finite_mask]
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1 - tpr
    
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    min_dcf = np.min(dcf)
    return min_dcf

def visualize_saliency(model, waveform, spec, label=None, save_path=None):
    """
    Generate and visualize saliency map for the spectrogram input.
    """
    model.eval()
    spec.requires_grad_()
    
    if waveform.dim() == 2:
        waveform = waveform.unsqueeze(0)
    if spec.dim() == 2:
        spec = spec.unsqueeze(0).unsqueeze(0)
    elif spec.dim() == 3:
        spec = spec.unsqueeze(0)
        
    output = model(waveform, spec)
    
    if label is None:
        label = output.argmax(dim=1).item()
        
    score = output[0, label]
    score.backward()
    
    saliency, _ = torch.max(spec.grad.data.abs(), dim=1)
    saliency = saliency.squeeze().cpu().numpy()
    
    plt.figure(figsize=(10, 5))
    plt.imshow(saliency, aspect='auto', cmap='hot', origin='lower')
    plt.title(f'Saliency Map for Class {label}')
    plt.colorbar()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        plt.close()
        return buf

def evaluate_model(model, test_loader, device='cuda', eval_mode='strict', preprocess_config=None):
    device = _resolve_device(device)
    eval_mode = _resolve_eval_mode(eval_mode)
    preprocess_cfg = resolve_preprocess_config(preprocess_config)
    use_cuda = device.type == "cuda"
    spec_transform, post_transform = build_spec_transform(device, preprocess_config=preprocess_cfg)
    use_amp = False
    model.eval()
    y_true = []
    y_score = []
    
    with torch.no_grad():
        for waveform, labels in test_loader:
            waveform = waveform.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            if eval_mode == "robust":
                waveform = sanitize_waveform(waveform, preprocess_config=preprocess_cfg)
            elif not torch.isfinite(waveform).all():
                raise RuntimeError("strict eval failed: non-finite waveform")
            autocast_ctx = torch.amp.autocast("cuda", enabled=use_cuda and use_amp, dtype=torch.bfloat16) if use_cuda else nullcontext()
            with autocast_ctx:
                spec = post_transform(spec_transform(waveform))
                if eval_mode == "robust":
                    spec = sanitize_spectrogram(spec, preprocess_config=preprocess_cfg)
                elif not torch.isfinite(spec).all():
                    raise RuntimeError("strict eval failed: non-finite spectrogram")
                spec = build_spec_channels(spec, preprocess_config=preprocess_cfg)
                outputs = model(waveform, spec)
            if not torch.isfinite(outputs).all():
                if eval_mode == "strict":
                    raise RuntimeError("strict eval failed: non-finite model outputs")
                continue
            scores = torch.softmax(outputs, dim=1)[:, 1]
            if eval_mode == "robust":
                scores = sanitize_scores(scores, preprocess_config=preprocess_cfg)
            elif not torch.isfinite(scores).all():
                raise RuntimeError("strict eval failed: non-finite scores")
            
            y_true.extend(labels.cpu().numpy())
            y_score.extend(scores.cpu().numpy())
            
    eer, threshold = compute_eer(y_true, y_score)
    min_tdcf = compute_min_tdcf(y_true, y_score)
    
    print(f"[{eval_mode}] EER: {eer:.4f}")
    print(f"[{eval_mode}] min-tDCF: {min_tdcf:.4f}")
    
    return eer, min_tdcf


def evaluate_official_eval(dataset_root, model_path, batch_size=32, device='cuda', num_workers=8, eval_mode='strict', preprocess_config=None, fusion_mode='concat', raw_model_name="facebook/wav2vec2-base"):
    device = _resolve_device(device)
    fusion_mode = _resolve_fusion_mode(fusion_mode)
    preprocess_cfg = resolve_preprocess_config(preprocess_config)
    feature_type = preprocess_cfg["feature_type"]
    spec_in_channels = _resolve_spec_in_channels(preprocess_cfg["spec_channel_mode"])
    splits = load_asvspoof2019_la_official(dataset_root)
    test_dataset = AudioDataset(splits.eval.files, splits.eval.labels, augment=False, feature_type=feature_type)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda")
    model = DualPathwayModel(
        num_classes=2,
        fusion_mode=fusion_mode,
        spec_in_channels=spec_in_channels,
        spec_feature_type=feature_type,
        raw_model_name=raw_model_name,
        sample_rate=preprocess_cfg["sample_rate"],
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    return evaluate_model(model, test_loader, device=device, eval_mode=eval_mode, preprocess_config=preprocess_cfg)
