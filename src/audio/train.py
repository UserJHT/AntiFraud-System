import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from contextlib import nullcontext
from .dataset import AudioDataset
from .model import DualPathwayModel
from .protocol import load_asvspoof2019_la_official
from .preprocess import build_spec_channels, build_spec_transform, sanitize_spectrogram, sanitize_waveform, resolve_preprocess_config
from .evaluate import compute_eer, compute_min_tdcf
import time


def _safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _compute_class_metrics(bb, bs, sb, ss):
    bonafide_precision = _safe_div(bb, bb + sb)
    bonafide_recall = _safe_div(bb, bb + bs)
    bonafide_f1 = _safe_div(2 * bonafide_precision * bonafide_recall, bonafide_precision + bonafide_recall)
    spoof_precision = _safe_div(ss, ss + bs)
    spoof_recall = _safe_div(ss, ss + sb)
    spoof_f1 = _safe_div(2 * spoof_precision * spoof_recall, spoof_precision + spoof_recall)
    macro_f1 = (bonafide_f1 + spoof_f1) / 2
    return {
        "bonafide_precision": bonafide_precision,
        "bonafide_recall": bonafide_recall,
        "bonafide_f1": bonafide_f1,
        "spoof_precision": spoof_precision,
        "spoof_recall": spoof_recall,
        "spoof_f1": spoof_f1,
        "macro_f1": macro_f1,
    }


def _build_class_weights(train_labels):
    total = len(train_labels)
    bonafide_count = sum(1 for x in train_labels if x == 0)
    spoof_count = sum(1 for x in train_labels if x == 1)
    if bonafide_count == 0 or spoof_count == 0:
        return torch.tensor([1.0, 1.0], dtype=torch.float32), bonafide_count, spoof_count
    weights = torch.tensor(
        [(total / (2 * bonafide_count)) ** 0.5, (total / (2 * spoof_count)) ** 0.5],
        dtype=torch.float32,
    )
    return weights, bonafide_count, spoof_count


def _resolve_device(device):
    if isinstance(device, torch.device):
        dev = device
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _resolve_loss_type(loss_type):
    value = str(loss_type).strip().lower()
    if value not in {"ce", "focal"}:
        raise ValueError(f"Unsupported loss_type: {loss_type}")
    return value


def _resolve_fusion_mode(fusion_mode):
    value = str(fusion_mode).strip().lower()
    if value not in {"concat", "gated"}:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
    return value


def _resolve_save_metric(save_metric):
    value = str(save_metric).strip().lower()
    if value not in {"macro_f1", "eer"}:
        raise ValueError(f"Unsupported save_metric: {save_metric}")
    return value


def _resolve_spec_in_channels(spec_channel_mode):
    if spec_channel_mode == "base":
        return 1
    if spec_channel_mode == "delta":
        return 2
    if spec_channel_mode == "delta_delta":
        return 3
    raise ValueError(f"Unsupported spec_channel_mode: {spec_channel_mode}")


def _compute_loss(outputs, labels, class_weights, loss_type="ce", focal_gamma=2.0):
    if loss_type == "ce":
        return F.cross_entropy(outputs, labels, weight=class_weights)
    ce = F.cross_entropy(outputs, labels, weight=class_weights, reduction="none")
    pt = torch.exp(-ce)
    focal = (1.0 - pt) ** focal_gamma * ce
    return focal.mean()


def train_model(train_files, train_labels, val_files, val_labels, 
                epochs=10, batch_size=32, lr=5e-5, device='cuda', save_path='best_audio_model.pth', num_workers=8, preprocess_config=None, loss_type='ce', focal_gamma=2.0, fusion_mode='concat', save_metric='macro_f1', augment_config=None, raw_model_name="facebook/wav2vec2-base", freeze_raw_backbone=True, grad_accum_steps=1):
    device = _resolve_device(device)
    use_cuda = device.type == "cuda"
    torch.backends.cudnn.benchmark = use_cuda
    preprocess_cfg = resolve_preprocess_config(preprocess_config)
    feature_type = preprocess_cfg["feature_type"]
    train_dataset = AudioDataset(train_files, train_labels, augment=True, augment_config=augment_config, feature_type=feature_type)
    val_dataset = AudioDataset(val_files, val_labels, augment=False, feature_type=feature_type)
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = True
    loss_type = _resolve_loss_type(loss_type)
    fusion_mode = _resolve_fusion_mode(fusion_mode)
    save_metric = _resolve_save_metric(save_metric)
    spec_channel_mode = preprocess_cfg["spec_channel_mode"]
    spec_in_channels = _resolve_spec_in_channels(spec_channel_mode)
    if feature_type == "lfcc":
        feature_cfg_text = f"n_lfcc={preprocess_cfg['n_lfcc']}, n_lfcc_filter={preprocess_cfg['n_lfcc_filter']}"
    elif feature_type == "cqt":
        feature_cfg_text = (
            f"cqt_n_bins={preprocess_cfg['cqt_n_bins']}, "
            f"cqt_bins_per_octave={preprocess_cfg['cqt_bins_per_octave']}, "
            f"cqt_fmin={preprocess_cfg['cqt_fmin']}"
        )
    else:
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    class_weights, bonafide_count, spoof_count = _build_class_weights(train_labels)
    class_weights = class_weights.to(device)
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    model = DualPathwayModel(
        num_classes=2,
        fusion_mode=fusion_mode,
        spec_in_channels=spec_in_channels,
        spec_feature_type=feature_type,
        raw_model_name=raw_model_name,
        sample_rate=preprocess_cfg["sample_rate"],
        freeze_raw_backbone=freeze_raw_backbone,
    ).to(device)
    spec_transform, post_transform = build_spec_transform(device, preprocess_config=preprocess_cfg)
    
    # 针对 Wav2Vec2 的微调策略：主干使用更小的学习率，头部使用默认学习率
    if not freeze_raw_backbone:
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if "raw_encoder.backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        optimizer = optim.Adam([
            {"params": backbone_params, "lr": lr * 0.1},
            {"params": head_params, "lr": lr}
        ])
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr)

    use_amp = True # 默认开启混合精度加速
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and use_amp)
    best_save_value = float("inf") if save_metric == "eer" else float("-inf")
    print(
        f"Train label distribution: bonafide={bonafide_count}, spoof={spoof_count} | "
        f"CE class weight [bonafide, spoof]=[{class_weights[0]:.4f}, {class_weights[1]:.4f}] | "
        f"Train sampling=shuffle | loss={loss_type} | focal_gamma={focal_gamma:.2f} | fusion={fusion_mode} | save_metric={save_metric} | raw_model={raw_model_name} (frozen={freeze_raw_backbone}) | feature_type={feature_type} ({feature_cfg_text}) | spec_channel_mode={spec_channel_mode} | grad_accum={grad_accum_steps} | AMP={'on' if scaler.is_enabled() else 'off'} | augment={augment_config if augment_config else 'default'}"
    )
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        valid_train_steps = 0
        correct = 0
        total = 0
        train_bb = 0
        train_bs = 0
        train_sb = 0
        train_ss = 0
        
        for i, (waveform, labels) in enumerate(train_loader):
            waveform = waveform.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)
            waveform = sanitize_waveform(waveform, preprocess_config=preprocess_cfg)
            if i == 0:
                optimizer.zero_grad()
            autocast_ctx = torch.amp.autocast("cuda", enabled=use_cuda and use_amp, dtype=amp_dtype) if use_cuda else nullcontext()
            with autocast_ctx:
                spec = post_transform(spec_transform(waveform))
                spec = sanitize_spectrogram(spec, preprocess_config=preprocess_cfg)
                spec = build_spec_channels(spec, preprocess_config=preprocess_cfg)
                outputs = model(waveform, spec)
                loss = _compute_loss(outputs, labels, class_weights, loss_type=loss_type, focal_gamma=focal_gamma)
                loss = loss / grad_accum_steps
            if not torch.isfinite(loss):
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], skip non-finite loss")
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                loss.backward()
                if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            
            running_loss += loss.item() * grad_accum_steps
            valid_train_steps += 1
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            train_bb += ((labels == 0) & (predicted == 0)).sum().item()
            train_bs += ((labels == 0) & (predicted == 1)).sum().item()
            train_sb += ((labels == 1) & (predicted == 0)).sum().item()
            train_ss += ((labels == 1) & (predicted == 1)).sum().item()
            
            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        train_acc = 100 * _safe_div(correct, total)
        train_loss = running_loss / valid_train_steps if valid_train_steps else float("nan")
        train_metrics = _compute_class_metrics(train_bb, train_bs, train_sb, train_ss)
        model.eval()
        val_loss = 0.0
        valid_val_steps = 0
        val_correct = 0
        val_total = 0
        val_bb = 0
        val_bs = 0
        val_sb = 0
        val_ss = 0
        val_score_true = []
        val_score_pred = []
        
        with torch.no_grad():
            for waveform, labels in val_loader:
                waveform = waveform.to(device, non_blocking=use_cuda)
                labels = labels.to(device, non_blocking=use_cuda)
                waveform = sanitize_waveform(waveform, preprocess_config=preprocess_cfg)
                autocast_ctx = torch.amp.autocast("cuda", enabled=use_cuda and use_amp, dtype=amp_dtype) if use_cuda else nullcontext()
                with autocast_ctx:
                    spec = post_transform(spec_transform(waveform))
                    spec = sanitize_spectrogram(spec, preprocess_config=preprocess_cfg)
                    spec = build_spec_channels(spec, preprocess_config=preprocess_cfg)
                    outputs = model(waveform, spec)
                    loss = _compute_loss(outputs, labels, class_weights, loss_type=loss_type, focal_gamma=focal_gamma)
                if not torch.isfinite(loss):
                    continue
                
                val_loss += loss.item()
                valid_val_steps += 1
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                val_bb += ((labels == 0) & (predicted == 0)).sum().item()
                val_bs += ((labels == 0) & (predicted == 1)).sum().item()
                val_sb += ((labels == 1) & (predicted == 0)).sum().item()
                val_ss += ((labels == 1) & (predicted == 1)).sum().item()
                scores = torch.softmax(outputs, dim=1)[:, 1]
                if torch.isfinite(scores).all():
                    val_score_true.extend(labels.cpu().numpy())
                    val_score_pred.extend(scores.cpu().float().numpy())
        
        val_acc = 100 * _safe_div(val_correct, val_total)
        val_loss = val_loss / valid_val_steps if valid_val_steps else float("nan")
        val_metrics = _compute_class_metrics(val_bb, val_bs, val_sb, val_ss)
        val_eer, _ = compute_eer(val_score_true, val_score_pred)
        val_min_tdcf = compute_min_tdcf(val_score_true, val_score_pred)
        
        print(f"Epoch [{epoch+1}/{epochs}] Summary:")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Train CM [rows=true, cols=pred | bonafide, spoof]: [[{train_bb}, {train_bs}], [{train_sb}, {train_ss}]]")
        print(
            f"Train Bonafide P/R/F1: {train_metrics['bonafide_precision']:.4f}/{train_metrics['bonafide_recall']:.4f}/{train_metrics['bonafide_f1']:.4f} | "
            f"Spoof P/R/F1: {train_metrics['spoof_precision']:.4f}/{train_metrics['spoof_recall']:.4f}/{train_metrics['spoof_f1']:.4f} | "
            f"Macro-F1: {train_metrics['macro_f1']:.4f}"
        )
        print(f"Val CM [rows=true, cols=pred | bonafide, spoof]: [[{val_bb}, {val_bs}], [{val_sb}, {val_ss}]]")
        print(
            f"Val Bonafide P/R/F1: {val_metrics['bonafide_precision']:.4f}/{val_metrics['bonafide_recall']:.4f}/{val_metrics['bonafide_f1']:.4f} | "
            f"Spoof P/R/F1: {val_metrics['spoof_precision']:.4f}/{val_metrics['spoof_recall']:.4f}/{val_metrics['spoof_f1']:.4f} | "
            f"Macro-F1: {val_metrics['macro_f1']:.4f}"
        )
        print(f"Val EER: {val_eer:.4f}, Val min-tDCF: {val_min_tdcf:.4f}")
        print(f"Time: {time.time() - start_time:.2f}s")
        
        current_save_value = val_eer if save_metric == "eer" else val_metrics["macro_f1"]
        if save_metric == "eer":
            should_save = torch.isfinite(torch.tensor(current_save_value)).item() and current_save_value < best_save_value
        else:
            should_save = current_save_value > best_save_value
        if should_save:
            best_save_value = current_save_value
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            if save_metric == "eer":
                print(f"Saved best model with val_eer: {best_save_value:.4f} (val_min_tdcf={val_min_tdcf:.4f}, val_acc={val_acc:.2f}%)")
            else:
                print(f"Saved best model with val_macro_f1: {best_save_value:.4f} (val_acc={val_acc:.2f}%)")

    return model


def train_with_official_protocol(
    dataset_root,
    epochs=10,
    batch_size=32,
    lr=5e-5,
    device='cuda',
    save_path='best_audio_model.pth',
    num_workers=8,
    preprocess_config=None,
    augment_config=None,
    loss_type='ce',
    focal_gamma=2.0,
    fusion_mode='concat',
    save_metric='macro_f1',
    raw_model_name="facebook/wav2vec2-base",
    freeze_raw_backbone=True,
    grad_accum_steps=1,
):
    splits = load_asvspoof2019_la_official(dataset_root)
    return train_model(
        train_files=splits.train.files,
        train_labels=splits.train.labels,
        val_files=splits.dev.files,
        val_labels=splits.dev.labels,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        save_path=save_path,
        num_workers=num_workers,
        preprocess_config=preprocess_config,
        augment_config=augment_config,
        loss_type=loss_type,
        focal_gamma=focal_gamma,
        fusion_mode=fusion_mode,
        save_metric=save_metric,
        raw_model_name=raw_model_name,
        freeze_raw_backbone=freeze_raw_backbone,
        grad_accum_steps=grad_accum_steps,
    )
