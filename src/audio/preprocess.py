import torch
import torchaudio.transforms as T
import torchaudio.functional as AF
import numpy as np
try:
    import librosa
except Exception:
    librosa = None


DEFAULT_PREPROCESS_CONFIG = {
    "feature_type": "cqt",
    "spec_channel_mode": "delta_delta",
    "sample_rate": 16000,
    "n_fft": 1024,
    "win_length": None,
    "hop_length": 512,
    "n_lfcc": 64,
    "n_lfcc_filter": 160,
    "cqt_bins_per_octave": 12,
    "cqt_n_bins": 84,
    "cqt_fmin": 32.70319566257483,
    "power": 2.0,
    "top_db": 80.0,
    "waveform_nan": 0.0,
    "waveform_posinf": 1.0,
    "waveform_neginf": -1.0,
    "waveform_min": -1.0,
    "waveform_max": 1.0,
    "spec_nan": 0.0,
    "spec_posinf": 0.0,
    "spec_neginf": -80.0,
    "score_nan": 0.5,
    "score_posinf": 1.0,
    "score_neginf": 0.0,
    "score_min": 0.0,
    "score_max": 1.0,
}


def resolve_preprocess_config(preprocess_config=None):
    cfg = dict(DEFAULT_PREPROCESS_CONFIG)
    if preprocess_config is not None:
        cfg.update(preprocess_config)
    return cfg


def _resolve_feature_type(feature_type):
    value = str(feature_type).strip().lower()
    if value not in {"lfcc", "cqt"}:
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    return value


class LibrosaCQTTransform(torch.nn.Module):
    def __init__(self, sample_rate, hop_length, fmin, n_bins, bins_per_octave, power):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.fmin = float(fmin)
        self.n_bins = int(n_bins)
        self.bins_per_octave = int(bins_per_octave)
        self.power = float(power)

    def forward(self, waveform):
        if librosa is None:
            raise RuntimeError("librosa is required for CQT feature_type")
        if waveform.dim() == 1:
            mono = waveform.unsqueeze(0)
        elif waveform.dim() == 2:
            mono = waveform
        elif waveform.dim() == 3 and waveform.size(1) == 1:
            mono = waveform[:, 0]
        else:
            raise ValueError(f"Unsupported waveform shape for CQT: {tuple(waveform.shape)}")
        specs = []
        for i in range(mono.size(0)):
            sample = mono[i].detach().to("cpu").numpy()
            cqt = librosa.cqt(
                sample,
                sr=self.sample_rate,
                hop_length=self.hop_length,
                fmin=self.fmin,
                n_bins=self.n_bins,
                bins_per_octave=self.bins_per_octave,
            )
            magnitude = np.abs(cqt).astype(np.float32)
            if self.power != 1.0:
                magnitude = (magnitude ** self.power).astype(np.float32)
            specs.append(torch.from_numpy(magnitude))
        return torch.stack(specs, dim=0).unsqueeze(1).to(waveform.device)


def _resolve_spec_channel_mode(spec_channel_mode):
    value = str(spec_channel_mode).strip().lower()
    if value not in {"base", "delta", "delta_delta"}:
        raise ValueError(f"Unsupported spec_channel_mode: {spec_channel_mode}")
    return value


def build_spec_transform(device, preprocess_config=None):
    cfg = resolve_preprocess_config(preprocess_config)
    feature_type = _resolve_feature_type(cfg["feature_type"])
    if feature_type == "cqt":
        spec_transform = LibrosaCQTTransform(
            sample_rate=cfg["sample_rate"],
            hop_length=cfg["hop_length"],
            fmin=cfg["cqt_fmin"],
            n_bins=cfg["cqt_n_bins"],
            bins_per_octave=cfg["cqt_bins_per_octave"],
            power=cfg["power"],
        )
        post_transform = T.AmplitudeToDB(stype="power", top_db=cfg["top_db"]).to(device)
        return spec_transform, post_transform
    spec_transform = T.LFCC(
        sample_rate=cfg["sample_rate"],
        n_filter=cfg["n_lfcc_filter"],
        n_lfcc=cfg["n_lfcc"],
        speckwargs={
            "n_fft": cfg["n_fft"],
            "win_length": cfg["win_length"],
            "hop_length": cfg["hop_length"],
            "power": cfg["power"],
        },
        log_lf=True,
    ).to(device)
    return spec_transform, torch.nn.Identity().to(device)


def build_spec_channels(spec, preprocess_config=None):
    cfg = resolve_preprocess_config(preprocess_config)
    spec_channel_mode = _resolve_spec_channel_mode(cfg["spec_channel_mode"])
    if spec_channel_mode == "base":
        return spec
    if spec.dim() == 4:
        if spec.size(1) == 1:
            base_spec = spec[:, 0]
        else:
            if spec_channel_mode == "delta" and spec.size(1) == 2:
                return spec
            if spec_channel_mode == "delta_delta" and spec.size(1) == 3:
                return spec
            raise ValueError(f"Unsupported spec channel shape: {tuple(spec.shape)}")
    elif spec.dim() == 3:
        base_spec = spec
    else:
        raise ValueError(f"Unsupported spectrogram shape: {tuple(spec.shape)}")
    delta = AF.compute_deltas(base_spec)
    if spec_channel_mode == "delta":
        return torch.stack([base_spec, delta], dim=1)
    delta2 = AF.compute_deltas(delta)
    return torch.stack([base_spec, delta, delta2], dim=1)


def sanitize_waveform(waveform, preprocess_config=None):
    cfg = resolve_preprocess_config(preprocess_config)
    waveform = torch.nan_to_num(
        waveform,
        nan=cfg["waveform_nan"],
        posinf=cfg["waveform_posinf"],
        neginf=cfg["waveform_neginf"],
    )
    return waveform.clamp_(cfg["waveform_min"], cfg["waveform_max"])


def sanitize_spectrogram(spec, preprocess_config=None):
    cfg = resolve_preprocess_config(preprocess_config)
    return torch.nan_to_num(
        spec,
        nan=cfg["spec_nan"],
        posinf=cfg["spec_posinf"],
        neginf=cfg["spec_neginf"],
    )


def sanitize_scores(scores, preprocess_config=None):
    cfg = resolve_preprocess_config(preprocess_config)
    scores = torch.nan_to_num(
        scores,
        nan=cfg["score_nan"],
        posinf=cfg["score_posinf"],
        neginf=cfg["score_neginf"],
    )
    return scores.clamp_(cfg["score_min"], cfg["score_max"])
