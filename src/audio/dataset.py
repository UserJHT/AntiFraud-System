import torch
import torchaudio
import torchaudio.transforms as T
import random
import math
from pathlib import Path
from torch.utils.data import Dataset

def _resolve_feature_type(feature_type):
    value = str(feature_type).strip().lower()
    if value not in {"lfcc", "cqt"}:
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    return value

class AudioAugmentor:
    def __init__(self, sample_rate=16000, config=None):
        self.sample_rate = sample_rate
        cfg = config or {}
        self.noise_prob = float(cfg.get("noise_prob", 0.5))
        self.reverb_prob = float(cfg.get("reverb_prob", 0.3))
        self.codec_prob = float(cfg.get("codec_prob", 0.3))
        self.noise_snr_db_min = float(cfg.get("noise_snr_db_min", 5.0))
        self.noise_snr_db_max = float(cfg.get("noise_snr_db_max", 20.0))
        self.rir_dir = cfg.get("rir_dir")
        self.scene_noise_dir = cfg.get("scene_noise_dir")
        self.scene_types = self._parse_scene_types(cfg.get("scene_types", ["office", "street"]))
        self.codec_formats = self._parse_codec_formats(cfg.get("codec_formats", ["mulaw", "alaw"]))
        self.rir_paths = self._collect_audio_paths(self.rir_dir) if self.rir_dir else []
        self.scene_noise_paths = self._collect_scene_noise_paths(self.scene_noise_dir, self.scene_types) if self.scene_noise_dir else {}
        self.log_a = math.log(87.6)

    def _parse_scene_types(self, scene_types):
        if isinstance(scene_types, str):
            items = [x.strip().lower() for x in scene_types.split(",") if x.strip()]
            return items if items else ["office", "street"]
        if isinstance(scene_types, (list, tuple)):
            items = [str(x).strip().lower() for x in scene_types if str(x).strip()]
            return items if items else ["office", "street"]
        return ["office", "street"]

    def _parse_codec_formats(self, codec_formats):
        if isinstance(codec_formats, str):
            items = [x.strip().lower() for x in codec_formats.split(",") if x.strip()]
            return items if items else ["mulaw", "alaw"]
        if isinstance(codec_formats, (list, tuple)):
            items = [str(x).strip().lower() for x in codec_formats if str(x).strip()]
            return items if items else ["mulaw", "alaw"]
        return ["mulaw", "alaw"]

    def _collect_audio_paths(self, root_dir):
        root = Path(root_dir)
        if not root.exists():
            return []
        exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
        return [str(p) for p in root.rglob("*") if p.suffix.lower() in exts and p.is_file()]

    def _collect_scene_noise_paths(self, root_dir, scene_types):
        root = Path(root_dir)
        if not root.exists():
            return {}
        scene_map = {}
        for scene in scene_types:
            scene_dir = root / scene
            if not scene_dir.exists():
                continue
            paths = self._collect_audio_paths(scene_dir)
            if paths:
                scene_map[scene] = paths
        return scene_map

    def _load_audio_mono(self, file_path):
        waveform, sr = torchaudio.load(file_path)
        if sr != self.sample_rate:
            waveform = T.Resample(sr, self.sample_rate)(waveform)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return waveform

    def _random_crop_or_pad(self, waveform, target_len):
        current_len = waveform.shape[-1]
        if current_len > target_len:
            start = random.randint(0, current_len - target_len)
            return waveform[..., start:start + target_len]
        if current_len < target_len:
            pad_len = target_len - current_len
            return torch.nn.functional.pad(waveform, (0, pad_len))
        return waveform

    def add_noise(self, waveform):
        target_len = waveform.shape[-1]
        available_scenes = [scene for scene, paths in self.scene_noise_paths.items() if paths]
        if not available_scenes:
            noise_level = 0.005
            noise = torch.randn_like(waveform) * noise_level
            return torch.clamp(waveform + noise, -1.0, 1.0)
        scene = random.choice(available_scenes)
        noise_path = random.choice(self.scene_noise_paths[scene])
        try:
            noise = self._load_audio_mono(noise_path)
        except Exception:
            noise = torch.randn_like(waveform) * 0.005
            return torch.clamp(waveform + noise, -1.0, 1.0)
        noise = self._random_crop_or_pad(noise, target_len).to(waveform.device)
        noise = noise - noise.mean(dim=-1, keepdim=True)
        signal_power = torch.mean(waveform.pow(2), dim=-1, keepdim=True).clamp_min(1e-12)
        noise_power = torch.mean(noise.pow(2), dim=-1, keepdim=True).clamp_min(1e-12)
        snr_db = random.uniform(self.noise_snr_db_min, self.noise_snr_db_max)
        scale = torch.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10.0))))
        mixed = waveform + noise * scale
        return torch.clamp(mixed, -1.0, 1.0)

    def add_reverb(self, waveform):
        if not self.rir_paths:
            return waveform
        rir_path = random.choice(self.rir_paths)
        try:
            rir = self._load_audio_mono(rir_path)
        except Exception:
            return waveform
        rir = rir.to(waveform.device)
        rir = rir - rir.mean(dim=-1, keepdim=True)
        rir = rir / rir.abs().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        x = waveform.unsqueeze(0)
        k = rir.flip(-1).unsqueeze(0)
        y = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (rir.shape[-1] - 1, 0)), k)
        y = y.squeeze(0)
        out = 0.8 * waveform + 0.2 * y
        return torch.clamp(out, -1.0, 1.0)

    def _apply_alaw(self, waveform, quantization_channels=256):
        x = torch.clamp(waveform, -1.0, 1.0)
        abs_x = torch.abs(x)
        denom = 1.0 + self.log_a
        compressed_abs = torch.where(
            abs_x < (1.0 / 87.6),
            (87.6 * abs_x) / denom,
            (1.0 + torch.log(87.6 * abs_x + 1e-12)) / denom,
        )
        compressed = torch.sign(x) * compressed_abs
        qmax = float(quantization_channels - 1)
        encoded = torch.round((compressed + 1.0) * 0.5 * qmax)
        decoded = (encoded / qmax) * 2.0 - 1.0
        abs_decoded = torch.abs(decoded)
        threshold = 1.0 / denom
        expanded_abs = torch.where(
            abs_decoded < threshold,
            abs_decoded * denom / 87.6,
            torch.exp(abs_decoded * denom - 1.0) / 87.6,
        )
        expanded = torch.sign(decoded) * expanded_abs
        return torch.clamp(expanded, -1.0, 1.0)

    def apply_codec(self, waveform, format="mulaw"):
        if format == "mulaw":
            encoder = T.MuLawEncoding(quantization_channels=256)
            decoder = T.MuLawDecoding(quantization_channels=256)
            return decoder(encoder(waveform))
        if format == "alaw":
            return self._apply_alaw(waveform, quantization_channels=256)
        return waveform

    def __call__(self, waveform):
        if random.random() < self.noise_prob:
            waveform = self.add_noise(waveform)
        if random.random() < self.reverb_prob:
            waveform = self.add_reverb(waveform)
        if random.random() < self.codec_prob:
            codec_format = random.choice(self.codec_formats)
            waveform = self.apply_codec(waveform, format=codec_format)
        return waveform

class AudioDataset(Dataset):
    def __init__(self, file_list, labels=None, max_len=64000, sample_rate=16000, augment=False, augment_config=None, feature_type="cqt"):
        """
        Args:
            file_list (list): List of audio file paths.
            labels (list, optional): List of labels (0 for bonafide, 1 for spoof).
            max_len (int): Max length of waveform in samples (4s * 16k = 64000).
            sample_rate (int): Target sample rate.
            augment (bool): Whether to apply augmentation.
        """
        self.file_list = file_list
        self.labels = labels
        self.max_len = max_len
        self.sample_rate = sample_rate
        self.augment = augment
        self.feature_type = _resolve_feature_type(feature_type)
        self.augmentor = AudioAugmentor(sample_rate, config=augment_config)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        
        try:
            waveform, sr = torchaudio.load(file_path)
        except Exception as e:
            # Handle missing or corrupted files
            # print(f"Error loading {file_path}: {e}")
            waveform = torch.zeros(1, self.max_len)
            sr = self.sample_rate

        # Resample if necessary
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # Mix to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # Truncate or Pad
        if waveform.shape[1] > self.max_len:
            start = random.randint(0, waveform.shape[1] - self.max_len) if self.augment else 0
            waveform = waveform[:, start:start+self.max_len]
        else:
            padding = self.max_len - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        # Augmentation
        if self.augment:
            waveform = self.augmentor(waveform)

        if self.labels is not None:
            label = self.labels[idx]
            return waveform, torch.tensor(label, dtype=torch.long)
        else:
            return waveform
