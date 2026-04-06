import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

def _resolve_feature_type(feature_type):
    value = str(feature_type).strip().lower()
    if value not in {"lfcc", "cqt"}:
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    return value

class SincConv(nn.Module):
    """
    Sinc-based convolution layer for raw waveform processing.
    """
    def __init__(self, out_channels, kernel_size, sample_rate=16000, in_channels=1, stride=1, padding=0, dilation=1, bias=False, groups=1, min_low_hz=50, min_band_hz=50):
        super(SincConv, self).__init__()

        if in_channels != 1:
            msg = "SincConv only support one input channel (here, in_channels = {%i})" % (in_channels)
            raise ValueError(msg)

        self.out_channels = out_channels
        self.kernel_size = kernel_size

        if kernel_size % 2 == 0:
            self.kernel_size = self.kernel_size + 1

        self.stride = stride
        self.padding = padding
        self.dilation = dilation

        if bias:
            raise ValueError('SincConv does not support bias.')
        if groups > 1:
            raise ValueError('SincConv does not support groups.')

        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # Initialize filterbanks
        self.low_hz_ = nn.Parameter(torch.Tensor(out_channels).view(-1, 1))
        self.band_hz_ = nn.Parameter(torch.Tensor(out_channels).view(-1, 1))

        # Hamming window
        n_lin = torch.linspace(0, (self.kernel_size / 2) - 1, steps=int((self.kernel_size / 2)))
        self.window_ = 0.54 - 0.46 * torch.cos(2 * math.pi * n_lin / self.kernel_size)

        n = (self.kernel_size - 1) / 2.0
        self.n_ = 2 * math.pi * torch.arange(-n, 0).view(1, -1) / self.sample_rate

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.low_hz_, 30, self.sample_rate / 2 - 100)
        nn.init.uniform_(self.band_hz_, 100, self.sample_rate / 2 - 100)

    def forward(self, waveforms):
        self.n_ = self.n_.to(waveforms.device)
        self.window_ = self.window_.to(waveforms.device)

        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(low + self.min_band_hz + torch.abs(self.band_hz_), self.min_low_hz, self.sample_rate / 2)
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)

        band_pass_left = ((torch.sin(f_times_t_high) - torch.sin(f_times_t_low)) / (self.n_ / 2)) * self.window_
        band_pass_center = 2 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])

        filters = torch.cat([band_pass_left, band_pass_center, band_pass_right], dim=1)
        filters = filters.view(self.out_channels, 1, self.kernel_size)

        return F.conv1d(waveforms, filters, stride=self.stride, padding=self.padding, dilation=self.dilation, bias=None, groups=1)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = F.leaky_relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.leaky_relu(out)
        return out

class RawNet(nn.Module):
    def __init__(self, embedding_dim=64):
        super(RawNet, self).__init__()
        self.sinc_conv = SincConv(out_channels=70, kernel_size=129, stride=1, padding=64)
        self.bn_sinc = nn.BatchNorm1d(70)
        
        self.layer1 = ResBlock(70, 32, kernel_size=3, stride=2)
        self.layer2 = ResBlock(32, 64, kernel_size=3, stride=2)
        self.layer3 = ResBlock(64, 64, kernel_size=3, stride=2)
        
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, embedding_dim)
        )

    def forward(self, x):
        # x: (B, 1, T)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        x = self.sinc_conv(x)
        x = F.leaky_relu(self.bn_sinc(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.fc(x)
        return x


class Wav2Vec2RawEncoder(nn.Module):
    def __init__(self, embedding_dim=64, model_name="/root/autodl-tmp/wav2vec2-base", sample_rate=16000, freeze_backbone=True):
        super(Wav2Vec2RawEncoder, self).__init__()
        try:
            from transformers import Wav2Vec2Model
        except Exception as exc:
            raise ImportError("transformers is required for Wav2Vec2 raw branch") from exc
        self.sample_rate = int(sample_rate)
        
        # Check if the local path exists, if not, fallback to the original repo name
        import os
        self.model_name = str(model_name)
        if not os.path.exists(self.model_name):
            print(f"Warning: Local model path {self.model_name} not found. Falling back to facebook/wav2vec2-base")
            self.model_name = "facebook/wav2vec2-base"
            
        self.backbone = Wav2Vec2Model.from_pretrained(self.model_name)
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
                
        hidden_size = int(self.backbone.config.hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x):
        # x: (B, 1, T) or (B, T)
        if x.dim() == 3:
            if x.size(1) != 1:
                raise ValueError(f"Unsupported raw waveform shape: {tuple(x.shape)}")
            x = x[:, 0, :]
        elif x.dim() != 2:
            raise ValueError(f"Unsupported raw waveform shape: {tuple(x.shape)}")
        outputs = self.backbone(x)
        hidden = outputs.last_hidden_state
        pooled = hidden.mean(dim=1)
        return self.proj(pooled)

class AASIST(nn.Module):
    """
    Simplified AASIST-like model for Time-Frequency processing.
    """
    def __init__(self, embedding_dim=64, in_channels=1, feature_type="cqt"):
        super(AASIST, self).__init__()
        self.feature_type = _resolve_feature_type(feature_type)
        # Assuming input is Mel-spectrogram (B, 1, F, T)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=(1, 2), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU()
        )
        
        # Simple Attention Mechanism
        self.attention = nn.Sequential(
            nn.Conv2d(128, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), 
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, embedding_dim)
        )

    def forward(self, x):
        # x: (B, 1, F, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if self.feature_type == "cqt":
            freq_weights = torch.linspace(1.25, 0.75, steps=x.size(-2), device=x.device, dtype=x.dtype).view(1, 1, -1, 1)
            x = x * freq_weights
            
        x = F.leaky_relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        
        # Global Average Pooling with Attention
        att = self.attention(x)
        # Apply attention and pool over time and freq
        x = (x * att).sum(dim=(2, 3)) / (att.sum(dim=(2, 3)) + 1e-8)
        
        x = self.fc(x) 
        
        return x

class FusionGate(nn.Module):
    def __init__(self, embedding_dim=64):
        super(FusionGate, self).__init__()
        self.gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LeakyReLU(),
            nn.Linear(embedding_dim, 2),
            nn.Sigmoid(),
        )

    def forward(self, emb_raw, emb_spec):
        merged = torch.cat([emb_raw, emb_spec], dim=1)
        weights = self.gate(merged)
        gated_raw = emb_raw * weights[:, 0:1]
        gated_spec = emb_spec * weights[:, 1:2]
        return gated_raw, gated_spec

class DualPathwayModel(nn.Module):
    def __init__(
        self,
        num_classes=2,
        embedding_dim=64,
        fusion_mode="concat",
        spec_in_channels=1,
        spec_feature_type="cqt",
        raw_model_name="facebook/wav2vec2-base",
        sample_rate=16000,
        freeze_raw_backbone=True,
    ):
        super(DualPathwayModel, self).__init__()
        self.fusion_mode = str(fusion_mode).strip().lower()
        if self.fusion_mode not in {"concat", "gated"}:
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")
        self.spec_feature_type = _resolve_feature_type(spec_feature_type)
        self.raw_encoder = Wav2Vec2RawEncoder(
            embedding_dim=embedding_dim,
            model_name=raw_model_name,
            sample_rate=sample_rate,
            freeze_backbone=freeze_raw_backbone,
        )
        self.aasist = AASIST(embedding_dim=embedding_dim, in_channels=spec_in_channels, feature_type=self.spec_feature_type) 
        self.fusion_gate = FusionGate(embedding_dim=embedding_dim) if self.fusion_mode == "gated" else None
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 2, 64),
            nn.LeakyReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, raw, spec):
        emb_raw = self.raw_encoder(raw)
        emb_spec = self.aasist(spec)
        if self.fusion_mode == "gated":
            emb_raw, emb_spec = self.fusion_gate(emb_raw, emb_spec)
        
        combined = torch.cat([emb_raw, emb_spec], dim=1)
        out = self.classifier(combined)
        return out
