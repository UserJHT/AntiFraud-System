import torch
import torchaudio
import torchaudio.transforms as T
from .model import DualPathwayModel
from .preprocess import build_spec_channels, build_spec_transform, resolve_preprocess_config, sanitize_spectrogram, sanitize_waveform
import os

def _resolve_spec_in_channels(spec_channel_mode):
    if spec_channel_mode == "base":
        return 1
    if spec_channel_mode == "delta":
        return 2
    if spec_channel_mode == "delta_delta":
        return 3
    raise ValueError(f"Unsupported spec_channel_mode: {spec_channel_mode}")

class AudioInference:
    def __init__(self, model_path, device='cpu', preprocess_config=None, fusion_mode="concat", raw_model_name="facebook/wav2vec2-base", feature_type="cqt"):
        self.device = device
        self.preprocess_cfg = resolve_preprocess_config(preprocess_config)
        self.preprocess_cfg["feature_type"] = feature_type
        self.feature_type = self.preprocess_cfg["feature_type"]
        self.spec_channel_mode = self.preprocess_cfg["spec_channel_mode"]
        self.spec_in_channels = _resolve_spec_in_channels(self.spec_channel_mode)
        self.model = DualPathwayModel(
            num_classes=2,
            fusion_mode=fusion_mode,
            spec_in_channels=self.spec_in_channels,
            spec_feature_type=self.feature_type,
            raw_model_name=raw_model_name,
            sample_rate=self.preprocess_cfg["sample_rate"],
        ).to(device)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.eval()
        
        self.sample_rate = self.preprocess_cfg["sample_rate"]
        self.max_len = 64000
        self.spec_transform, self.post_transform = build_spec_transform(device, preprocess_config=self.preprocess_cfg)
        if self.feature_type == "lfcc":
            self.spec_bins = self.preprocess_cfg["n_lfcc"]
        elif self.feature_type == "cqt":
            self.spec_bins = self.preprocess_cfg["cqt_n_bins"]
        else:
            raise ValueError(f"Unsupported feature_type: {self.feature_type}")

    def preprocess(self, file_path):
        waveform, sr = torchaudio.load(file_path)
        
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        if waveform.shape[1] > self.max_len:
            waveform = waveform[:, :self.max_len]
        else:
            padding = self.max_len - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        waveform = waveform.to(self.device).unsqueeze(0)
        waveform = sanitize_waveform(waveform, preprocess_config=self.preprocess_cfg)
        spec = self.post_transform(self.spec_transform(waveform))
        spec = sanitize_spectrogram(spec, preprocess_config=self.preprocess_cfg)
        spec = build_spec_channels(spec, preprocess_config=self.preprocess_cfg)
        return waveform, spec

    def predict(self, file_path):
        waveform, spec = self.preprocess(file_path)
        
        with torch.no_grad():
            output = self.model(waveform, spec)
            probs = torch.softmax(output, dim=1)
            score = probs[0, 1].item()
            
        return score

    def export_onnx(self, output_path="audio_model.onnx"):
        dummy_waveform = torch.randn(1, 1, self.max_len).to(self.device)
        dummy_spec = torch.randn(1, self.spec_in_channels, self.spec_bins, 126).to(self.device)
        
        torch.onnx.export(
            self.model,
            (dummy_waveform, dummy_spec),
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['waveform', 'spectrogram'],
            output_names=['output'],
            dynamic_axes={
                'waveform': {0: 'batch_size'},
                'spectrogram': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        print(f"Model exported to {output_path}")

if __name__ == "__main__":
    # Example usage
    # infer = AudioInference("best_audio_model.pth")
    # score = infer.predict("test_audio.wav")
    # print(f"Spoof probability: {score}")
    # infer.export_onnx()
    pass
