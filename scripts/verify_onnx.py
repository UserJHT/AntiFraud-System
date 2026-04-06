import torch
import onnxruntime
import numpy as np
from src.audio.inference import AudioInference

def verify_onnx_export():
    model_path = "models/audio/wav_cqt_robust.pth"
    onnx_path = "models/audio/wav_cqt_robust.onnx"
    
    print(f"Loading PyTorch model from {model_path}...")
    infer = AudioInference(model_path)
    
    print(f"Exporting to ONNX format: {onnx_path}...")
    infer.export_onnx(onnx_path)
    
    print("\n--- Verifying Consistency ---")
    # Generate dummy input that matches the model's expected shape
    # waveform: (1, 1, 64000)
    # spectrogram: (1, spec_in_channels, spec_bins, 126)
    dummy_waveform = torch.randn(1, 1, infer.max_len)
    dummy_spec = torch.randn(1, infer.spec_in_channels, infer.spec_bins, 126)
    
    # 1. Run inference in PyTorch
    infer.model.eval()
    with torch.no_grad():
        pytorch_out = infer.model(dummy_waveform.to(infer.device), dummy_spec.to(infer.device))
        pytorch_prob = torch.softmax(pytorch_out, dim=1)[0, 1].item()
    
    print(f"PyTorch probability: {pytorch_prob:.6f}")
    
    # 2. Run inference in ONNXRuntime
    ort_session = onnxruntime.InferenceSession(onnx_path)
    ort_inputs = {
        'waveform': dummy_waveform.numpy(),
        'spectrogram': dummy_spec.numpy()
    }
    ort_outs = ort_session.run(['output'], ort_inputs)
    
    # Apply softmax to ONNX output to get probability
    onnx_logits = ort_outs[0]
    exp_logits = np.exp(onnx_logits - np.max(onnx_logits))
    onnx_prob = (exp_logits / exp_logits.sum(axis=1, keepdims=True))[0, 1]
    
    print(f"ONNX probability:    {onnx_prob:.6f}")
    
    # 3. Compare
    diff = abs(pytorch_prob - onnx_prob)
    print(f"Absolute difference: {diff:.6e}")
    
    if diff < 1e-4:
        print("\n✅ Verification SUCCESS: ONNX export is consistent with PyTorch model!")
    else:
        print("\n❌ Verification FAILED: Significant difference detected.")

if __name__ == "__main__":
    verify_onnx_export()