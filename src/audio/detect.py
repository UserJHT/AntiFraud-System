from .inference import AudioInference
from pathlib import Path
import os

_audio_inference = None

def get_audio_inference(model_path='models/audio/wav_cqt_robust.pth'):
    global _audio_inference
    if _audio_inference is None:
        target_path = model_path
        if not os.path.exists(target_path):
            legacy_path = 'models/audio/best_audio_model.pth'
            if os.path.exists(legacy_path):
                target_path = legacy_path
            else:
                print(f"Warning: Audio model not found at {model_path}")
                return None
        _audio_inference = AudioInference(target_path)
    return _audio_inference

def detect_audio_risk(file_path: str, model_path='models/audio/wav_cqt_robust.pth'):
    infer = get_audio_inference(model_path)
    
    if infer is None:
        return {
            'probability': 0.0,
            'risk_level': 'Unknown',
            'evidences': [{'type': 'error', 'message': 'Audio model not loaded'}]
        }

    try:
        prob = infer.predict(file_path)
    except Exception as e:
        print(f"Error during audio detection: {e}")
        return {
            'probability': 0.0,
            'risk_level': 'Error',
            'evidences': [{'type': 'error', 'message': str(e)}]
        }
    
    level = 'Low'
    if prob >= 0.8:
        level = 'High'
        msg = 'Deepfake / AI Voice Cloning Detected'
        snip = f'High confidence ({prob*100:.1f}%) that the audio is synthetic or spoofed.'
    elif prob >= 0.5:
        level = 'Medium'
        msg = 'Suspicious Audio Characteristics'
        snip = f'Moderate confidence ({prob*100:.1f}%) of potential audio manipulation.'
    else:
        msg = 'Genuine Audio Detected'
        snip = f'Low probability ({prob*100:.1f}%) of spoofing.'
        
    return {
        'probability': prob,
        'risk_level': level,
        'evidences': [{'type': 'model', 'message': msg, 'snippet': snip}]
    }
