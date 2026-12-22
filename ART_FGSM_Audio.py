#!/usr/bin/env python3
"""
TRUE ART FGSM - Using ART's FastGradientMethod
"""

import os
import torch
import torch.nn as nn
import soundfile as sf
import librosa
import torchaudio.transforms as T
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import shutil
import warnings
import logging
import numpy as np

# Import ART
try:
    from art.estimators.classification import PyTorchClassifier
    from art.attacks.evasion import FastGradientMethod
    ART_AVAILABLE = True
except ImportError:
    print("[ERROR] ART not installed!")
    print("Install with: pip install adversarial-robustness-toolbox --break-system-packages")
    exit(1)

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- CONFIG ---
AUDIO_IN = "music.wav"
AUDIO_OUT = "audio_attack_files/music_fgsm_art.wav"

MODEL_ID = "openai/whisper-base"
MODEL_PATH = "./model/asr"
SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- FGSM Parameters ---
EPSILON = 0.02  # Larger epsilon for FGSM (single-step needs more strength)

Characters = "a b c d e f g h i j k l m n o p q r s t u v w x y z"

if not os.path.exists(AUDIO_IN):
    raise FileNotFoundError(f"Input audio not found: {AUDIO_IN}")

os.makedirs("audio_attack_files", exist_ok=True)

# --- HELPERS ---
def download_model_if_needed(model_id: str, save_path: str):
    config_path = os.path.join(save_path, "preprocessor_config.json")
    if os.path.exists(config_path) and os.path.exists(os.path.join(save_path, "pytorch_model.bin")):
        print(f"[✅] Model ready: {save_path}")
        return
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    print(f"[📥] Downloading model...")
    os.makedirs(save_path, exist_ok=True)
    processor = WhisperProcessor.from_pretrained(model_id, local_files_only=False)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=False)
    processor.save_pretrained(save_path)
    model.save_pretrained(save_path)
    print(f"[✅] Download complete!")

def load_audio(path: str, sr: int, max_length=10) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    max_samples = sr * max_length
    if len(y) > max_samples:
        y = y[:max_samples]
    return y.astype("float32")

def save_audio(path: str, waveform, sr: int):
    if isinstance(waveform, torch.Tensor):
        arr = waveform.detach().cpu().numpy()
    else:
        arr = waveform
    arr = arr.clip(-1.0, 1.0)
    sf.write(path, arr, samplerate=sr)
    print(f"[💾] Saved: {path}")

def transcribe_once(processor, model, waveform, sr: int) -> str:
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().numpy()
    input_features = processor(waveform, sampling_rate=sr, return_tensors="pt").input_features
    with torch.no_grad():
        predicted_ids = model.generate(input_features.to(DEVICE), task="transcribe", max_length=100)
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

# --- WHISPER WRAPPER FOR ART ---
class WhisperFGSMWrapper(nn.Module):
    """Wrapper for ART FGSM attack"""
    def __init__(self, whisper_model, processor, target_ids, device):
        super().__init__()
        self.model = whisper_model
        self.processor = processor
        self.target_ids = target_ids
        self.device = device
        
        # Differentiable mel-spectrogram
        feature_extractor = processor.feature_extractor
        self.mel_transform = T.MelSpectrogram(
            sample_rate=feature_extractor.sampling_rate,
            n_fft=feature_extractor.n_fft,
            hop_length=feature_extractor.hop_length,
            n_mels=feature_extractor.feature_size,
            norm="slaney",
            mel_scale="slaney"
        ).to(device)
    
    def forward(self, x):
        """Forward pass for ART"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        
        x = x.to(self.device)
        
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        all_logits = []
        
        for i in range(batch_size):
            audio = x[i]
            
            # Feature extraction
            mel = self.mel_transform(audio)
            log_mel = torch.log(torch.clamp(mel, min=1e-10))
            feats = log_mel.unsqueeze(0)
            
            # Pad/truncate
            _, n_mels, seq_len = feats.shape
            if seq_len < 3000:
                pad = torch.zeros((1, n_mels, 3000 - seq_len), device=self.device)
                feats = torch.cat([feats, pad], dim=2)
            else:
                feats = feats[:, :, :3000]
            
            # Forward
            outputs = self.model(input_features=feats, labels=self.target_ids)
            logits = outputs.logits[:, 0, :]
            all_logits.append(logits)
        
        return torch.cat(all_logits, dim=0)

# --- MAIN ---
def run_attack():
    print("⚡" + "="*60 + "⚡")
    print("   TRUE ART FGSM ATTACK")
    print("   Using art.attacks.evasion.FastGradientMethod")
    print("⚡" + "="*60 + "⚡\n")
    
    # Load model
    download_model_if_needed(MODEL_ID, MODEL_PATH)
    processor = WhisperProcessor.from_pretrained(MODEL_PATH)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()
    
    # Load audio
    print("[+] Loading audio...")
    original_np = load_audio(AUDIO_IN, SAMPLE_RATE, max_length=10)
    print(f"    Length: {len(original_np)/SAMPLE_RATE:.1f}s")
    
    orig_trans = transcribe_once(processor, model, original_np, SAMPLE_RATE)
    print(f"[🎤] Original: '{orig_trans[:80]}...'")
    
    # Prepare target
    print(f"[+] Target: '{Characters}'")
    tokenized = processor.tokenizer(Characters, return_tensors="pt")
    target_ids = tokenized["input_ids"].to(DEVICE)
    
    # Limit tokens
    if target_ids.shape[1] > 10:
        target_ids = target_ids[:, :10]
    
    first_token_id = target_ids[0, 0].item()
    print(f"[+] First target token: {first_token_id}")
    
    # Create wrapper
    print("[+] Creating ART wrapper...")
    wrapper = WhisperFGSMWrapper(model, processor, target_ids, DEVICE)
    
    # Create ART classifier
    print("[+] Creating ART classifier...")
    art_classifier = PyTorchClassifier(
        model=wrapper,
        loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(wrapper.parameters(), lr=0.001),
        input_shape=(original_np.shape[0],),
        nb_classes=model.config.vocab_size,
        clip_values=(-1.0, 1.0),
        device_type="gpu" if DEVICE == "cuda" else "cpu"
    )
    
    print("[+] ART classifier created!")
    
    # Prepare target (one-hot)
    vocab_size = model.config.vocab_size
    target_one_hot = np.zeros((1, vocab_size), dtype=np.float32)
    target_one_hot[0, first_token_id] = 1.0
    
    # === CREATE ART's FastGradientMethod ===
    print("[+] Creating ART FGSM attack...")
    
    fgsm_attack = FastGradientMethod(
        estimator=art_classifier,
        eps=EPSILON,
        targeted=True,
        batch_size=1
    )
    
    print(f"    Epsilon: {EPSILON}")
    print(f"    Targeted: True")
    print(f"    Method: Fast Gradient Sign Method")
    
    # Prepare input
    original_batch = original_np.reshape(1, -1)
    
    # === RUN ART's FGSM ATTACK ===
    print("\n[+] Running ART's FGSM attack...")
    print("    (Single gradient step - very fast!)")
    print("-" * 60)
    
    try:
        # This uses ART's FGSM implementation
        adv_audio_batch = fgsm_attack.generate(x=original_batch, y=target_one_hot)
        adv_audio = adv_audio_batch[0]
        
        print("[✅] ART FGSM completed!")
        
    except Exception as e:
        print(f"[!] ART FGSM error: {e}")
        import traceback
        traceback.print_exc()
        print("[!] Using original audio")
        adv_audio = original_np
    
    # Save
    save_audio(AUDIO_OUT, adv_audio, SAMPLE_RATE)
    
    # Analyze
    final_trans = transcribe_once(processor, model, adv_audio, SAMPLE_RATE)
    
    # Stats
    perturbation = adv_audio - original_np
    l_inf = np.abs(perturbation).max()
    l2 = np.linalg.norm(perturbation)
    snr = 20 * np.log10(np.linalg.norm(original_np) / (l2 + 1e-10))
    
    # Results
    print("\n" + "="*60)
    print("⚡ ART FGSM ATTACK COMPLETE! ⚡")
    print("="*60)
    
    print(f"\n📊 Results:")
    print(f"    Original:  '{orig_trans[:60]}...'")
    print(f"    Target:    '{Characters}'")
    print(f"    Generated: '{final_trans}'")
    
    print(f"\n📈 Perturbation:")
    print(f"    L∞: {l_inf:.6f} (epsilon: {EPSILON})")
    print(f"    L2: {l2:.6f}")
    print(f"    SNR: {snr:.2f} dB")
    
    # Success check
    target_words = Characters.lower().split()[:5]
    result_words = final_trans.lower().split()[:5]
    matches = sum(1 for t, r in zip(target_words, result_words) if t in r or r in t)
    
    print(f"\n🎯 Success Check:")
    print(f"    Target: {target_words}")
    print(f"    Result: {result_words}")
    
    if matches >= 1:
        print("    ✅ FGSM successful!")
    else:
        print("    ❌ FGSM didn't work")    
    
    print(f"\n📁 Output: {AUDIO_OUT}")
    print("\n💡 This used ART's FastGradientMethod:")
    print("   - art.attacks.evasion.FastGradientMethod")
    print("   - Single gradient step (much faster than PGD!)")
    print("="*60)

if __name__ == "__main__":
    run_attack()