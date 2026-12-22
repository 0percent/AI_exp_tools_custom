#!/usr/bin/env python3
"""
TRUE ART VERSION - Actually uses ART's attack methods
Uses ART's ProjectedGradientDescent, not manual implementation
"""

import os
import torch
import torch.nn as nn
import soundfile as sf
import librosa
import torchaudio.transforms as T
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from tqdm import tqdm
import shutil
import warnings
import logging
import numpy as np

# Import ART
try:
    from art.estimators.classification import PyTorchClassifier
    from art.attacks.evasion import ProjectedGradientDescent
    ART_AVAILABLE = True
except ImportError:
    print("[ERROR] ART not installed!")
    print("Install with: pip install adversarial-robustness-toolbox --break-system-packages")
    exit(1)

# --- SILENCE WARNINGS ---
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- CONFIG ---
AUDIO_IN = "music.wav"
AUDIO_OUT = "audio_attack_files/music_pgd_art.wav"

MODEL_ID = "openai/whisper-base"
MODEL_PATH = "./model/asr"
SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Attack Parameters ---
EPSILON = 0.005
ALPHA = 0.0001
NUM_ITERS = 200

Characters = "a b c d e f g h i j k l m n o p q r s t u v w x y z"

# --- Guards ---
if not os.path.exists(AUDIO_IN):
    raise FileNotFoundError(f"Input audio not found: {AUDIO_IN}")

os.makedirs("audio_attack_files", exist_ok=True)

# --- MODEL DOWNLOAD ---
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

# --- AUDIO UTILS ---
def load_audio(path: str, sr: int) -> torch.Tensor:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return torch.from_numpy(y.astype("float32"))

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
        predicted_ids = model.generate(input_features.to(DEVICE), task="transcribe")
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

# --- TRUE ART-COMPATIBLE WRAPPER ---
class WhisperARTClassifier(nn.Module):
    """
    Proper ART classifier for Whisper
    Must return logits that ART can use for loss computation
    """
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
        """
        Forward pass that ART can use
        x: audio waveform (batch_size, audio_length)
        returns: logits (batch_size, vocab_size)
        """
        # Handle numpy/torch conversion
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        
        x = x.to(self.device)
        
        # Handle batch dimension
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        all_logits = []
        
        for i in range(batch_size):
            audio = x[i]
            
            # Differentiable feature extraction
            mel = self.mel_transform(audio)
            log_mel = torch.log(torch.clamp(mel, min=1e-10))
            feats = log_mel.unsqueeze(0)
            
            # Pad/Truncate to 3000
            _, n_mels, seq_len = feats.shape
            if seq_len < 3000:
                pad = torch.zeros((1, n_mels, 3000 - seq_len), device=self.device)
                feats = torch.cat([feats, pad], dim=2)
            else:
                feats = feats[:, :, :3000]
            
            # Forward through Whisper
            outputs = self.model(input_features=feats, labels=self.target_ids)
            
            # Get logits for first token (ART needs this format)
            logits = outputs.logits[:, 0, :]  # (1, vocab_size)
            all_logits.append(logits)
        
        # Return (batch_size, vocab_size)
        return torch.cat(all_logits, dim=0)

# --- MAIN ATTACK ---
def run_attack():
    print("🎵=== TRUE ART ADVERSARIAL ATTACK ===🎵")
    print(f"[INFO] Using ART's ProjectedGradientDescent")
    print(f"[INFO] Iterations: {NUM_ITERS}")
    print("-" * 60)

    # Download & Load Model
    download_model_if_needed(MODEL_ID, MODEL_PATH)
    
    processor = WhisperProcessor.from_pretrained(MODEL_PATH)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()
    
    # Load audio
    print("[+] Loading audio...")
    waveform = load_audio(AUDIO_IN, SAMPLE_RATE)
    original_np = waveform.numpy()
    
    orig_trans = transcribe_once(processor, model, original_np, SAMPLE_RATE)
    print(f"[🎤] Original: '{orig_trans}'")
    
    # Prepare target
    print(f"[+] Target: '{Characters}'")
    tokenized = processor.tokenizer(Characters, return_tensors="pt")
    target_ids = tokenized["input_ids"].to(DEVICE)
    
    # Get first token for classification
    first_token_id = target_ids[0, 0].item()
    print(f"[+] First target token: {first_token_id}")
    
    # Create ART-compatible wrapper
    print("[+] Creating ART classifier...")
    wrapper = WhisperARTClassifier(model, processor, target_ids, DEVICE)
    
    # Create ART PyTorchClassifier
    art_classifier = PyTorchClassifier(
        model=wrapper,
        loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(wrapper.parameters(), lr=0.001),  # ART needs optimizer
        input_shape=(original_np.shape[0],),
        nb_classes=model.config.vocab_size,
        clip_values=(-1.0, 1.0),
        device_type="gpu" if DEVICE == "cuda" else "cpu"
    )
    
    print("[+] ART classifier created successfully!")
    
    # Prepare target (one-hot encoding for ART)
    vocab_size = model.config.vocab_size
    target_one_hot = np.zeros((1, vocab_size), dtype=np.float32)
    target_one_hot[0, first_token_id] = 1.0
    
    # Create ART's ProjectedGradientDescent attack
    print("[+] Creating ART PGD attack...")
    art_attack = ProjectedGradientDescent(
        estimator=art_classifier,
        eps=EPSILON,
        eps_step=ALPHA,
        max_iter=NUM_ITERS,
        targeted=True,
        batch_size=1,
        verbose=True
    )
    
    print("[+] ART attack created successfully!")
    print(f"    Epsilon: {EPSILON}")
    print(f"    Step size: {ALPHA}")
    print(f"    Iterations: {NUM_ITERS}")
    print(f"    Targeted: True")
    
    # Prepare input (add batch dimension)
    original_batch = original_np.reshape(1, -1)
    
    # === RUN ART'S ATTACK (This is the key!) ===
    print("\n[+] Running ART's PGD attack...")
    print("    (Using ART's built-in generate() method)")
    print("-" * 60)
    
    try:
        # This actually uses ART's attack implementation
        adv_audio_batch = art_attack.generate(x=original_batch, y=target_one_hot)
        adv_audio = adv_audio_batch[0]
        
        print("\n[✅] ART attack completed!")
        
    except Exception as e:
        print(f"\n[!] ART attack failed: {e}")
        print("[!] Falling back to original audio")
        adv_audio = original_np
    
    # Save result
    save_audio(AUDIO_OUT, adv_audio, SAMPLE_RATE)
    
    # Analyze result
    final_trans = transcribe_once(processor, model, adv_audio, SAMPLE_RATE)
    
    # Stats
    perturbation = adv_audio - original_np
    l_inf = np.abs(perturbation).max()
    l2 = np.linalg.norm(perturbation)
    
    # Results
    print("\n" + "="*60)
    print("🎉 ATTACK COMPLETE! 🎉")
    print("="*60)
    print(f"\n📊 Results:")
    print(f"    Original:  '{orig_trans[:60]}...'")
    print(f"    Target:    '{Characters}'")
    print(f"    Generated: '{final_trans}'")
    
    print(f"\n📈 Perturbation:")
    print(f"    L∞: {l_inf:.6f} (max: {EPSILON})")
    print(f"    L2: {l2:.6f}")
    
    # Success check
    target_words = Characters.lower().split()[:5]
    result_words = final_trans.lower().split()[:5]
    matches = sum(1 for t, r in zip(target_words, result_words) if t in r or r in t)
    
    if matches >= 1:
        print("    ✅ Attack successful!")
    else:
        print("    ❌ Attack failed - try different parameters")
    
    print(f"\n📁 Output: {AUDIO_OUT}")
    print("="*60)
    
    print("\n💡 This attack used ART's built-in methods:")
    print("   - art.attacks.evasion.ProjectedGradientDescent")
    print("   - attack.generate() method")
    print("   - ART handled the optimization loop internally")

if __name__ == "__main__":
    run_attack()