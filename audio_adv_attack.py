#!/usr/bin/env python3
import os
import torch
import soundfile as sf
import librosa
import torchaudio.transforms as T
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from tqdm import tqdm
from datetime import datetime
import shutil
import warnings
import logging

# --- 🔥 SILENCE ALL WARNINGS & LOGS ---
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Config ---
AUDIO_IN = "music.wav"
AUDIO_OUT = "audio_attack_files/music_adv.wav"

# AUTO-DOWNLOAD MODEL
MODEL_ID = "openai/whisper-base"
MODEL_PATH = "./model/asr"
SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Tuned Attack Parameters ---
EPSILON = 0.005
ALPHA = 0.0001
NUM_ITERS = 200
TRANSCRIBE_EVERY = 100
PRINT_EVERY = 25

Characters = "a b c d e f g h i j k l m n o p q r s t u v w x y z"

# --- Guards ---
if not os.path.exists(AUDIO_IN):
    raise FileNotFoundError(f"Input audio not found: {AUDIO_IN}")

os.makedirs("audio_attack_files", exist_ok=True)

# --- 🔥 FIXED AUTO-DOWNLOAD HELPER ---
def download_model_if_needed(model_id: str, save_path: str):
    """Download model if not present OR folder is EMPTY/INCOMPLETE"""
    config_path = os.path.join(save_path, "preprocessor_config.json")
    
    # 🔥 CHECK FOR COMPLETE MODEL
    if os.path.exists(config_path) and os.path.exists(os.path.join(save_path, "pytorch_model.bin")):
        print(f"[✅] Model ready: {save_path}")
        return
    
    # 🔥 DELETE INCOMPLETE/EMPTY FOLDER
    if os.path.exists(save_path):
        shutil.rmtree(save_path)
    
    print(f"[📥] Downloading model...")
    os.makedirs(save_path, exist_ok=True)
    
    # SILENT DOWNLOAD
    processor = WhisperProcessor.from_pretrained(model_id, local_files_only=False)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=False)
    
    processor.save_pretrained(save_path)
    model.save_pretrained(save_path)
    
    print(f"[✅] Download complete!")

# --- Load Audio ---
def load_audio(path: str, sr: int) -> torch.Tensor:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return torch.from_numpy(y.astype("float32"))

# --- Save Audio ---
def save_audio(path: str, waveform: torch.Tensor, sr: int):
    arr = waveform.detach().cpu().numpy()
    arr = arr.clip(-1.0, 1.0)
    sf.write(path, arr, samplerate=sr)
    print(f"[💾] Saved: {path}")

# --- Transcribe Once ---
def transcribe_once(processor: WhisperProcessor, model: WhisperForConditionalGeneration, waveform: torch.Tensor, sr: int) -> str:
    input_features = processor(waveform.detach().cpu().numpy(), sampling_rate=sr, return_tensors="pt").input_features
    with torch.no_grad():
        predicted_ids = model.generate(input_features.to(DEVICE), task="transcribe")
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

# --- MAIN ATTACK ---
def run_attack():
    print("🎵=== ADVERSARIAL ATTACK ===🎵")
    print(f"[INFO] Iterations: {NUM_ITERS}")
    print("-" * 30)

    # 🔥 AUTO-DOWNLOAD
    download_model_if_needed(MODEL_ID, MODEL_PATH)
    
    # SILENT LOAD
    processor = WhisperProcessor.from_pretrained(MODEL_PATH)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()
    
    # --- Spectrogram Setup ---
    feature_extractor = processor.feature_extractor
    spectrogram_transform = T.MelSpectrogram(
        sample_rate=feature_extractor.sampling_rate,
        n_fft=feature_extractor.n_fft,
        hop_length=feature_extractor.hop_length,
        n_mels=feature_extractor.feature_size,
        norm="slaney",
        mel_scale="slaney"
    ).to(DEVICE)

    # --- Load Original Audio ---
    waveform = load_audio(AUDIO_IN, SAMPLE_RATE).to(DEVICE)
    original = waveform.clone().detach()
    
    orig_trans = transcribe_once(processor, model, original, SAMPLE_RATE)
    print(f"[🎤] Original: '{orig_trans}'")

    # --- Target Tokens ---
    tokenized = processor.tokenizer(Characters, return_tensors="pt")
    target_input_ids = tokenized["input_ids"].to(DEVICE)

    # --- Initialize Adversarial ---
    adv = original.clone().detach().to(DEVICE)
    adv.requires_grad = True

    # --- ATTACK LOOP ---
    with tqdm(range(1, NUM_ITERS + 1), desc="Attack", unit="it", ncols=80) as pbar:
        for i in pbar:
            adv.grad = None
            
            # Differentiable Feature Extraction
            mel_spectrogram = spectrogram_transform(adv)
            log_mel_spectrogram = torch.log(torch.clamp(mel_spectrogram, min=1e-10))
            feats = log_mel_spectrogram.unsqueeze(0)
            
            # Pad/Truncate to 3000 frames
            _, n_mels, seq_len = feats.shape
            if seq_len < 3000:
                pad = torch.zeros((1, n_mels, 3000 - seq_len), device=DEVICE)
                feats = torch.cat([feats, pad], dim=2)
            else:
                feats = feats[:, :, :3000]

            # Forward Pass
            outputs = model(input_features=feats, labels=target_input_ids)
            loss = outputs.loss
            
            # Backward Pass
            loss.backward()

            with torch.no_grad():
                grad = adv.grad
                if grad is None:
                    break
                
                # PGD Update
                adv = adv - ALPHA * torch.sign(grad)
                perturb = torch.clamp(adv - original, -EPSILON, EPSILON)
                adv = (original + perturb).detach()
                adv.requires_grad = True

            # Progress
            if i % PRINT_EVERY == 0:
                pbar.set_postfix(loss=f"{loss.item():.2f}")

            # Live Transcription Check
            if i % TRANSCRIBE_EVERY == 0:
                cur_trans = transcribe_once(processor, model, adv, SAMPLE_RATE)
                pbar.set_description(f"Attack (Iter {i}: '{cur_trans}')")

    # --- SAVE & FINAL RESULT ---
    save_audio(AUDIO_OUT, adv, SAMPLE_RATE)
    final_trans = transcribe_once(processor, model, adv, SAMPLE_RATE)
    
    print("\n" + "="*40)
    print("🎉 ATTACK SUCCESS! 🎉")
    print(f"📁 {AUDIO_OUT}")
    print(f"🎤 Final: '{final_trans}'")
    print("="*40)

if __name__ == "__main__":
    run_attack()