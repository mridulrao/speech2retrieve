import json, numpy as np, torch, torchaudio
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

MODEL = "facebook/wav2vec2-base"
TARGET_SR = 16000
EMB_DIM = 384
CHECKPOINT = "artifacts/best_model.pt"  # ← LOAD TRAINED MODEL

# --- Load TRAINED model ---
print("Loading trained audio encoder...")
checkpoint = torch.load(CHECKPOINT, map_location="cpu")

fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
ae = Wav2Vec2Model.from_pretrained(MODEL)
ae.load_state_dict(checkpoint["audio_encoder"])  # ← Load trained weights
ae.eval()

proj = torch.nn.Linear(ae.config.hidden_size, EMB_DIM)
proj.load_state_dict(checkpoint["audio_proj"])  # ← Load trained projection
proj.eval()

print(f"✓ Loaded trained model from step {checkpoint.get('step', 'unknown')}")

def load_wav(path, target_sr=TARGET_SR):
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0)

def mean_pool(frames):
    return frames.mean(0)

pairs = [json.loads(l) for l in open("data/positive_pairs.json")]
a_vecs, a_meta = [], []

print(f"Encoding {len(pairs)} audio queries...")
for i, p in enumerate(pairs):
    wav = load_wav(p["audio_path"])
    inputs = fe(wav.numpy(), sampling_rate=TARGET_SR, return_tensors="pt")
    
    with torch.no_grad():
        out = ae(**inputs)
        pooled = mean_pool(out.last_hidden_state.squeeze(0))
        v = torch.nn.functional.normalize(proj(pooled), p=2, dim=-1).numpy()
    
    a_vecs.append(v)
    a_meta.append(p)
    
    if (i + 1) % 10 == 0:
        print(f"  Processed {i + 1}/{len(pairs)} queries")

np.save("artifacts/audio_vectors.npy", np.stack(a_vecs))
with open("artifacts/audio_meta.json","w") as f:
    json.dump(a_meta, f, indent=2)

print("✓ Saved audio vectors + meta.")