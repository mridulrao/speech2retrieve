# infer.py
import json, numpy as np, torch, torchaudio, faiss
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

AUDIO_MODEL = "facebook/wav2vec2-base"
fe = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL)
aud_enc = Wav2Vec2Model.from_pretrained(AUDIO_MODEL).to(DEVICE).eval()

# ---- load trained projection head (state dict) ----
ckpt = torch.load("artifacts/projection_heads.pt", map_location=DEVICE)
state = ckpt["audio_proj"]  # OrderedDict with "weight" and "bias"
# Linear weight is [out_features, in_features] -> out_features = projection dim
proj_dim = state["weight"].shape[0]
aud_proj = torch.nn.Linear(aud_enc.config.hidden_size, proj_dim).to(DEVICE)
aud_proj.load_state_dict(state)
aud_proj.eval()

# ---- FAISS + meta ----
index = faiss.read_index("artifacts/text_index.faiss")
with open("artifacts/text_meta.json") as f:
    text_meta = json.load(f)

def load_wav16k(path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(path)  # [C, T]
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.mean(0, keepdim=False)  # mono [T]
    # small safety: remove leading/trailing zeros if any
    return wav

@torch.inference_mode()
def encode_audio(path: str) -> np.ndarray:
    wav = load_wav16k(path)
    inputs = fe(wav.numpy(), sampling_rate=SR, return_tensors="pt").to(DEVICE)
    # last_hidden_state: [1, T, H] -> mean pool over time -> [1, H]
    a = aud_enc(**inputs).last_hidden_state.mean(1)
    v = aud_proj(a)  # [1, D]
    v = torch.nn.functional.normalize(v, p=2, dim=-1)
    return v.detach().cpu().numpy().astype("float32")  # [1, D]

def search(audio_path: str, k: int = 3):
    v = encode_audio(audio_path)
    sims, ids = index.search(v, k)  # IP on L2-normalized vectors = cosine
    results = [
        {"rank": i + 1, "score": float(sims[0, i]), **text_meta[idx]}
        for i, idx in enumerate(ids[0])
    ]
    return results

if __name__ == "__main__":
    for r in search("data/elevenlabs/give_me_your_elevator_pitch.wav", k=3):
        print(r)
