import json, torch, torchaudio
from transformers import AutoTokenizer, AutoModel, Wav2Vec2FeatureExtractor, Wav2Vec2Model
from build_positive_negative_batches import load_pairs, load_docs, make_batch

TEXT_MODEL = "intfloat/e5-small-v2"
AUDIO_MODEL = "facebook/wav2vec2-base"
SR = 16000
EMB_DIM = 384
TAU = 0.05  # Was 0.07
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Towers ---
tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
txt_enc = AutoModel.from_pretrained(TEXT_MODEL).to(DEVICE)
txt_proj = torch.nn.Linear(txt_enc.config.hidden_size, EMB_DIM).to(DEVICE)

fe = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL)
aud_enc = Wav2Vec2Model.from_pretrained(AUDIO_MODEL).to(DEVICE)
aud_proj = torch.nn.Linear(aud_enc.config.hidden_size, EMB_DIM).to(DEVICE)

# --- CRITICAL FIX: Use different learning rates ---
# Higher LR for projection heads (randomly initialized)
# Lower LR for pretrained encoders (already have good representations)
opt = torch.optim.AdamW([
    {"params": txt_proj.parameters(), "lr": 2e-4},
    {"params": aud_proj.parameters(), "lr": 2e-4},
    {"params": txt_enc.parameters(), "lr": 5e-6},  # Much lower for pretrained
    {"params": aud_enc.parameters(), "lr": 5e-6},  # Much lower for pretrained
], weight_decay=0.01)

# Optional: Learning rate scheduler
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600)

def mean_pool_text(out, mask):  # [B,L,D], [B,L]
    m = mask.unsqueeze(-1).float()
    return (out * m).sum(1) / m.sum(1).clamp(min=1e-6)

def load_wav16k(p):
    wav, sr = torchaudio.load(p)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.mean(0)  # mono

docs = load_docs()
docs_by_id = {d["doc_id"]: d for d in docs}
examples = load_pairs()

def format_doc(d):
    return f"[TITLE] {d['title']}\n[TAGS] {';'.join(d['tags'])}\n[CONTENT] {d['content']}"

# --- Training Loop ---
best_loss = float('inf')
patience_counter = 0
PATIENCE = 50

for step in range(2000): # Was 600
    # Switch to training mode
    txt_enc.train()
    aud_enc.train()
    
    doc_ids, batch_audios = make_batch(examples, docs_by_id, B=8, R=4)  # Was B=3, R=2
    
    # Text side
    texts = [format_doc(docs_by_id[i]) for i in doc_ids]
    t = tok(texts, max_length=512, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
    t_out = txt_enc(**t).last_hidden_state
    t_vec = torch.nn.functional.normalize(
        txt_proj(mean_pool_text(t_out, t["attention_mask"])), 
        p=2, dim=-1
    )  # [B, D]
    
    # Audio side
    wavs = [load_wav16k(x.audio_path) for x in batch_audios]
    feats = fe([w.numpy() for w in wavs], sampling_rate=SR, return_tensors="pt", padding=True).to(DEVICE)
    a_out = aud_enc(**feats).last_hidden_state  # [N_aud, T, H]
    a_vec = torch.nn.functional.normalize(
        aud_proj(a_out.mean(1)), 
        p=2, dim=-1
    )  # [N_aud, D]
    
    # Build positive mask
    pos_mask = torch.zeros((len(batch_audios), len(doc_ids)), dtype=torch.bool, device=DEVICE)
    for i, ex in enumerate(batch_audios):
        valids = set(ex.pos_doc_ids) | set(ex.also_ok or [])
        for j, did in enumerate(doc_ids):
            if did in valids:
                pos_mask[i, j] = True
    
    # InfoNCE with multi-positives
    logits = (a_vec @ t_vec.T) / TAU
    logits = logits - logits.max(dim=1, keepdim=True).values  # stabilize
    pos_logits = logits.masked_fill(~pos_mask, float("-inf"))
    loss = -(torch.logsumexp(pos_logits, dim=1) - torch.logsumexp(logits, dim=1)).mean()
    
    # --- FIX: Add gradient clipping to prevent exploding gradients ---
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        list(txt_enc.parameters()) + list(aud_enc.parameters()) + 
        list(txt_proj.parameters()) + list(aud_proj.parameters()),
        max_norm=1.0
    )
    opt.step()
    scheduler.step()
    
    # Track best model
    if loss.item() < best_loss:
        best_loss = loss.item()
        patience_counter = 0
        torch.save({
            "text_encoder": txt_enc.state_dict(),
            "audio_encoder": aud_enc.state_dict(),
            "text_proj": txt_proj.state_dict(),
            "audio_proj": aud_proj.state_dict(),
            "step": step,
            "loss": loss.item()
        }, "artifacts/best_model.pt")
    else:
        patience_counter += 1
    
    if step % 50 == 0:
        print(f"step {step} | loss {loss.item():.4f} | best {best_loss:.4f} | lr {scheduler.get_last_lr()[0]:.2e}")
        
        # --- DIAGNOSTIC: Check similarity distributions ---
        with torch.no_grad():
            txt_enc.eval()
            aud_enc.eval()
            
            sim_matrix = a_vec @ t_vec.T
            pos_sims = sim_matrix[pos_mask].mean().item() if pos_mask.any() else 0.0
            neg_sims = sim_matrix[~pos_mask].mean().item() if (~pos_mask).any() else 0.0
            
            print(f"  → pos_sim: {pos_sims:.3f} | neg_sim: {neg_sims:.3f} | gap: {pos_sims - neg_sims:.3f}")
            
            txt_enc.train()
            aud_enc.train()
    
    # Early stopping
    if patience_counter >= PATIENCE:
        print(f"Early stopping at step {step} (no improvement for {PATIENCE} steps)")
        break

# Save final model
torch.save({
    "text_encoder": txt_enc.state_dict(),
    "audio_encoder": aud_enc.state_dict(),
    "text_proj": txt_proj.state_dict(),
    "audio_proj": aud_proj.state_dict()
}, "artifacts/final_model.pt")

print("Training done. Load 'best_model.pt' for inference.")