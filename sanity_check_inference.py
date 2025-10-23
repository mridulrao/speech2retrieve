import json, torch, torchaudio, numpy as np
from transformers import AutoTokenizer, AutoModel, Wav2Vec2FeatureExtractor, Wav2Vec2Model

SR = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEXT_MODEL = "intfloat/e5-small-v2"
AUDIO_MODEL = "facebook/wav2vec2-base"

print("="*70)
print("SANITY CHECK: Testing Speech-to-Retrieval Model")
print("="*70)

# Load models
tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
txt_enc = AutoModel.from_pretrained(TEXT_MODEL).to(DEVICE)
fe = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL)
aud_enc = Wav2Vec2Model.from_pretrained(AUDIO_MODEL).to(DEVICE)

# Load trained checkpoint (try both possible names)
checkpoint_path = None
for path in ["artifacts/best_model.pt", "artifacts/projection_heads.pt", "artifacts/final_model.pt"]:
    try:
        ckpt = torch.load(path, map_location=DEVICE)
        checkpoint_path = path
        print(f"\n✓ Loaded checkpoint from: {path}")
        if "step" in ckpt:
            print(f"  Training step: {ckpt['step']}")
        if "gap" in ckpt:
            print(f"  Training gap: {ckpt['gap']:.3f}")
        if "loss" in ckpt:
            print(f"  Training loss: {ckpt['loss']:.4f}")
        break
    except FileNotFoundError:
        continue

if checkpoint_path is None:
    print("\n✗ ERROR: No checkpoint found! Looking for:")
    print("  - artifacts/best_model.pt")
    print("  - artifacts/projection_heads.pt")
    print("  - artifacts/final_model.pt")
    exit(1)

# Load weights
if "text_encoder" in ckpt:
    txt_enc.load_state_dict(ckpt["text_encoder"])
    print("  Loaded text encoder weights")
if "audio_encoder" in ckpt:
    aud_enc.load_state_dict(ckpt["audio_encoder"])
    print("  Loaded audio encoder weights")

txt_enc.eval()
aud_enc.eval()

# Load projection layers
emb_dim = ckpt["text_proj"]["weight"].shape[0]
tp = torch.nn.Linear(txt_enc.config.hidden_size, emb_dim).to(DEVICE)
tp.load_state_dict(ckpt["text_proj"])
tp.eval()

ap = torch.nn.Linear(aud_enc.config.hidden_size, emb_dim).to(DEVICE)
ap.load_state_dict(ckpt["audio_proj"])
ap.eval()

print(f"  Embedding dimension: {emb_dim}")

def mean_pool(h, m):
    m = m.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-6)

def enc_text(s):
    with torch.inference_mode():
        t = tok(s, max_length=512, padding=True, truncation=True, return_tensors="pt").to(DEVICE)
        h = txt_enc(**t).last_hidden_state
        v = torch.nn.functional.normalize(tp(mean_pool(h, t["attention_mask"])), p=2, dim=-1)
        return v

def enc_audio(path):
    wav, sr = torchaudio.load(path)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.mean(0)
    with torch.inference_mode():
        x = fe(wav.numpy(), sampling_rate=SR, return_tensors="pt").to(DEVICE)
        h = aud_enc(**x).last_hidden_state.mean(1)
        v = torch.nn.functional.normalize(ap(h), p=2, dim=-1)
        return v

def format_doc(d):
    return f"[TITLE] {d['title']}\n[TAGS] {';'.join(d['tags'])}\n[CONTENT] {d['content']}"

# Load documents
docs = [json.loads(l) for l in open("retrievable_docs_jsonl.json")]
dmap = {d["doc_id"]: d for d in docs}

print(f"\n✓ Loaded {len(docs)} documents")

# Encode all documents
print("\nEncoding all documents...")
all_doc_ids = list(dmap.keys())
doc_vecs = []
for doc_id in all_doc_ids:
    d = dmap[doc_id]
    v = enc_text(format_doc(d))
    doc_vecs.append(v.cpu().numpy())
doc_vecs = np.vstack(doc_vecs)
print(f"✓ Encoded {len(doc_vecs)} documents")

# Load test pairs
try:
    pairs = [json.loads(l) for l in open("data/positive_pairs.json")]
    print(f"✓ Loaded {len(pairs)} test audio queries\n")
except FileNotFoundError:
    print("\n⚠ Warning: data/positive_pairs.json not found, will only test single example\n")
    pairs = []

# Test retrieval
print("="*70)
print("RETRIEVAL TESTS")
print("="*70)

# Test 1: Specific example (elevator pitch)
if "elevator_pitch" in dmap:
    print("\nTest 1: Elevator Pitch")
    print("-"*70)
    
    gold_doc = dmap["elevator_pitch"]
    audio_path = "data/elevenlabs/list_your_core_ml_and_infra_skills.wav"
    
    try:
        avec = enc_audio(audio_path)
        
        # Compute similarities to all docs
        sims = (doc_vecs @ avec.cpu().numpy().T).flatten()
        ranked = np.argsort(sims)[::-1]
        
        # Find gold doc rank
        gold_rank = np.where(ranked == all_doc_ids.index("elevator_pitch"))[0][0]
        gold_sim = sims[all_doc_ids.index("elevator_pitch")]
        
        print(f"Audio: {audio_path}")
        print(f"Gold doc: elevator_pitch")
        print(f"Gold similarity: {gold_sim:.4f}")
        print(f"Gold rank: {gold_rank + 1}/{len(docs)}")
        
        print(f"\nTop 5 predictions:")
        for i in range(min(5, len(ranked))):
            idx = ranked[i]
            doc_id = all_doc_ids[idx]
            sim = sims[idx]
            marker = "✓" if doc_id == "elevator_pitch" else " "
            title = dmap[doc_id]['title'][:50]
            print(f"  {i+1}. [{marker}] {doc_id:20s} sim={sim:.4f} | {title}")
        
        if gold_rank == 0:
            print("\n✓ PERFECT! Correct document ranked #1")
        elif gold_rank < 5:
            print(f"\n✓ GOOD: Correct document in top-5 (rank {gold_rank + 1})")
        else:
            print(f"\n⚠ NEEDS IMPROVEMENT: Correct document ranked #{gold_rank + 1}")
    
    except FileNotFoundError:
        print(f"⚠ Audio file not found: {audio_path}")

# Test 2: All pairs from positive_pairs.json
if len(pairs) > 0:
    print("\n" + "="*70)
    print("Test 2: Full Test Set")
    print("-"*70)
    
    correct_at_1 = 0
    correct_at_5 = 0
    mrr_sum = 0
    
    test_results = []
    
    for pair in pairs:
        audio_path = pair["audio_path"]
        gold_doc_ids = set(pair["pos_doc_ids"])
        
        try:
            avec = enc_audio(audio_path)
            sims = (doc_vecs @ avec.cpu().numpy().T).flatten()
            ranked = np.argsort(sims)[::-1]
            
            # Find first correct doc rank
            first_correct_rank = None
            for rank, idx in enumerate(ranked):
                if all_doc_ids[idx] in gold_doc_ids:
                    first_correct_rank = rank
                    break
            
            if first_correct_rank is not None:
                if first_correct_rank == 0:
                    correct_at_1 += 1
                if first_correct_rank < 5:
                    correct_at_5 += 1
                mrr_sum += 1.0 / (first_correct_rank + 1)
                
                test_results.append({
                    "audio": audio_path,
                    "rank": first_correct_rank + 1,
                    "similarity": sims[ranked[first_correct_rank]]
                })
        
        except Exception as e:
            print(f"⚠ Error processing {audio_path}: {e}")
    
    n = len(pairs)
    print(f"\nResults on {n} queries:")
    print(f"  Recall@1:  {correct_at_1/n:.2%} ({correct_at_1}/{n})")
    print(f"  Recall@5:  {correct_at_5/n:.2%} ({correct_at_5}/{n})")
    print(f"  MRR:       {mrr_sum/n:.4f}")
    
    # Show some examples
    print("\nSample results (first 5):")
    for i, result in enumerate(test_results[:5]):
        rank = result["rank"]
        sim = result["similarity"]
        status = "✓" if rank == 1 else "⚠" if rank <= 5 else "✗"
        print(f"  {status} Rank {rank:2d} (sim={sim:.3f}) | {result['audio']}")
    
    print("\n" + "="*70)
    print("DIAGNOSIS")
    print("-"*70)
    
    if correct_at_1 / n > 0.8:
        print("✓ EXCELLENT: Model is working very well!")
    elif correct_at_1 / n > 0.5:
        print("✓ GOOD: Model is working reasonably well")
        print("  Consider training longer or with larger batches")
    elif correct_at_5 / n > 0.5:
        print("⚠ PARTIAL: Model learned something but needs improvement")
        print("  Try training with unfrozen encoders and lower LR")
    else:
        print("✗ POOR: Model hasn't learned the alignment well")
        print("  Suggestions:")
        print("  - Check if encoders were trained (not just projections)")
        print("  - Increase batch size (B and R parameters)")
        print("  - Train for more steps (2000+)")
        print("  - Verify audio-text pairs are correct")

print("\n" + "="*70)