import json
import numpy as np
import torch
import os
from transformers import AutoTokenizer, AutoModel

# --- Configuration ---
MODEL = "intfloat/e5-small-v2"
EMB_DIM = 384
DOCS_FILE = "retrievable_docs_jsonl.json"
OUTPUT_DIR = "artifacts"
CHECKPOINT = "artifacts/best_model.pt"  # ← LOAD TRAINED MODEL

# --- Load TRAINED model ---
print("Loading trained model from checkpoint...")
checkpoint = torch.load(CHECKPOINT, map_location="cpu")

tok = AutoTokenizer.from_pretrained(MODEL)
enc = AutoModel.from_pretrained(MODEL)
enc.load_state_dict(checkpoint["text_encoder"])  # ← Load trained weights
enc.eval()

proj = torch.nn.Linear(enc.config.hidden_size, EMB_DIM)
proj.load_state_dict(checkpoint["text_proj"])  # ← Load trained projection
proj.eval()

print(f"✓ Loaded trained model from step {checkpoint.get('step', 'unknown')}")

# --- Utility Functions ---
def format_doc(d):
    return f"[TITLE] {d['title']}\n[TAGS] {';'.join(d['tags'])}\n[CONTENT] {d['content']}"

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-6)

# --- Embedding Generation Loop ---
docs, metas, vecs = [], [], []
doc_count = 0

try:
    with open(DOCS_FILE, 'r', encoding='utf-8') as f:
        print(f"Reading documents from: {DOCS_FILE}")
        for line in f:
            d = json.loads(line)
            txt = format_doc(d)
            
            t = tok(txt, max_length=512, padding=True, truncation=True, return_tensors="pt")
            
            with torch.no_grad():
                out = enc(**t)
                pooled = mean_pool(out.last_hidden_state, t["attention_mask"])
                v = torch.nn.functional.normalize(proj(pooled), p=2, dim=-1).squeeze(0).numpy()
            
            vecs.append(v)
            metas.append({"doc_id": d["doc_id"], "title": d["title"]})
            docs.append(d)
            doc_count += 1
            if doc_count % 10 == 0:
                print(f"Processed {doc_count} documents...")
    
    print(f"✓ Successfully processed {doc_count} documents")
    
    # --- Save Artifacts ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(f"{OUTPUT_DIR}/text_vectors.npy", np.stack(vecs))
    with open(f"{OUTPUT_DIR}/text_meta.json", "w") as f:
        json.dump(metas, f, indent=2)
    
    print(f"\n✓ Vectors saved to: {OUTPUT_DIR}/text_vectors.npy")

except FileNotFoundError:
    print(f"\n✗ ERROR: Input file '{DOCS_FILE}' not found.")
except json.JSONDecodeError:
    print(f"\n✗ ERROR: Failed to decode JSON from '{DOCS_FILE}'.")