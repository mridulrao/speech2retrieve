import os, json
from collections import Counter


with open("retrievable_docs_jsonl.json", 'r') as f:
    docs = {j["doc_id"]: j for j in (json.loads(line) for line in f if line.strip())}


try:
    with open("data/positive_pairs.json", 'r') as f:
        pairs = [json.loads(line) for line in f if line.strip()]
except FileNotFoundError:
    # Handle the case where the 'data' directory or file doesn't exist
    print("Error: The file 'data/positive_pairs.json' was not found.")
    # Exit or set pairs to an empty list to continue running the rest of the checks
    pairs = [] 

counts = Counter()
missing = []

for p in pairs:
    for d in p["positives"] + p.get("also_ok", []):
        counts[d] += 1
    if not os.path.exists(p["audio_path"]):
        missing.append(p["audio_path"])

print("Doc ids in docs.jsonl:", list(docs.keys()))
print("Audio counts per doc with recordings:")
for d, c in counts.items():
    print(f"  {d}: {c}")

if missing:
    print("\nMissing audio files:")
    for m in missing:
        print("  ", m)
else:
    print("\nAll audio files present.")
