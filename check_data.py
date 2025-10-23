import os, json
from collections import Counter

docs = {j["doc_id"]: j for j in map(json.loads, open("retrievable_docs_jsonl.json"))}
pairs = list(map(json.loads, open("data/positive_pairs.json")))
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
