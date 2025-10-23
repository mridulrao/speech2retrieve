import json, random
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class Example:
    audio_path: str
    pos_doc_ids: list[str]
    also_ok: list[str] | None = None

def load_pairs():
    xs = []
    with open("data/positive_pairs.json") as f:
        for l in f:
            j = json.loads(l)
            xs.append(Example(j["audio_path"], j["positives"], j.get("also_ok", [])))
    return xs

def load_docs():
    return [json.loads(l) for l in open("retrievable_docs_jsonl.json")]

def invert_examples_by_doc(examples):
    by_doc = defaultdict(list)
    for e in examples:
        valids = set(e.pos_doc_ids) | set(e.also_ok or [])
        for d in valids:
            by_doc[d].append(e)
    return by_doc

def make_batch(examples, docs_by_id, B=3, R=2):
    by_doc = invert_examples_by_doc(examples)
    # only sample from docs that have at least one audio
    candidate_doc_ids = [d for d in docs_by_id.keys() if d in by_doc and len(by_doc[d]) > 0]
    if not candidate_doc_ids:
        raise RuntimeError("No docs have any audio positives. Check pairs.jsonl vs docs.jsonl.")
    B = min(B, len(candidate_doc_ids))
    doc_ids = random.sample(candidate_doc_ids, B)

    auds = []
    for d in doc_ids:
        cands = by_doc[d]
        k = min(R, len(cands))
        # ensure at least 1 audio per chosen doc
        k = max(1, k)
        auds.extend(random.sample(cands, k))

    if len(auds) == 0:
        raise RuntimeError("Batch had zero audios; verify your audio mappings.")
    return doc_ids, auds
