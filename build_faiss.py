import json, numpy as np, faiss

vecs = np.load("artifacts/text_vectors.npy").astype("float32")
faiss.normalize_L2(vecs)  # safety; they should already be normalized
index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
faiss.write_index(index, "artifacts/text_index.faiss")
print("Indexed", vecs.shape[0], "docs.")