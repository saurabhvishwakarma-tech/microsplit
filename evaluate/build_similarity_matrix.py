import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# === Paths ===
EMBEDDINGS_PATH = "combined_embeddings_filtered.json"
OUTPUT_PATH = "combined_similarity_matrix_filtered.npy"

# === Load embeddings ===
with open(EMBEDDINGS_PATH, "r", encoding="utf-8") as f:
    embeddings = json.load(f)

method_names = list(embeddings.keys())
vectors = np.array([embeddings[m] for m in method_names])

# === Compute cosine similarity matrix ===
sim_matrix = cosine_similarity(vectors)

# === Save results ===
np.save(OUTPUT_PATH, sim_matrix)

print(f" Cosine similarity matrix saved: {OUTPUT_PATH}")
print(f" Shape: {sim_matrix.shape}")
print(f" Sample similarity: min={sim_matrix.min():.4f}, max={sim_matrix.max():.4f}")
