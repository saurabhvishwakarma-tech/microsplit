import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os

# === Paths ===
STRUCT_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\gin_structural_embeddings.json"
SEMANTIC_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\mistral_output.json"
SIM_MATRIX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\combined_similarity_matrix.npy"
METHOD_INDEX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\method_index.json"
METHOD_NAMES_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\method_names_used.json"

# === Step 1: Load Structural Embeddings ===
with open(STRUCT_PATH, "r", encoding="utf-8") as f:
    struct_data = json.load(f)

# === Step 2: Load Semantic Embeddings from Mistral Output ===
with open(SEMANTIC_PATH, "r", encoding="utf-8") as f:
    mistral_data = json.load(f)

# Build mapping: method_name → [semantic vector]
semantic_map = {}
for item in mistral_data:
    method = item["fullName"]
    summary = item.get("summary", "")
    if summary == "Failed to parse":
        continue
    # Create a semantic vector using a simple sentence embedding trick (ASCII average)
    vec = [ord(c) for c in summary if ord(c) < 128]
    if vec:
        semantic_vec = np.array(vec[:32])
        if len(semantic_vec) < 32:
            semantic_vec = np.pad(semantic_vec, (0, 32 - len(semantic_vec)))
        semantic_map[method] = semantic_vec.astype(np.float32)

# === Step 3: Combine Embeddings ===
method_names = sorted(set(struct_data.keys()) & set(semantic_map.keys()))
method_index = {name: idx for idx, name in enumerate(method_names)}
combined_vectors = []

for name in method_names:
    struct_vec = np.array(struct_data[name])
    semantic_vec = semantic_map[name]
    combined = (struct_vec + semantic_vec) / 2
    combined_vectors.append(combined)

combined_matrix = np.vstack(combined_vectors)

# === Step 4: Compute Similarity Matrix ===
similarity_matrix = cosine_similarity(combined_matrix)

# === Step 5: Save Outputs ===
np.save(SIM_MATRIX_PATH, similarity_matrix)

with open(METHOD_INDEX_PATH, "w", encoding="utf-8") as f:
    json.dump(method_index, f, indent=2)

with open(METHOD_NAMES_PATH, "w", encoding="utf-8") as f:
    json.dump(method_names, f, indent=2)

print(f"✅ Fusion complete. Similarity matrix saved to: {SIM_MATRIX_PATH}")
print(f"🧠 Total methods processed: {len(method_names)}")
