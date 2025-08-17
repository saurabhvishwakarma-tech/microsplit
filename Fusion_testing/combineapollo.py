# combineapollo.py

import json
import numpy as np
import os
from sklearn.decomposition import TruncatedSVD

# === CONFIGURATION ===
mistral_path = "output/mistral_apollo_embeddings.json"
gnn_path = "output/graphsage_embeddingsapollo.json"
output_path = "output/fused_apollo_embeddings.json"

alpha = 0.5
beta = 0.5
target_dim = 32  # Match GraphSAGE

# === Load Mistral and GNN embeddings ===
with open(mistral_path, "r", encoding="utf-8") as f:
    mistral_data = json.load(f)

with open(gnn_path, "r", encoding="utf-8") as f:
    gnn_data = json.load(f)

# === Identify common method keys ===
common_keys = sorted(set(mistral_data) & set(gnn_data))
if not common_keys:
    raise ValueError("No overlapping method keys found between Mistral and GraphSAGE embeddings.")

# === Create aligned numpy matrices ===
mistral_matrix = np.array([mistral_data[k] for k in common_keys])
gnn_matrix = np.array([gnn_data[k] for k in common_keys])

# === Reduce Mistral dimensions if needed ===
original_dim = mistral_matrix.shape[1]
if original_dim != target_dim:
    svd = TruncatedSVD(n_components=target_dim)
    mistral_matrix = svd.fit_transform(mistral_matrix)

# === Combine embeddings ===
fused_matrix = alpha * mistral_matrix + beta * gnn_matrix

# === Write fused output ===
fused_dict = {
    key: fused_matrix[i].tolist()
    for i, key in enumerate(common_keys)
}

os.makedirs("output", exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(fused_dict, f, indent=2)

print(f"   Fused embeddings saved to: {output_path}")
print(f"   Total methods fused: {len(fused_dict)}")
print(f"   Mistral dim: {original_dim} → {target_dim} | GNN dim: {gnn_matrix.shape[1]}")
