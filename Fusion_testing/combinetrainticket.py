import json
import os
import numpy as np

# === Paths ===
gnn_path = "output/graphsage_embeddingstrainticket.json"
llm_path = "output/mistral_embeddingstrainticket.json"
out_path = "output/combined_embeddings_trainticket.json"

# === Load embeddings ===
with open(gnn_path, "r", encoding="utf-8") as f:
    gnn_embeddings = json.load(f)

with open(llm_path, "r", encoding="utf-8") as f:
    llm_embeddings = json.load(f)

# === Combine ===
combined_embeddings = {}
missing = 0

for key in gnn_embeddings:
    if key in llm_embeddings:
        gnn_vec = np.array(gnn_embeddings[key])
        llm_vec = np.array(llm_embeddings[key])

        # Normalize (optional but improves clustering)
        gnn_vec = gnn_vec / np.linalg.norm(gnn_vec)
        llm_vec = llm_vec / np.linalg.norm(llm_vec)

        # Weighted concatenation or average
        combined = np.concatenate([gnn_vec, llm_vec])  # or: 0.5 * gnn_vec + 0.5 * llm_vec
        combined_embeddings[key] = combined.tolist()
    else:
        missing += 1

print(f"Combined embeddings for {len(combined_embeddings)} methods")
print(f"Skipped {missing} methods due to missing LLM embeddings")

# === Save ===
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(combined_embeddings, f, indent=2)

print(f"Saved combined embeddings to: {out_path}")
