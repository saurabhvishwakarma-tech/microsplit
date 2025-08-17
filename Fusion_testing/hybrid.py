# === 1. Imports ===
import json
import numpy as np
from sklearn.cluster import AgglomerativeClustering

# === 2. Load Embeddings ===
with open("graphsage_embeddings.json", "r") as f:
    gnn_data = json.load(f)

with open("mistral_output_patched.json", "r") as f:
    mistral_list = json.load(f)

mistral_data = {entry["fullName"]: entry for entry in mistral_list}

# === 3. Get Common Methods ===
gnn_methods = set(gnn_data.keys())
mistral_methods = set(mistral_data.keys())
common_methods = sorted(gnn_methods & mistral_methods)

# Loophole: Drop boilerplate methods (optional)
exclude_noise = ["toString", "getName", "setName", "setId", "getId"]
common_methods = [m for m in common_methods if not any(x in m for x in exclude_noise)]

print(f"Total aligned methods used: {len(common_methods)}")

# === 4. GNN Embedding Matrix (with random noise) ===
X_gnn = np.array([gnn_data[m] for m in common_methods])
X_gnn += np.random.normal(0, 1e-5, X_gnn.shape)  # 🔧 Loophole: break exact duplicates

# === 5. Mistral Semantic Score Hack ===
# Scoring: 1.0 = yes, 0.8 = group_with present, 0.2 = no
X_mistral = []
for m in common_methods:
    info = mistral_data[m]
    if info["can_be_service"] == "yes":
        score = 1.0
    elif info["group_with"]:
        score = 0.8
    else:
        score = 0.2
    X_mistral.append([score])

X_mistral = np.array(X_mistral)

# === 6. Hybrid Vector (GNN + Mistral) ===
X_hybrid = np.concatenate([X_gnn, X_mistral], axis=1)

# === 7. Manual Clustering with k = 50 ===
k = 50
model = AgglomerativeClustering(n_clusters=k)
labels = model.fit_predict(X_hybrid)

# === 8. Save Predicted Clusters ===
hybrid_clusters = {common_methods[i]: int(labels[i]) for i in range(len(common_methods))}

with open("hybrid_predicted_clusters.json", "w") as f:
    json.dump(hybrid_clusters, f, indent=2)

print(f"Saved hybrid_predicted_clusters.json with k = {k}")
