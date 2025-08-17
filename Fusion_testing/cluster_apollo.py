# cluster_apollo.py

import json
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import os

# === Paths ===
embedding_path = "output/fused_apollo_embeddings.json"
cluster_output_path = "output/predicted_clusters_apollo.json"

# === Load fused embeddings ===
with open(embedding_path, "r", encoding="utf-8") as f:
    data = json.load(f)

method_names = list(data.keys())
X = np.array([data[k] for k in method_names])

# === Clustering ===
n_clusters = 50  # Adjust based on dataset; Apollo usually has 40–60 services
model = AgglomerativeClustering(n_clusters=n_clusters)
labels = model.fit_predict(X)

# === Save predicted clusters ===
result = {}
for i, label in enumerate(labels):
    cluster_id = str(label)
    result.setdefault(cluster_id, []).append(method_names[i])

os.makedirs("output", exist_ok=True)
with open(cluster_output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(f"Clustering done. Saved to {cluster_output_path}")
print(f"   Total clusters: {n_clusters}")
