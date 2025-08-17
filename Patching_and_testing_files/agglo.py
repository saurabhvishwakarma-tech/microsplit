import numpy as np
import json
from sklearn.cluster import AgglomerativeClustering

# === Paths ===
SIM_MATRIX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\combined_similarity_matrix.npy"
METHOD_INDEX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\method_index.json"
PREDICTED_LABELS_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\predicted_labels.json"

# === Step 1: Load similarity matrix ===
sim_matrix = np.load(SIM_MATRIX_PATH)
dist_matrix = 1.0 - sim_matrix  # Convert similarity to distance

# === Step 2: Agglomerative Clustering with threshold (auto clusters)
model = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=0.25,  # tweak this value for more or fewer clusters
    metric='precomputed',
    linkage='average'
)
cluster_labels = model.fit_predict(dist_matrix)

# === Step 3: Map method indices back to names ===
with open(METHOD_INDEX_PATH, "r", encoding="utf-8") as f:
    method_index = json.load(f)
index_to_method = {v: k for k, v in method_index.items()}
predicted_clusters = {index_to_method[i]: int(label) for i, label in enumerate(cluster_labels)}

# === Step 4: Save predicted labels
with open(PREDICTED_LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(predicted_clusters, f, indent=2)

print(f"✅ Agglomerative clustering done.")
print(f"🔢 Total clusters formed: {len(set(cluster_labels))}")
