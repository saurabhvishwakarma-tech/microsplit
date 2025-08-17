import json
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import community as community_louvain  # pip install python-louvain
import matplotlib.pyplot as plt

# === Load Combined Embeddings ===
with open("output/combined_embeddings_trainticket.json", "r", encoding="utf-8") as f:
    embeddings_dict = json.load(f)

# === Prepare Data ===
methods = list(embeddings_dict.keys())
vectors = np.array([embeddings_dict[m] for m in methods])

# === Compute Similarity Matrix ===
similarity_matrix = cosine_similarity(vectors)

# === Build Similarity Graph ===
G = nx.Graph()
threshold = 0.75  # tune if needed

for i in range(len(methods)):
    G.add_node(i, label=methods[i])
    for j in range(i + 1, len(methods)):
        sim = similarity_matrix[i, j]
        if sim > threshold:
            G.add_edge(i, j, weight=sim)

# === Apply Louvain Clustering ===
partition = community_louvain.best_partition(G, weight='weight')

# === Convert Cluster Mapping ===
clusters = {}
for node_idx, cluster_id in partition.items():
    method_name = methods[node_idx]
    clusters.setdefault(cluster_id, []).append(method_name)

# === Save Clusters as JSON ===
with open("louvain_clusters_trainticket.json", "w", encoding="utf-8") as f:
    json.dump(clusters, f, indent=2)

print(f"Louvain clustering complete. Found {len(clusters)} clusters.")
print("Saved output to louvain_clusters_trainticket.json")
