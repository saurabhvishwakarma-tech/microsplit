import numpy as np
import networkx as nx
import json
from community import community_louvain
from tqdm import tqdm

# === Config ===
SIM_MATRIX_PATH = "combined_similarity_matrix_filtered_80_20.npy"
METHOD_NAMES_PATH = "combined_embeddings_filtered_80_20.json"
OUTPUT_PATH = "louvain_clusters.json"
SIMILARITY_THRESHOLD = 0.90  # Try 0.88–0.93 for tuning

# === Load Data ===
print(" Loading data...")
sim_matrix = np.load(SIM_MATRIX_PATH)

with open(METHOD_NAMES_PATH, "r", encoding="utf-8") as f:
    method_dict = json.load(f)
method_list = list(method_dict.keys())

assert sim_matrix.shape[0] == len(method_list), "❌ Mismatch between similarity matrix and method names."

# === Build Similarity Graph ===
print(" Building similarity graph...")
G = nx.Graph()
for i in tqdm(range(len(method_list))):
    G.add_node(i, name=method_list[i])
    for j in range(i + 1, len(method_list)):
        sim = sim_matrix[i, j]
        if sim >= SIMILARITY_THRESHOLD:
            G.add_edge(i, j, weight=sim)

# === Louvain Clustering ===
print(" Running Louvain clustering...")
partition = community_louvain.best_partition(G, weight="weight")

# === Format & Save Output ===
clusters = {}
for node_idx, cluster_id in partition.items():
    method = method_list[node_idx]
    clusters.setdefault(cluster_id, []).append(method)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(clusters, f, indent=2)

print(f" Found {len(clusters)} clusters.")
print(f" Clusters saved to: {OUTPUT_PATH}")
