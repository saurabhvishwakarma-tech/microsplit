import numpy as np
import networkx as nx
import json
from community import community_louvain
from tqdm import tqdm

# Paths 
SIM_MATRIX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\combined_similarity_matrix.npy"
METHOD_NAMES_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\method_names_used.json"
GROUND_TRUTH_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\ground_truth_labels.json"
CLUSTERS_OUTPUT_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\louvain_clusters.json"

# Parameters 
SIMILARITY_THRESHOLD = 0.92  #Tune this between 0.90 - 0.95

# Load Data 
print("Loading similarity matrix and method names...")
sim_matrix = np.load(SIM_MATRIX_PATH)

with open(METHOD_NAMES_PATH, "r", encoding="utf-8") as f:
    method_names = json.load(f)

with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)

valid_methods = set(ground_truth.keys())

assert sim_matrix.shape[0] == len(method_names), "❌ Shape mismatch between similarity matrix and method names."

#  Step 2: Filter Method Indices Based on Ground Truth ===
print("Filtering methods to include only those present in ground truth...")
filtered_indices = [i for i, name in enumerate(method_names) if name in valid_methods]
index_map = {original_idx: new_idx for new_idx, original_idx in enumerate(filtered_indices)}
filtered_names = [method_names[i] for i in filtered_indices]

#  Step 3: Build Similarity Graph ===
print("🛠️ Building similarity graph from filtered methods...")
G = nx.Graph()

for i_local, i_global in enumerate(filtered_indices):
    G.add_node(i_local, name=method_names[i_global])
    for j_local, j_global in enumerate(filtered_indices[i_local + 1:], start=i_local + 1):
        weight = sim_matrix[i_global, j_global]
        if weight >= SIMILARITY_THRESHOLD:
            G.add_edge(i_local, j_local, weight=weight)

print(f"Graph built with {len(G.nodes)} nodes and {len(G.edges)} edges.")

#  Step 4: Apply Louvain Clustering ===
print("Applying Louvain community detection...")
partition = community_louvain.best_partition(G, weight="weight")

#  Step 5: Format & Save Output ===
clusters = {}
for node_index, cluster_id in partition.items():
    method = filtered_names[node_index]
    clusters.setdefault(cluster_id, []).append(method)

with open(CLUSTERS_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(clusters, f, indent=2)

print(f"Clustering complete. Found {len(clusters)} clusters.")
print(f"Output saved to: {CLUSTERS_OUTPUT_PATH}")
