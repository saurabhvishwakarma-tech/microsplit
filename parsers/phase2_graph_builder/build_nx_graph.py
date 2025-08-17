import json
import networkx as nx
import os
import pickle

# === CONFIGURATION ===
BASE_PATH = "C:/Users/Saurabh/Microsplit/parsers/phase2_graph_builder/output"
EDGES_FILE = os.path.join(BASE_PATH, "method_graph.json")
INDEX_FILE = os.path.join(BASE_PATH, "method_index.json")
OUTPUT_FILE = os.path.join(BASE_PATH, "nx_method_graph.gpickle")

# === LOAD DATA ===
with open(EDGES_FILE, "r", encoding="utf-8") as f:
    edges = json.load(f)

with open(INDEX_FILE, "r", encoding="utf-8") as f:
    index = json.load(f)

# === REVERSE MAPPING (ID → method name) ===
id_to_method = {v: k for k, v in index.items()}

# === CREATE GRAPH ===
G = nx.DiGraph()

# Add nodes
for id_, name in id_to_method.items():
    G.add_node(id_, label=name)

# Add edges
for edge in edges:
    src = edge["source"]
    tgt = edge["target"]
    if src in id_to_method and tgt in id_to_method:
        G.add_edge(src, tgt)

# === SAVE GRAPH SAFELY ===
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(G, f)

print(f" NetworkX graph saved to: {OUTPUT_FILE}")
print(f" Nodes: {G.number_of_nodes()} | 🔁 Edges: {G.number_of_edges()}")
