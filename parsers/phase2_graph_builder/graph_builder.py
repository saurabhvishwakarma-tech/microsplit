import json
import os
import networkx as nx

# === Step 2.1: Define Input and Output Paths ===
GRAPH_INPUT_DIR = "C:/Users/Saurabh/Microsplit/parsers/phase1_parser/graphs"
GRAPH_OUTPUT_DIR = "C:/Users/Saurabh/Microsplit/parsers/phase2_graph_builder/output"
os.makedirs(GRAPH_OUTPUT_DIR, exist_ok=True)

# === Step 2.2: Load Phase 1 JSONs ===
with open(os.path.join(GRAPH_INPUT_DIR, "methodsapollo.json"), "r", encoding="utf-8") as f:
    methods = json.load(f)

with open(os.path.join(GRAPH_INPUT_DIR, "callsapollo.json"), "r", encoding="utf-8") as f:
    calls = json.load(f)

# === Step 2.3: Initialize Directed Graph ===
G = nx.DiGraph()

# === Step 2.4: Extract valid method full names ===
method_fullnames = set()
for m in methods:
    method_fullnames.add(m["fullName"])

# === Step 2.5: Add nodes ===
for full_name in method_fullnames:
    G.add_node(full_name)

# === Step 2.6: Add edges from calls.json ===
for call in calls:
    src = call["source"]
    tgt = call["target"]
    if src in method_fullnames and tgt in method_fullnames:
        G.add_edge(src, tgt)

# === Step 2.7: Map method full names to indices ===
method_to_index = {name: i for i, name in enumerate(G.nodes())}
index_to_method = {i: name for name, i in method_to_index.items()}

# === Step 2.8: Save Graph Edges as JSON ===
graph_edges = [{"source": method_to_index[src], "target": method_to_index[tgt]} for src, tgt in G.edges()]

with open(os.path.join(GRAPH_OUTPUT_DIR, "method_graphapollo.json"), "w", encoding="utf-8") as f:
    json.dump(graph_edges, f, indent=2)

with open(os.path.join(GRAPH_OUTPUT_DIR, "method_indexapollo.json"), "w", encoding="utf-8") as f:
    json.dump(method_to_index, f, indent=2)

with open(os.path.join(GRAPH_OUTPUT_DIR, "index_to_methodapollo.json"), "w", encoding="utf-8") as f:
    json.dump(index_to_method, f, indent=2)

print("Phase 2 complete. Outputs saved in 'phase2_graph_builder/output/'")
