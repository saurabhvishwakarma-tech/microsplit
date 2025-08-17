import json

# Updated paths
structural_path = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\gin_structural_embeddings.json"
semantic_path = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\mistral_output.json"

# Load structural embeddings
with open(structural_path, "r", encoding="utf-8") as f:
    structural = json.load(f)

# Load semantic embeddings
with open(semantic_path, "r", encoding="utf-8") as f:
    semantic = json.load(f)

print(f"✅ Loaded {len(structural)} structural vectors")
print(f"✅ Loaded {len(semantic)} semantic entries")
