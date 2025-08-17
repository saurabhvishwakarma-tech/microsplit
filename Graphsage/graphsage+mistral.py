import json
import numpy as np

# Load all data
with open("graphsage_embeddings_normalized.json") as f:
    gs = json.load(f)
with open("mistral_output.json") as f:
    mistral_raw = json.load(f)
with open("ground_truth_labels_microdec_petclinic_full.json") as f:
    gt = json.load(f)

# Prepare Mistral dict from raw
mistral = {}
for item in mistral_raw:
    name = item.get("fullName")
    vec = item.get("embedding") or item.get("vector")
    if name and vec:
        mistral[name] = vec

# Use raw matching (no formatting)
common = set(gs.keys()) & set(mistral.keys()) & set(gt.keys())
print(f" Using {len(common)} exact matches (raw method names)")

# Merge
hybrid = {}
def norm(v): return (np.array(v) / np.linalg.norm(v)).tolist()

for m in common:
    gs_vec = norm(gs[m])
    ms_vec = norm(mistral[m])
    hybrid[m] = np.mean([gs_vec, ms_vec], axis=0).tolist()

with open("hybrid_embeddings_filtered.json", "w") as f:
    json.dump(hybrid, f, indent=2)

print(" Final file saved: hybrid_embeddings_filtered.json")
