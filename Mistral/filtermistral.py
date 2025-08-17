import json

# === Paths ===
MISTRAL_PATH = "mistral_embeddings.json"              # unfiltered
GRAPHSAGE_PATH = "graphsage_embeddings_normalized.json" # valid methods
OUTPUT_PATH = "mistral_embeddings_filtered.json"

# === Load embeddings ===
with open(MISTRAL_PATH, "r", encoding="utf-8") as f:
    mistral = json.load(f)

with open(GRAPHSAGE_PATH, "r", encoding="utf-8") as f:
    graphsage = json.load(f)

graphsage_keys = set(graphsage.keys())

# === Filter logic ===
filtered = {}
for method, vec in mistral.items():
    lower = method.lower()
    if (
        "test" in lower or "helper" in lower
        or method not in graphsage_keys
        or sum(abs(x) for x in vec) < 1e-6  # skip nearly zero vectors
    ):
        continue
    filtered[method] = vec

# === Save output ===
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(filtered, f, indent=2)

print(f" Filtered embeddings saved to: {OUTPUT_PATH}")
print(f" Remaining methods: {len(filtered)}")
