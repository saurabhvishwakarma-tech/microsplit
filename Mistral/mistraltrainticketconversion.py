import os
import json
from sentence_transformers import SentenceTransformer

# === Fix Keras 3 compatibility ===
os.environ["USE_TF_KERAS"] = "1"

# === Paths ===
MISTRAL_INPUT = "mistral_outputtrainticket.json"
EMBEDDING_OUTPUT = "mistral_embeddingstrainticket.json"

# === Load Mistral Output ===
with open(MISTRAL_INPUT, "r", encoding="utf-8") as f:
    mistral_data = json.load(f)

# === Extract summaries with fallback ===
method_names = []
summaries = []
for item in mistral_data:
    if "fullName" in item and "summary" in item:
        method_names.append(item["fullName"])
        summaries.append(item["summary"])
    else:
        print(f"⚠️ Skipping entry due to missing fields: {item}")

# === Load sentence embedding model (change model if needed) ===
model = SentenceTransformer("all-MiniLM-L6-v2")

# === Generate embeddings ===
print(" Generating embeddings...")
embeddings = model.encode(summaries, show_progress_bar=True)

# === Save output ===
output = {name: embedding.tolist() for name, embedding in zip(method_names, embeddings)}

with open(EMBEDDING_OUTPUT, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print(f" Mistral embeddings saved to: {EMBEDDING_OUTPUT}")
print(f" Total methods embedded: {len(output)}")
