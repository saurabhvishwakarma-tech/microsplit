import json
import numpy as np

with open("graphsage_embeddings_normalized.json", "r") as f:
    embeddings = json.load(f)

vectors = list(embeddings.values())
vectors = np.array(vectors)

print(f" Total embeddings: {len(vectors)}")
print(f"Vector dimension: {len(vectors[0])}")
print(f" Min: {vectors.min():.4f}, Max: {vectors.max():.4f}, Mean: {vectors.mean():.4f}, Std: {vectors.std():.4f}")
