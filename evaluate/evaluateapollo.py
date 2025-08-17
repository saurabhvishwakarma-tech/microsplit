import json
from sklearn.metrics import f1_score, adjusted_rand_score, normalized_mutual_info_score

# Load ground truth
with open("groundtruthapollo.json", "r") as f:
    ground_truth = json.load(f)

# Load predicted clusters
with open("predicted_clusters_apollo.json", "r") as f:
    predicted_clusters = json.load(f)

# Invert predicted clusters to method:cluster
predicted_labels_dict = {}
for cluster_id, methods in predicted_clusters.items():
    for method in methods:
        predicted_labels_dict[method] = int(cluster_id)

# Prepare true and predicted label lists
methods = list(ground_truth.keys())
y_true = [ground_truth.get(method, -1) for method in methods]
y_pred = [predicted_labels_dict.get(method, -1) for method in methods]

# Calculate metrics
f1 = f1_score(y_true, y_pred, average="macro")
ari = adjusted_rand_score(y_true, y_pred)
nmi = normalized_mutual_info_score(y_true, y_pred)

print("Evaluation Results for Apollo Predicted Clusters (Version 1):")
print(f"F1-score (macro): {f1:.4f}")
print(f"Adjusted Rand Index (ARI): {ari:.4f}")
print(f"Normalized Mutual Information (NMI): {nmi:.4f}")
