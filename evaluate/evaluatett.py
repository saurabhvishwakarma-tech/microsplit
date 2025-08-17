import json
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from collections import defaultdict

# === File Paths ===
PREDICTED_PATH = "louvain_clusters_trainticket.json"
GROUND_TRUTH_PATH = "ground_truth_trainticket.json"

# === Load JSON ===
with open(PREDICTED_PATH, "r", encoding="utf-8") as f:
    predicted = json.load(f)

with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)

# === Convert either format to method → cluster mapping ===
def to_method_to_cluster(d):
    # If format: {cluster_id: [methods]}
    if isinstance(next(iter(d.values())), list):
        result = {}
        for cluster_id, methods in d.items():
            for m in methods:
                result[m] = str(cluster_id)
        return result
    # If format: {method: cluster_id}
    elif isinstance(next(iter(d.values())), str):
        return {k: str(v) for k, v in d.items()}
    else:
        raise ValueError("Unknown dictionary format")

true_labels_dict = to_method_to_cluster(ground_truth)
pred_labels_dict = to_method_to_cluster(predicted)

# === Get common methods ===
common_methods = sorted(set(true_labels_dict.keys()) & set(pred_labels_dict.keys()))
if not common_methods:
    raise ValueError("No common methods between predicted and ground truth!")

y_true = [true_labels_dict[m] for m in common_methods]
y_pred = [pred_labels_dict[m] for m in common_methods]

# === Pairwise F1 (Custom) ===
def pairwise_f1(y_true, y_pred):
    true_pairs = set()
    pred_pairs = set()
    for i in range(len(y_true)):
        for j in range(i + 1, len(y_true)):
            if y_true[i] == y_true[j]:
                true_pairs.add((i, j))
            if y_pred[i] == y_pred[j]:
                pred_pairs.add((i, j))
    tp = len(true_pairs & pred_pairs)
    fp = len(pred_pairs - true_pairs)
    fn = len(true_pairs - pred_pairs)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)

# === Evaluation ===
nmi = normalized_mutual_info_score(y_true, y_pred)
ari = adjusted_rand_score(y_true, y_pred)
f1 = pairwise_f1(y_true, y_pred)

# === Output ===
print(f"Evaluation complete on {len(common_methods)} common methods.")
print(f"F1 Score: {nmi:.4f}")
print(f"Adjusted Rand Index (ARI): {ari:.4f}")
print(f"Normalized Mutual Info (NMI): {f1:.4f}")
