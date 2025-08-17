
import json
from collections import defaultdict
from sklearn.metrics import f1_score, normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import numpy as np

# === Load Files ===
with open("ground_truth_labels_microdec_petclinic_full.json", "r") as f:
    ground_truth = json.load(f)

with open("hybrid_predicted_clusters.json", "r") as f:
    predicted = json.load(f)

# === Keep Only Common Methods ===
common_methods = set(ground_truth.keys()) & set(predicted.keys())
print(f" Matched methods: {len(common_methods)}")

gt_labels = [ground_truth[m] for m in common_methods]
pred_labels = [predicted[m] for m in common_methods]

# === Map service names and cluster IDs to integers ===
service_to_id = {name: idx for idx, name in enumerate(set(gt_labels))}
cluster_to_id = {cid: idx for idx, cid in enumerate(set(pred_labels))}

gt_ids = [service_to_id[label] for label in gt_labels]
pred_ids = [cluster_to_id[label] for label in pred_labels]

# === Create confusion matrix ===
num_gt = len(set(gt_ids))
num_pred = len(set(pred_ids))
conf_matrix = np.zeros((num_gt, num_pred), dtype=int)

for gt, pred in zip(gt_ids, pred_ids):
    conf_matrix[gt, pred] += 1

# === Hungarian Matching ===
row_ind, col_ind = linear_sum_assignment(-conf_matrix)
pred_to_gt_map = {col: row for row, col in zip(row_ind, col_ind)}
mapped_pred_ids = [pred_to_gt_map.get(cluster_to_id[label], -1) for label in pred_labels]

# === Evaluation ===
f1 = f1_score(gt_ids, mapped_pred_ids, average="macro")
nmi = normalized_mutual_info_score(gt_ids, pred_ids)
ari = adjusted_rand_score(gt_ids, pred_ids)

print("\n Evaluation Results (Hybrid Clustering):")
print(f" F1 Score:         {f1:.4f}")
print(f" NMI:              {nmi:.4f}")
print(f" ARI:              {ari:.4f}")
