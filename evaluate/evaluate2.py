import json
import os
import numpy as np
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from collections import defaultdict
from tqdm import tqdm

# === Config Paths ===
PREDICTED_CLUSTER_PATH = "louvain_clusters.json"  # Your clustering output
GROUND_TRUTH_PATH = "ground_truth_labels.json"    # Format: {method: label}
METHOD_NAMES_PATH = "combined_embeddings_filtered.json"

# === Load Data ===
def load_clusters(path):
    with open(path, "r", encoding="utf-8") as f:
        clusters = json.load(f)
    cluster_map = {}
    for cid, methods in clusters.items():
        for m in methods:
            cluster_map[m] = int(cid)
    return cluster_map

def load_ground_truth(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_all_methods(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# === Align Data ===
def align_labels(gt_labels, pred_labels, method_list):
    y_true, y_pred, matched = [], [], []
    for method in method_list:
        if method in gt_labels and method in pred_labels:
            y_true.append(gt_labels[method])
            y_pred.append(pred_labels[method])
            matched.append(method)
    return y_true, y_pred, matched

# === Microservice F1 Score ===
def microservice_f1_score(gt_labels, pred_labels, method_list):
    label_set = sorted(list(set(gt_labels.values())))
    label_to_idx = {label: idx for idx, label in enumerate(label_set)}

    y_true, y_pred, _ = align_labels(gt_labels, pred_labels, method_list)

    # Convert to binary multilabel matrix for microservice F1
    y_true_bin = np.zeros((len(y_true), len(label_set)))
    y_pred_bin = np.zeros_like(y_true_bin)
    for i, (true_lbl, pred_lbl) in enumerate(zip(y_true, y_pred)):
        y_true_bin[i][label_to_idx[true_lbl]] = 1
        y_pred_bin[i][label_to_idx.get(pred_lbl, 0)] = 1

    return f1_score(y_true_bin, y_pred_bin, average='macro')

# === Main Evaluation ===
if __name__ == "__main__":
    print(" Evaluating clustering results...")

    predicted = load_clusters(PREDICTED_CLUSTER_PATH)
    ground_truth = load_ground_truth(GROUND_TRUTH_PATH)
    method_list = load_all_methods(METHOD_NAMES_PATH)

    y_true, y_pred, matched_methods = align_labels(ground_truth, predicted, method_list)

    print(f" Total methods in prediction: {len(predicted)}")
    print(f" Total methods in ground truth: {len(ground_truth)}")
    print(f" Matched methods: {len(matched_methods)}")

    if len(matched_methods) == 0:
        print(" No matched methods found for evaluation.")
        exit(1)

    # Compute Metrics
    nmi = normalized_mutual_info_score(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    f1 = microservice_f1_score(dict(zip(matched_methods, y_true)), dict(zip(matched_methods, y_pred)), matched_methods)

    print(f"\n NMI: {nmi:.4f}")
    print(f" ARI: {ari:.4f}")
    print(f" Microservice F1: {f1:.4f}")
