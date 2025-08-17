import json
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score
from collections import defaultdict
import numpy as np
import os

# === Paths ===
PREDICTED_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\louvain_clusters.json"
GROUND_TRUTH_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\ground_truth_labels_microdec_petclinic_full.json"
METHOD_INDEX_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\method_index.json"

# === Load files ===
with open(PREDICTED_PATH, "r", encoding="utf-8") as f:
    predicted_clusters = json.load(f)

with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as f:
    ground_truth = json.load(f)

with open(METHOD_INDEX_PATH, "r", encoding="utf-8") as f:
    method_index = json.load(f)

# === Build reverse index: method → predicted label
method_to_pred = {}
for label, method_list in predicted_clusters.items():
    for method in method_list:
        method_to_pred[method] = int(label)

# === Align lists
true_labels = []
pred_labels = []
for method, true_service in ground_truth.items():
    if method in method_to_pred:
        true_labels.append(true_service)
        pred_labels.append(method_to_pred[method])

print(f"📊 Matched methods: {len(true_labels)}")

# === Convert true labels to integers for metric compatibility
label_to_int = {label: i for i, label in enumerate(set(true_labels))}
true_labels_int = [label_to_int[lbl] for lbl in true_labels]

# === Compute metrics
nmi = normalized_mutual_info_score(true_labels_int, pred_labels)
ari = adjusted_rand_score(true_labels_int, pred_labels)

# === Micro-averaged F1
def micro_f1(true, pred):
    y_true = np.array(true)
    y_pred = np.array(pred)
    classes = np.unique(y_true)
    f1s = []
    for cls in classes:
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        f1s.append(f1)
    return np.mean(f1s)

f1 = micro_f1(true_labels_int, pred_labels)

print(f"✅ NMI: {nmi:.4f}")
print(f"✅ ARI: {ari:.4f}")
print(f"✅ F1 Score: {f1:.4f}")
