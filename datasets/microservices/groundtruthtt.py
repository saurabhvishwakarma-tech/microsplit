import os
import json

TRAIN_TICKET_PATH = "train-ticket"
GROUND_TRUTH_OUTPUT = "ground_truth_labels.json"

ground_truth = {}

#Loop through all subfolders representing services
for folder in os.listdir(TRAIN_TICKET_PATH):
    if folder.startswith("ts-") and os.path.isdir(os.path.join(TRAIN_TICKET_PATH, folder)):
        service_name = folder.replace("ts-", "").replace("-service", "").capitalize() + "Service"
        for root, dirs, files in os.walk(os.path.join(TRAIN_TICKET_PATH, folder)):
            for file in files:
                if file.endswith(".java"):
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            content = f.read()
                            class_name = file.replace(".java", "")
                            lines = content.splitlines()
                            for line in lines:
                                line = line.strip()
                                if line.startswith("public") and ("class" in line or "interface" in line):
                                    break  # stop parsing here, only methods matter
                                if line.startswith("public") and "(" in line and ")" in line and "class" not in line:
                                    method_signature = f"{file_path}::{line}"
                                    ground_truth[method_signature] = service_name
                    except Exception as e:
                        print(f"Error reading {file_path}: {e}")

with open(GROUND_TRUTH_OUTPUT, "w", encoding="utf-8") as f:
    json.dump(ground_truth, f, indent=2)

print(f" Saved ground truth to: {GROUND_TRUTH_OUTPUT}")
