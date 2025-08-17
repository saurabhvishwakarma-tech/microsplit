import json
import re

# === Config ===
INPUT_PATH = "combined_embeddings.json"
OUTPUT_PATH = "combined_embeddings_filtered.json"

# === Define exclusion patterns ===
EXCLUDE_PATTERNS = [
    r'\btest\w*\b',              # test, tests, testFoo
    r'\bTest\w*\b',              # TestSomething
    r'\.main\(',                 # main() method
    r'\.container\(',            # container() method
    r'\.config\(',               # config() method
    r'Mock',                     # any mock-related
    r'Application',              # app runners
    r'IntegrationTest',          # integration tests
    r'Setup', r'Cleanup',        # setup/cleanup utils
]

def is_valid_method(name):
    return not any(re.search(pattern, name) for pattern in EXCLUDE_PATTERNS)

# === Load original embeddings ===
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# === Filter methods ===
filtered_data = {k: v for k, v in data.items() if is_valid_method(k)}

print(f" Original methods: {len(data)}")
print(f" Filtered methods: {len(filtered_data)}")

# === Save filtered output ===
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(filtered_data, f, indent=2)

print(f" Filtered embeddings saved to: {OUTPUT_PATH}")
