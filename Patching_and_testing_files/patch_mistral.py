import json

INPUT_PATH = "mistral_output.json"
OUTPUT_PATH = "mistral_output_patched.json"

# Keywords that indicate service logic
SERVICE_KEYWORDS = [
    "getPet", "getPets", "savePet", "deletePet", "addVisit", "saveVisit", "deleteVisit",
    "getOwner", "saveOwner", "deleteOwner", "updateOwner", "getVisit", "create", "process", "register"
]

# Grouping hints based on domain logic
GROUP_HINTS = {
    "getPet": ["savePet", "updatePet", "deletePet"],
    "addVisit": ["saveVisit", "deleteVisit", "removeVisitFromPet"],
    "getPets": ["addPet", "removePet", "updatePet"],
    "getOwner": ["saveOwner", "deleteOwner", "updateOwner"],
    "saveOwner": ["updateOwner", "deleteOwner", "getOwner"]
}

def should_be_service(method_name):
    return any(key in method_name for key in SERVICE_KEYWORDS)

def infer_groups(method_name):
    for key, group in GROUP_HINTS.items():
        if key in method_name:
            return list(set(group + [key]))
    return []

def infer_service_name(method_name):
    if "Pet" in method_name:
        return "PetManagementService"
    elif "Owner" in method_name:
        return "OwnerService"
    elif "Visit" in method_name:
        return "VisitService"
    else:
        return "ApplicationService"

def normalize_group_with(group_with, all_names):
    return [name for name in group_with if name in all_names]

def enforce_mutual_groups(entries_by_name):
    for method, entry in entries_by_name.items():
        for peer in entry.get("group_with", []):
            if peer in entries_by_name:
                peer_entry = entries_by_name[peer]
                peer_group = set(peer_entry.get("group_with", []))
                if method not in peer_group:
                    peer_group.add(method)
                    peer_entry["group_with"] = list(peer_group)

def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    method_names = {entry["fullName"] for entry in data}
    entries_by_name = {entry["fullName"]: entry for entry in data}

    # First pass: apply patches
    for entry in data:
        method = entry["fullName"]

        # Mark as service if keyword matches
        if entry["can_be_service"] == "no" and should_be_service(method):
            entry["can_be_service"] = "yes"
            print(f"✅ Marked as service: {method}")

        # Fix service name
        if entry["can_be_service"] == "yes" and not entry.get("suggested_service_name"):
            entry["suggested_service_name"] = infer_service_name(method)
            print(f"🧭 Assigned service name to: {method}")

        # Patch group_with
        inferred = infer_groups(method)
        if inferred:
            existing = set(entry.get("group_with", []))
            entry["group_with"] = list(existing.union(inferred))

        # Normalize invalid names
        entry["group_with"] = normalize_group_with(entry.get("group_with", []), method_names)

    # Second pass: enforce mutual group_with entries
    enforce_mutual_groups(entries_by_name)

    # Write output
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(f"\n🎯 Done. Patched output saved to: {OUTPUT_PATH}")
    print(f"📦 Total methods processed: {len(data)}")

if __name__ == "__main__":
    main()
