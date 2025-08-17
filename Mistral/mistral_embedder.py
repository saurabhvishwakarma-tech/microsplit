import json
import subprocess
import time
import os

METHODS_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase1_parser\graphs\methodsapollo.json"
OUTPUT_PATH = r"C:\Users\Saurabh\Microsplit\parsers\phase2_graph_builder\output\mistral_outputtrainticket.json"
MODEL_NAME = "mistral"

def clean_code(code):
    return code.replace('\\r\\n', '\n').replace('\u003d', '=').replace('\\"', '"').strip()

def build_prompt(method_name, body):
    return f"""
You are an expert software architect and technical documentation writer. Your task is to carefully analyze the given Java method and produce an informative JSON output that will help categorize the method for service-oriented design and clustering.

Focus on these three goals:
1. Provide a detailed, domain-specific summary explaining what this method does, who uses it, and what its impact is.
2. Decide whether it is a good candidate for extraction into a microservice (i.e., performs distinct business logic, handles data persistence, or coordinates domain behavior).
3. Identify related method names that belong in the same logical service group.

Respond ONLY in the following JSON format:
{{
  "summary": "Detailed description of what the method does and how it contributes to the system.",
  "can_be_service": "yes" or "no",
  "suggested_service_name": "MeaningfulServiceName or null",
  "group_with": ["relatedMethod1", "relatedMethod2", ...]
}}

Guidelines:
- If the method directly processes entities, saves to a repository, or handles domain coordination, it **can_be_service = yes**.
- If the method simply gets or sets a field, formats data, or performs trivial computation, it **can_be_service = no**.
- Use clear and distinct names like "PetManagementService", "VisitProcessingService", or "BillingService".
- If a method is utility or framework boilerplate (like `toString`, `setId`, `equals`, etc.), set group_with = [].

Examples:

Method:
public class VisitController {{
  public Visit saveVisit(Visit visit) {{
    return visitRepository.save(visit);
  }}
}}

Response:
{{
  "summary": "Saves a Visit entity to the database and returns the persisted object.",
  "can_be_service": "yes",
  "suggested_service_name": "VisitManagementService",
  "group_with": ["getVisit", "updateVisit", "deleteVisit"]
}}

Method:
public String formatDate(LocalDate date) {{
  return date.toString();
}}

Response:
{{
  "summary": "Formats a LocalDate object into a string representation.",
  "can_be_service": "no",
  "suggested_service_name": null,
  "group_with": ["parseDate"]
}}

Now analyze this Java method and respond in JSON format.

Method Name:
{method_name}

Java Method Body:
{body}
"""


def call_mistral(prompt):
    try:
        result = subprocess.run(
            ["ollama", "run", MODEL_NAME],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60
        )
        return result.stdout.decode("utf-8")
    except Exception as e:
        print(f"Error calling Mistral: {e}")
        return None

def parse_llm_response(response):
    try:
        start = response.index('{')
        end = response.rindex('}') + 1
        json_str = response[start:end]
        parsed = json.loads(json_str)

        # Normalize can_be_service
        if isinstance(parsed.get("can_be_service"), bool):
            parsed["can_be_service"] = "yes" if parsed["can_be_service"] else "no"
        elif isinstance(parsed.get("can_be_service"), str):
            parsed["can_be_service"] = parsed["can_be_service"].strip().lower()

        return parsed
    except:
        return {
            "summary": "Failed to parse",
            "can_be_service": "no",
            "suggested_service_name": None,
            "group_with": []
        }

def main():
    with open(METHODS_PATH, "r", encoding="utf-8") as f:
        methods = json.load(f)

    results = []
    for item in methods:
        method_name = item.get("fullName")
        body = clean_code(item.get("body", ""))

        if not body.strip():
            print(f"Skipping empty method body: {method_name}")
            continue

        prompt = build_prompt(method_name, body)
        print(f"Querying Mistral for: {method_name}")
        response = call_mistral(prompt)

        if not response:
            print("⚠️ Empty response, skipping...")
            continue

        parsed = parse_llm_response(response)
        parsed["fullName"] = method_name
        results.append(parsed)

        time.sleep(1)  # throttle for stability

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Output saved to: {OUTPUT_PATH}")
    print(f"Total methods processed: {len(results)}")

if __name__ == "__main__":
    main()
