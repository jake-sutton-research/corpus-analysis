import json

# Path to JSON files
BACKUP_JSON = "cache/lexicon_cache.json"
OUTPUT_JSON = "cache/lexicon_cache.json"

# Load the backup file
with open(BACKUP_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

for entry in data:
    if entry["rationale"] is None or entry["token"] is None or entry["pos"] is None:
        print("ERROR: Malformed entry!")
        #data.remove(entry)
        continue
    if entry["confidence"] is not None and entry["confidence"] <= 0.7 and entry["ambivalent"] is True:
        print("FLAG: ({0}, {1}) - low-confidence ambivalent!".format(entry["token"], entry["pos"]))
        continue
    if entry["new_score"] is None and entry["modifier_effect"]:
        print("FILTER: ({0}, {1}) - null-scored modifier!".format(entry["token"], entry["pos"]))
        #data.remove(entry)
        continue
    if entry["new_score"] is not None and entry["new_score"] < 0 and ("emoti" in entry["rationale"] or "mood" in entry["rationale"] or "vivid" in entry["rationale"] or "complex" in entry["rationale"] or "atmos" in entry["rationale"]):
        print("FILTER: ({0}, {1}) - negatively scored emotion word!".format(entry["token"], entry["pos"]))
        #data.remove(entry)
        continue
    if entry["new_score"] is not None and entry["new_score"] != 0 and entry["modifier_effect"]:
        print("FILTER: ({0}, {1}) - non-zero modifier!".format(entry["token"], entry["pos"]))
        #data.remove(entry)
        continue

# Output the new file with filtered data
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Filtered JSON written to {OUTPUT_JSON} with {len(data)} entries.")
