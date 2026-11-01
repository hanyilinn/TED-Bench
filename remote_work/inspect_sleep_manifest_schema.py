import json
from pathlib import Path


for name in ["attnsleep_v2_sample_manifest.json", "sample_deepsleepnet_manifest.json"]:
    path = Path(__file__).with_name(name)
    data = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n{name}")
    print("top_keys:", sorted(data))
    for key in [
        "dataset", "paradigm", "split_id", "classifier", "status",
        "alpha", "revision", "source_manifest", "provenance",
    ]:
        if key in data:
            value = data[key]
            if isinstance(value, (dict, list)):
                print(key, type(value).__name__, "keys=" + str(sorted(value) if isinstance(value, dict) else len(value)))
            else:
                print(key, value)
    results = data.get("results", {})
    print("results_type:", type(results).__name__)
    if isinstance(results, dict):
        print("results_keys:", list(results)[:8])
        first = next(iter(results.values()), None)
    else:
        print("results_len:", len(results))
        first = results[0] if results else None
    if first is not None:
        print("first_result:", json.dumps(first, ensure_ascii=False)[:1800])
    print("split_meta:", json.dumps(data.get("split_meta"), ensure_ascii=False)[:1200])
    print("identity:", json.dumps(data.get("identity"), ensure_ascii=False)[:1800])
    conditions = data.get("conditions", [])
    print("conditions_type_len:", type(conditions).__name__, len(conditions))
    if conditions:
        if isinstance(conditions, dict):
            key = next(iter(conditions))
            print("first_condition_key:", key)
            value = conditions[key]
        else:
            value = conditions[0]
        print("first_condition:", json.dumps(value, ensure_ascii=False)[:3500])
