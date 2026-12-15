import json
train = {json.loads(l)["normalized_label"] for l in open("manifests/train_human.jsonl")}
for name in ["dev_1k", "test_1k"]:
    rows = [json.loads(l) for l in open(f"manifests/{name}.jsonl")]
    seen = sum(r["normalized_label"] in train for r in rows)
    print(f"{name}: {seen}/{len(rows)} labels ({seen/len(rows):.0%}) also appear in training")