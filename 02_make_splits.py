"""Hold out exemplar leaflets for few-shot prompting and write the exemplar sheet.

The held-out leaflets are never evaluated. The team writes (or corrects) a gold
plain-language Urdu and Roman Urdu version of each in data/exemplars.jsonl.
"""
import json, random, argparse, yaml, os
from leaflets.textutils import leaflet_to_text

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml")
cfg = yaml.safe_load(open(ap.parse_args().config))
leaflets = [json.loads(l) for l in open(cfg["data"]["leaflets_out"], encoding="utf-8")]
# exemplars: the leaflets with all five sections, chosen with a fixed seed
if os.path.exists("data/splits.json"):
    print("data/splits.json already exists; keeping it (delete it only if you want a new split AND new exemplars)")
    raise SystemExit
complete = [l for l in leaflets if not l["missing"]]
rng = random.Random(42)
ex_ids = sorted(rng.sample([l["id"] for l in complete], cfg["data"]["n_exemplar_leaflets"]))
test_ids = [l["id"] for l in leaflets if l["id"] not in ex_ids]
json.dump({"exemplar": ex_ids, "test": test_ids}, open("data/splits.json", "w"), indent=1)
print(f"exemplar={len(ex_ids)} test={len(test_ids)}")

path = "data/exemplars.jsonl"
if os.path.exists(path):
    print(f"{path} exists; not overwriting"); raise SystemExit
with open(path, "w", encoding="utf-8") as f:
    for l in leaflets:
        if l["id"] in ex_ids:
            f.write(json.dumps({"id": l["id"], "drug": l["drug"], "english": leaflet_to_text(l),
                                "urdu": "TODO", "roman_urdu": "TODO"}, ensure_ascii=False) + "\n")
print(f"wrote {path}: fill the urdu / roman_urdu fields (or run 03 with --draft-exemplars, then correct)")
