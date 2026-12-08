"""Clean an already-fetched data/leaflets.jsonl in place (no internet needed).

Removes label banners, template residue, numeric cross-references, the adverse-event
phone-number sentence and repeated sentences (see leaflets/cleaning.py).
The original is kept once as data/leaflets_raw.jsonl. Safe to run more than once.
  python 01b_clean_leaflets.py
"""
import json, os, shutil, argparse, yaml
from leaflets.cleaning import clean_section

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml")
cfg = yaml.safe_load(open(ap.parse_args().config))
path = cfg["data"]["leaflets_out"]
raw = path.replace(".jsonl", "_raw.jsonl")
if not os.path.exists(raw):
    shutil.copy(path, raw)
    print(f"backup written: {raw}")
rows = [json.loads(l) for l in open(raw, encoding="utf-8")]
before = after = 0
with open(path + ".tmp", "w", encoding="utf-8") as f:
    for r in rows:
        for k, v in r["sections"].items():
            before += len(v.split())
            r["sections"][k] = clean_section(v)
            after += len(r["sections"][k].split())
        r["missing"] = [k for k, v in r["sections"].items() if not v]
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
os.replace(path + ".tmp", path)
print(f"cleaned {len(rows)} leaflets: {before} -> {after} words")
