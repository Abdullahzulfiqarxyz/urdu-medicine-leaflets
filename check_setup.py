"""Quick check before generating: corpus, split and exemplars are present and consistent."""
import json, os, sys
from leaflets.textutils import leaflet_to_text
ok = True
if not os.path.exists("data/leaflets.jsonl"):
    sys.exit("data/leaflets.jsonl is missing. Run 01_fetch_leaflets.py first (step 2 of run_all.ipynb).")
L = {l["id"]: l for l in map(json.loads, open("data/leaflets.jsonl", encoding="utf-8"))}
sp = json.load(open("data/splits.json"))
ex = [json.loads(l) for l in open("data/exemplars.jsonl", encoding="utf-8")]
print(f"leaflets: {len(L)}   test: {len(sp['test'])}   exemplars: {[e['id'] for e in ex]}")
if not os.path.exists("data/leaflets_raw.jsonl"):
    print("WARNING: leaflets are not cleaned yet. Run 01b_clean_leaflets.py (step 2 of run_all.ipynb).") ; ok = False
for e in ex:
    if e["id"] not in L:
        print(f"ERROR: exemplar {e['id']} not in corpus"); ok = False; continue
    if L[e["id"]]["drug"] != e["drug"]:
        print(f"ERROR: {e['id']} is {L[e['id']]['drug']} in the corpus but {e['drug']} in exemplars"); ok = False
    elif leaflet_to_text(L[e["id"]]) != e["english"]:
        print(f"note: {e['id']} {e['drug']}: the label text differs slightly from the one the exemplar was written from "
              "(openFDA may have updated it). Fine to continue.")
print("setup OK" if ok else "fix the problems above before generating")
