"""Build the 50-leaflet English corpus from public-domain US drug labels (openFDA).

Each leaflet keeps five patient-relevant sections, truncated to a fixed word budget,
and records the label's set_id so the corpus can be rebuilt exactly.
Run on Colab:  python 01_fetch_leaflets.py
"""
import json, re, time, argparse
import requests, yaml, os

API = "https://api.fda.gov/drug/label.json"
ALIASES = {"salbutamol": "albuterol", "prednisolone": "prednisolone", "ferrous sulfate": "ferrous sulfate"}
# openFDA field(s) that feed each leaflet section, in order of preference
FIELDS = {
    "indications": ["indications_and_usage", "purpose"],
    "dosage": ["dosage_and_administration", "directions"],
    "contraindications": ["contraindications", "do_not_use"],
    "warnings": ["warnings_and_cautions", "warnings", "boxed_warning", "stop_use", "ask_doctor"],
    "side_effects": ["adverse_reactions"],
}

def clean(text):
    text = re.sub(r"\(\s*\d+(\.\d+)*\s*\)", " ", text)          # cross-refs like (5.1)
    text = re.sub(r"^\s*\d+(\.\d+)*\s+[A-Z][A-Z &]+\s", " ", text)  # leading "2 DOSAGE AND ADMINISTRATION"
    text = re.sub(r"\[\s*see[^\]]*\]", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

def truncate_sentences(text, max_words):
    out, n = [], 0
    for s in re.split(r"(?<=[.!?])\s+", text):
        w = len(s.split())
        if n + w > max_words and out:
            break
        out.append(s); n += w
    return " ".join(out)

def fetch(generic):
    name = ALIASES.get(generic, generic)
    q = f'openfda.generic_name:"{name}"'
    r = requests.get(API, params={"search": q, "limit": 10}, timeout=30)
    if r.status_code != 200:
        return None
    # prefer the label that fills the most sections
    best, best_score = None, -1
    for lab in r.json().get("results", []):
        score = sum(any(f in lab for f in fs) for fs in FIELDS.values())
        if score > best_score:
            best, best_score = lab, score
    return best

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="config.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    drugs = [l.split("#")[0].strip() for l in open(cfg["data"]["drug_list"]) if l.split("#")[0].strip()]
    if os.path.exists(cfg["data"]["leaflets_out"]):
        print(f'{cfg["data"]["leaflets_out"]} already exists; not fetching again (delete it to re-fetch)'); return
    # raw text is written first; 01b_clean_leaflets.py then cleans it (the exemplars were written from that cleaned text)
    out = open(cfg["data"]["leaflets_out"], "w", encoding="utf-8")
    kept = 0
    for i, d in enumerate(drugs):
        lab = fetch(d)
        if lab is None:
            print(f"[skip] {d}: no label"); continue
        sections = {}
        for sec, fs in FIELDS.items():
            txt = " ".join(clean(" ".join(lab[f])) for f in fs if f in lab)
            sections[sec] = truncate_sentences(txt, cfg["data"]["max_words_per_section"])
        missing = [s for s, t in sections.items() if not t]
        rec = {"id": f"L{i+1:02d}", "drug": d, "set_id": lab.get("set_id"),
               "effective_time": lab.get("effective_time"), "sections": sections, "missing": missing}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); kept += 1
        print(f"[ok] {rec['id']} {d} missing={missing}")
        time.sleep(0.3)   # openFDA allows 240 req/min without a key
    print(f"wrote {kept} leaflets to {cfg['data']['leaflets_out']}")

if __name__ == "__main__":
    main()
