"""Human safety review and error analysis.

  python 07_annotation.py export --workdir ...   -> annotation_<annotator>.csv (one shuffled sheet per annotator)
  python 07_annotation.py kappa  --workdir ...   -> Cohen's kappa (2 annotators) or Fleiss' kappa (3+) per question + majority labels
  python 07_annotation.py errors --workdir ...   -> error_sample.csv for qualitative error analysis

Each sheet row asks three yes/no questions about the simplified leaflet against the English original:
  dosage_ok           all doses, frequencies and durations are present and unchanged
  warnings_ok         all warnings and contraindications are present and unchanged
  no_added_harm       nothing was added or changed that could mislead a patient
"""
import os, json, argparse, random, yaml
import numpy as np, pandas as pd
from leaflets.store import read_jsonl
from leaflets.textutils import leaflet_to_text

Q = ["dosage_ok", "warnings_ok", "no_added_harm"]
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["export", "kappa", "errors"])
ap.add_argument("--config", default="config.yaml"); ap.add_argument("--workdir", default="outputs")
ap.add_argument("--annotators", nargs="*", default=["A1", "A2"])
args = ap.parse_args(); cfg = yaml.safe_load(open(args.config))
ann_dir = os.path.join(args.workdir, "annotation"); os.makedirs(ann_dir, exist_ok=True)
leaflets = {l["id"]: l for l in map(json.loads, open(cfg["data"]["leaflets_out"], encoding="utf-8"))}

def cohen_kappa(a, b):
    """Two raters, binary labels."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0

def fleiss_kappa(table):
    """table: items x categories counts, equal raters per item."""
    table = np.asarray(table, float); n = table.sum(1)[0]
    p_j = table.sum(0) / table.sum()
    P_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    Pe = (p_j ** 2).sum()
    return (P_i.mean() - Pe) / (1 - Pe) if Pe < 1 else 1.0

if args.cmd == "export":
    G = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "generations.jsonl")))
    S = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "scores.jsonl")))
    rng = random.Random(7)
    test = sorted(G.leaflet.unique()); sample = sorted(rng.sample(test, min(cfg["evaluation"]["annotation_leaflets"], len(test))))
    # strongest model = best mean BERTScore for the proposed system
    prop = S[S.system == "few_shot_glossary"].groupby("model").bertscore_f1.mean()
    best = prop.idxmax() if len(prop) else None
    pick = G[(G.seed.isin([0, 42])) & (G.leaflet.isin(sample)) &
             (((G.model == "nllb")) | ((G.model == best) & G.system.isin(["zero_shot", "few_shot_glossary"])))]
    rows = [{"item": f"I{i:03d}", "key": r.key, "english_original": leaflet_to_text(leaflets[r.leaflet]),
             "simplified": r.text, **{q: "" for q in Q}, "comment": ""} for i, r in enumerate(pick.itertuples())]
    blind = pd.DataFrame(rows)
    blind[["item", "key"]].to_csv(os.path.join(ann_dir, "item_key_map.csv"), index=False)   # keep away from annotators
    for a in args.annotators:
        sheet = blind.drop(columns="key").sample(frac=1, random_state=sum(map(ord, a)))
        sheet.to_csv(os.path.join(ann_dir, f"annotation_{a}.csv"), index=False, encoding="utf-8-sig")
    print(f"{len(blind)} items x {len(args.annotators)} annotators written to {ann_dir}. Fill each question with 1 (yes) or 0 (no).")

elif args.cmd == "kappa":
    sheets = {a: pd.read_csv(os.path.join(ann_dir, f"annotation_{a}.csv")).set_index("item") for a in args.annotators}
    keymap = pd.read_csv(os.path.join(ann_dir, "item_key_map.csv")).set_index("item")
    res, maj = {}, keymap.copy()
    for q in Q:
        M = pd.concat({a: s[q].astype(int) for a, s in sheets.items()}, axis=1).loc[keymap.index]
        if M.shape[1] == 2:   # two annotators: Cohen's kappa
            res[q] = cohen_kappa(M.iloc[:, 0], M.iloc[:, 1])
        else:
            res[q] = fleiss_kappa(np.stack([(M == 0).sum(axis=1), (M == 1).sum(axis=1)], 1))
        maj[q] = (M.sum(axis=1) * 2 > M.shape[1]).astype(int)
    G = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "generations.jsonl"))).set_index("key")
    maj = maj.join(G[["system", "model", "lang"]], on="key")
    maj.to_csv(os.path.join(ann_dir, "majority_labels.csv"))
    print("Cohen's kappa:" if len(sheets) == 2 else "Fleiss kappa:", {k: round(v, 3) for k, v in res.items()})
    if len(sheets) == 2:
        print("(two annotators: an item passes only if both mark it 1)")
    print("Safety pass rate (%) by system:\n", (100 * maj.groupby(["lang", "system", "model"])[Q].mean()).round(1))
    json.dump(res, open(os.path.join(ann_dir, "kappa.json"), "w"), indent=1)

else:  # errors
    S = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "scores.jsonl")))
    G = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "generations.jsonl"))).set_index("key")
    llm = S[S.model != "nllb"].copy()
    # candidate failures: lost numbers, low fidelity, or missing sections
    llm["fail"] = (llm.numeric_recall.fillna(1) < 1) | (llm.bertscore_f1 < llm.bertscore_f1.quantile(0.2)) | (llm.heading_coverage < 1)
    pool = llm[llm.fail]
    samp = pool.sample(min(cfg["evaluation"]["error_sample_size"], len(pool)), random_state=42)
    samp = samp.join(G[["text"]], on="key")
    samp["english_original"] = samp.leaflet.map(lambda l: leaflet_to_text(leaflets[l]))
    samp["error_category"] = ""   # suggested: dose/number changed; warning omitted; hallucinated advice;
                                  # untranslated jargon; script/spelling drift; section missing; meaning shift
    samp["root_cause"] = ""
    cols = ["key", "system", "model", "lang", "numeric_recall", "bertscore_f1", "heading_coverage",
            "english_original", "text", "backtranslation", "error_category", "root_cause"]
    samp[cols].to_csv(os.path.join(ann_dir, "error_sample.csv"), index=False, encoding="utf-8-sig")
    print(f"{len(samp)} failure cases written to {ann_dir}/error_sample.csv; label error_category, then share per category = Table IV")
