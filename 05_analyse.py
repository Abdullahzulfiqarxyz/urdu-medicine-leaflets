"""Aggregate scores into the paper's tables (LaTeX + CSV) and Fig. 2.

  python 05_analyse.py --workdir /content/drive/MyDrive/leaflets_run
Writes into <workdir>/paper/: table_main_<lang>.tex, table_ablation.tex, table_spelling.tex,
summary.csv, significance.csv, fig2_quality_latency.pdf
"""
import os, json, argparse, yaml
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from leaflets.store import read_jsonl
from leaflets.stats import mean_std_over_seeds, paired_bootstrap
from leaflets.metrics import spelling_variation

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml"); ap.add_argument("--workdir", default="outputs")
ap.add_argument("--seeds", nargs="*", type=int, default=None,
                help="seeds used for the cross-model tables (e.g. --seeds 42); baselines (seed 0) always kept. "
                     "Models with more seeds also get a separate seed-variance table.")
args = ap.parse_args(); cfg = yaml.safe_load(open(args.config))
out = os.path.join(args.workdir, "paper"); os.makedirs(out, exist_ok=True)
S_all = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "scores.jsonl")))
G = pd.DataFrame(read_jsonl(os.path.join(args.workdir, "generations.jsonl")))
S_all["tech_pct"] = 100 * S_all["tech_ratio"]; S_all["num_pct"] = 100 * S_all["numeric_recall"]
S_all["bertscore"] = 100 * S_all["bertscore_f1"]; S_all["labse100"] = 100 * S_all["labse"]
keep = lambda df: df[df.seed.isin(args.seeds) | (df.model == "nllb")] if args.seeds else df
S = keep(S_all).copy(); G = keep(G).copy()
SEED_TXT = (f"seed {args.seeds[0]}" if args.seeds and len(args.seeds) == 1 else
            f"mean $\\pm$ std over {len(args.seeds or cfg['seeds'])} seeds")

# metric, column label, higher-is-better
METRICS = [("asl", "ASL$\\downarrow$", False), ("tech_pct", "Tech.\\%$\\downarrow$", False),
           ("bertscore", "BERTSc.$\\uparrow$", True), ("chrf", "chrF$\\uparrow$", True),
           ("labse100", "LaBSE$\\uparrow$", True), ("num_pct", "Num.Rec.\\%$\\uparrow$", True),
           ("latency_s", "Lat.(s)$\\downarrow$", False)]
NAMES = {"B1_rule_glossary_mt": "Classical: rule glossary + MT", "B2_nllb_direct": "Neural MT: NLLB-200 direct",
         "zero_shot": "Zero-shot", "few_shot": "Few-shot", "few_shot_glossary": "Few-shot + glossary (proposed)"}
ORDER = list(NAMES)
PROPOSED = "few_shot_glossary"

def label(system, model):
    return NAMES[system] if model == "nllb" else f"{model}: {NAMES[system]}"

rows = []
for (lang, system, model), d in S.groupby(["lang", "system", "model"]):
    r = {"lang": lang, "system": system, "model": model, "n": len(d), "seeds": d["seed"].nunique()}
    for m, _, _ in METRICS:
        r[m], r[m + "_sd"] = mean_std_over_seeds(d, m)
    rows.append(r)
summary = pd.DataFrame(rows)
summary["order"] = summary["system"].map(ORDER.index)
summary = summary.sort_values(["lang", "order", "model"])
summary.to_csv(os.path.join(out, "summary.csv"), index=False)

# ---- significance: proposed vs strongest baseline and vs same-model zero-shot, on per-leaflet means ----
def leaflet_means(lang, system, model, metric):
    d = S[(S.lang == lang) & (S.system == system) & (S.model == model)]
    return d.groupby("leaflet")[metric].mean()
sig_rows = []
for lang in S.lang.unique():
    base = summary[(summary.lang == lang) & (summary.model == "nllb")]
    best_base = base.sort_values("bertscore", ascending=False).iloc[0] if len(base) else None
    for model in summary[(summary.lang == lang) & (summary.system == PROPOSED)].model:
        for metric in ["bertscore", "num_pct", "tech_pct", "asl"]:
            hib = dict((m, h) for m, _, h in METRICS)[metric]
            comps = [("zero_shot", model)] + ([(best_base.system, "nllb")] if best_base is not None else [])
            for csys, cmod in comps:
                a = leaflet_means(lang, PROPOSED, model, metric); b = leaflet_means(lang, csys, cmod, metric)
                common = a.index.intersection(b.index)
                if len(common) < 5:
                    continue
                x, y = a[common].values, b[common].values
                delta, p = paired_bootstrap(x if hib else -x, y if hib else -y, cfg["evaluation"]["bootstrap_iterations"])
                sig_rows.append({"lang": lang, "model": model, "metric": metric, "vs": label(csys, cmod),
                                 "delta": delta if hib else -delta, "p": p, "n_leaflets": len(common)})
sig = pd.DataFrame(sig_rows); sig.to_csv(os.path.join(out, "significance.csv"), index=False)

def fmt_table(df, caption, lab, mark=None):
    cols = METRICS
    best = {}
    for m, _, hib in cols:
        vals = df[m].round(2).sort_values(ascending=not hib).unique()
        best[m] = (vals[0] if len(vals) else None, vals[1] if len(vals) > 1 else None)
    lines = ["\\begin{table*}[!t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{lab}}}",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "System & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        cells = []
        for m, _, _ in cols:
            v = f"{r[m]:.1f}" + (f" $\\pm$ {r[m+'_sd']:.1f}" if r[m + "_sd"] > 0 else "")
            if round(r[m], 2) == best[m][0]: v = f"\\textbf{{{v}}}"
            elif round(r[m], 2) == best[m][1]: v = f"\\underline{{{v}}}"
            if mark and m in mark.get((r["system"], r["model"]), ()): v += "$^\\dagger$"
            cells.append(v)
        lines.append(label(r["system"], r["model"]) + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)

alpha = cfg["evaluation"]["alpha"]
for lang in summary.lang.unique():
    df = summary[summary.lang == lang]
    marks = {}
    for _, s in sig[(sig.lang == lang) & (sig.p < alpha) & (~sig.vs.str.startswith(tuple(cfg["llms"])))].iterrows():
        marks.setdefault((PROPOSED, s.model), set()).add(s.metric)
    nice = "Urdu" if lang == "urdu" else "Roman Urdu"
    open(os.path.join(out, f"table_main_{lang}.tex"), "w").write(fmt_table(
        df, f"Main results for {nice} ({SEED_TXT}; best in bold, second underlined; "
            f"$^\\dagger$ significant improvement over the strongest non-LLM baseline, paired bootstrap, $p<{alpha}$).",
        f"tab:main_{lang}", marks))

# ---- ablation: best model by BERTScore of the proposed system (Urdu) ----
prop = summary[(summary.system == PROPOSED) & (summary.lang == "urdu")]
if len(prop):
    best_model = prop.sort_values("bertscore", ascending=False).iloc[0].model
    lines = ["\\begin{table}[!t]", "\\centering", f"\\caption{{Ablation on {best_model} (Urdu). $\\Delta$ is relative to the full system.}}",
             "\\label{tab:ablation}", "\\begin{tabular}{lccc}", "\\toprule",
             "Variant & BERTSc. ($\\Delta$) & Num.Rec.\\% ($\\Delta$) & Tech.\\% ($\\Delta$) \\\\", "\\midrule"]
    full = summary[(summary.system == PROPOSED) & (summary.model == best_model) & (summary.lang == "urdu")].iloc[0]
    for sysn, name in [(PROPOSED, "Full: few-shot + glossary"), ("few_shot", "w/o glossary hints"), ("zero_shot", "w/o glossary and exemplars")]:
        r = summary[(summary.system == sysn) & (summary.model == best_model) & (summary.lang == "urdu")]
        if not len(r): continue
        r = r.iloc[0]
        cell = lambda m: f"{r[m]:.1f}" + ("" if sysn == PROPOSED else f" ({r[m]-full[m]:+.1f})")
        lines.append(f"{name} & {cell('bertscore')} & {cell('num_pct')} & {cell('tech_pct')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(out, "table_ablation.tex"), "w").write("\n".join(lines))

# ---- seed variance: models run with more than one seed, all their seeds ----
multi = S_all[S_all.model != "nllb"].groupby("model").seed.nunique()
multi = multi[multi > 1].index.tolist()
if multi:
    vrows = []
    for (model, lang, system), d in S_all[S_all.model.isin(multi)].groupby(["model", "lang", "system"]):
        r = {"model": model, "lang": lang, "system": system, "seeds": d.seed.nunique(), "n": len(d)}
        for m in ["bertscore", "chrf", "labse100", "num_pct", "tech_pct", "asl"]:
            r[m], r[m + "_sd"] = mean_std_over_seeds(d, m)
        vrows.append(r)
    V = pd.DataFrame(vrows); V["order"] = V.system.map(ORDER.index)
    V = V.sort_values(["model", "lang", "order"]); V.to_csv(os.path.join(out, "seed_variance.csv"), index=False)
    cols = [("bertscore", "BERTSc."), ("chrf", "chrF"), ("labse100", "LaBSE"), ("num_pct", "Num.Rec.\\%"), ("tech_pct", "Tech.\\%"), ("asl", "ASL")]
    lines = ["\\begin{table*}[!t]", "\\centering",
             f"\\caption{{Seed variance: {', '.join(multi)} with seeds {', '.join(map(str, sorted(S_all[S_all.model.isin(multi)].seed.unique())))} "
             "(mean $\\pm$ std across seeds of the corpus mean).}", "\\label{tab:seed_variance}",
             "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Variety & System & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for _, r in V.iterrows():
        lines.append(("Urdu" if r.lang == "urdu" else "Roman Urdu") + f" & {label(r.system, r.model)} & " +
                     " & ".join(f"{r[m]:.1f} $\\pm$ {r[m + '_sd']:.1f}" for m, _ in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(out, "table_seed_variance.tex"), "w").write("\n".join(lines))

# ---- Roman Urdu spelling variation ----
R = G[G.lang == "roman_urdu"]
sv = []
for (system, model), d in R.groupby(["system", "model"]):
    vals = [spelling_variation(dd.text.tolist()) for _, dd in d.groupby("seed")]
    sv.append({"system": system, "model": model, "var_pct": 100 * np.mean(vals),
               "sd": 100 * np.std(vals, ddof=1) if len(vals) > 1 else 0.0})
sv = pd.DataFrame(sv); sv.to_csv(os.path.join(out, "spelling_variation.csv"), index=False)

# ---- Fig. 2: fidelity vs latency (Urdu) ----
d = summary[summary.lang == "urdu"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
markers = {"B1_rule_glossary_mt": "s", "B2_nllb_direct": "D", "zero_shot": "o", "few_shot": "^", PROPOSED: "*"}
for _, r in d.iterrows():
    ax.scatter(r.latency_s, r.bertscore, marker=markers[r.system], s=50 if r.system == PROPOSED else 28,
               color="#1f4e79" if r.model == "nllb" else None, label=label(r.system, r.model))
ax.set_xscale("log"); ax.set_xlabel("Latency per leaflet (s, log scale)"); ax.set_ylabel("BERTScore F1 (x100)")
ax.legend(fontsize=5, loc="best", frameon=False); fig.tight_layout()
fig.savefig(os.path.join(out, "fig2_quality_latency.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(out, "fig2_quality_latency.png"), dpi=300)
print(summary[["lang", "system", "model", "n", "bertscore", "num_pct", "tech_pct", "asl", "latency_s"]].to_string(index=False))
print(sig.to_string(index=False) if len(sig) else "no significance rows")
print(f"tables and figure written to {out}")
