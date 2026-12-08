"""Generate simplified Urdu / Roman Urdu leaflets for every system, model, language and seed.

Resumable: outputs are appended to <workdir>/generations.jsonl one item at a time and
skipped on re-run. Use --workdir on Google Drive in Colab.

  python 03_generate.py --workdir /content/drive/MyDrive/leaflets_run
  python 03_generate.py --draft-exemplars      # LLM drafts of exemplars for the team to correct
  python 03_generate.py --models qwen2.5-7b    # one model per Colab session if needed
  python 03_generate.py --models llama3.1-8b --seeds 42   # one seed only (270 outputs instead of 810)
"""
import json, argparse, os, time, yaml
# less memory fragmentation on long prompts; must be set before torch is imported
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from leaflets.textutils import load_glossary, leaflet_to_text
from leaflets.prompts import build_messages, HEADINGS
from leaflets.classical import RuleSimplifier, transliterate
from leaflets.store import ResultStore

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--workdir", default="outputs")
ap.add_argument("--models", nargs="*", help="subset of llm keys from config")
ap.add_argument("--skip-baselines", action="store_true")
ap.add_argument("--draft-exemplars", action="store_true")
ap.add_argument("--batch-size", type=int, default=8, help="batch for zero-shot; lower to 4 if CUDA runs out of memory")
ap.add_argument("--fewshot-batch-size", type=int, default=None,
                help="starting batch for few-shot systems (long prompts; default min(4, --batch-size)); halves itself on out-of-memory")
ap.add_argument("--seeds", nargs="*", type=int, default=None,
                help="only these seeds (e.g. --seeds 42); default: all seeds in config. Already saved outputs are kept")
ap.add_argument("--mock", action="store_true", help="pipeline test without GPU; outputs are fake")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))

if args.mock:
    from leaflets.mock import MockLLM as LLM, MockMT
else:
    from leaflets.llm import LocalLLM as LLM

leaflets = {l["id"]: l for l in map(json.loads, open(cfg["data"]["leaflets_out"], encoding="utf-8"))}
splits = json.load(open("data/splits.json"))
glossary = load_glossary("data/glossary.tsv")
gen = cfg["generation"]
# ---------- drop few-shot outputs made with a different number of shots ----------
# Outputs made with the old 3-shot prompt carry no "shots" field (or a different value).
# They are moved to a backup file and regenerated, and their scores are dropped too.
SHOTS = {s["name"]: s["shots"] for s in cfg["systems"] if s["type"] == "prompt"}
def _purge_stale(workdir):
    gpath = os.path.join(workdir, "generations.jsonl")
    if not os.path.exists(gpath):
        return
    keep, stale = [], []
    with open(gpath, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n = SHOTS.get(r.get("system"))
            (stale if (n and r.get("shots") != n) else keep).append(line if line.endswith("\n") else line + "\n")
    if not stale:
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(workdir, f"stale_fewshot_{stamp}.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(stale)
    tmp = gpath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(keep); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, gpath)
    bad = {json.loads(l)["key"] for l in stale}
    spath = os.path.join(workdir, "scores.jsonl")
    if os.path.exists(spath):
        sk = []
        with open(spath, encoding="utf-8") as f:
            for line in f:
                try:
                    if json.loads(line)["key"] in bad:
                        continue
                except (json.JSONDecodeError, KeyError):
                    continue
                sk.append(line if line.endswith("\n") else line + "\n")
        with open(spath + ".tmp", "w", encoding="utf-8") as f:
            f.writelines(sk); f.flush(); os.fsync(f.fileno())
        os.replace(spath + ".tmp", spath)
    print(f"moved {len(stale)} few-shot outputs made with a different number of shots to "
          f"stale_fewshot_{stamp}.jsonl; they will be regenerated")
if not args.draft_exemplars:
    _purge_stale(args.workdir)
store = ResultStore(os.path.join(args.workdir, "generations.jsonl"))
SECS = cfg["data"]["sections"]

def assemble(sec_texts, lang):
    return "\n".join(f"{h}: {t}" for h, t in zip(HEADINGS[lang], sec_texts) if t)

# ---------- exemplar drafting ----------
if args.draft_exemplars:
    key = args.models[0] if args.models else next(iter(cfg["llms"]))
    llm = LLM(cfg["llms"][key], gen["quantization"])
    rows = [json.loads(l) for l in open("data/exemplars.jsonl", encoding="utf-8")]
    for r in rows:
        for lang in cfg["languages"]:
            if r[lang] == "TODO":
                r[lang] = "DRAFT (correct me): " + llm.generate(build_messages(leaflets[r["id"]], lang, glossary=glossary),
                                                               seed=42, temperature=0.3, max_new_tokens=gen["max_new_tokens"])["text"]
    with open("data/exemplars.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Drafts written. A native speaker must correct every DRAFT before the few-shot runs.")
    raise SystemExit

exemplars = [json.loads(l) for l in open("data/exemplars.jsonl", encoding="utf-8")]
bad = [e["id"] for e in exemplars if e["urdu"].startswith(("TODO", "DRAFT")) or e["roman_urdu"].startswith(("TODO", "DRAFT"))]
for e in exemplars:
    e["leaflet"] = leaflets[e["id"]]

# ---------- baselines (deterministic, run once) ----------
if not args.skip_baselines:
    mt = MockMT() if args.mock else __import__("leaflets.mt", fromlist=["NLLB"]).NLLB(
        cfg["mt"]["model"], num_beams=cfg["mt"]["num_beams"], max_length=cfg["mt"]["max_length"])
    simp = RuleSimplifier("data/glossary.tsv")
    for sysname in ["B1_rule_glossary_mt", "B2_nllb_direct"]:
        for lid in splits["test"]:
            k_ur = ResultStore.key(system=sysname, model="nllb", lang="urdu", seed=0, leaflet=lid)
            k_ro = ResultStore.key(system=sysname, model="nllb", lang="roman_urdu", seed=0, leaflet=lid)
            if store.has(k_ur) and store.has(k_ro):
                continue
            src = [leaflets[lid]["sections"][s] for s in SECS]
            t0 = time.perf_counter()
            eng = [simp(t) if (t and sysname.startswith("B1")) else t for t in src]
            urd = [mt.translate([t])[0] if t else "" for t in eng]
            dt = time.perf_counter() - t0
            ur_txt = assemble(urd, "urdu")
            ro_txt = assemble([transliterate(t) for t in urd], "roman_urdu")
            for k, lang, txt in [(k_ur, "urdu", ur_txt), (k_ro, "roman_urdu", ro_txt)]:
                if not store.has(k):
                    store.add({"key": k, "system": sysname, "model": "nllb", "lang": lang, "seed": 0,
                               "leaflet": lid, "text": txt, "latency_s": dt, "peak_vram_gb": 0.0,
                               "simplified_english": "\n".join(eng)})
            print(f"[{sysname}] {lid} done")
    del mt

# ---------- LLM systems ----------

def is_oom(e):
    return "out of memory" in str(e).lower()

def run_batch(llm, msgs, seed):
    return llm.generate_batch(msgs, seed=seed, temperature=gen["temperature"], top_p=gen["top_p"],
                              max_new_tokens=gen["max_new_tokens"])

prompt_systems = [s for s in cfg["systems"] if s["type"] == "prompt"]
if bad and any(s["shots"] for s in prompt_systems):
    print(f"WARNING: exemplars {bad} are not finished; few-shot systems will be skipped until they are.")
for mkey in (args.models or cfg["llms"]):
    todo = [(s, lang, seed, lid) for s in prompt_systems for lang in cfg["languages"]
            for seed in (args.seeds or cfg["seeds"]) for lid in splits["test"]
            if not (s["shots"] and bad)
            and not store.has(ResultStore.key(system=s["name"], model=mkey, lang=lang, seed=seed, leaflet=lid))]
    if not todo:
        print(f"[{mkey}] nothing left to do"); continue
    print(f"[{mkey}] {len(todo)} generations remaining")
    llm = LLM(cfg["llms"][mkey], gen["quantization"])
    # group by (system, lang, seed) and generate in batches; each finished batch is saved at once
    groups = {}
    for s, lang, seed, lid in todo:
        groups.setdefault((s["name"], lang, seed), (s, []))[1].append(lid)
    done = 0
    bs_now = {}   # batch size per system; once it runs out of memory, it stays smaller
    for (sname, lang, seed), (s, lids) in groups.items():
        # shortest leaflets first, so each batch has similar lengths and little padding
        lids = sorted(lids, key=lambda i: len(leaflet_to_text(leaflets[i])))
        bs = bs_now.setdefault(sname, (args.fewshot_batch_size or min(4, args.batch_size)) if s["shots"] else args.batch_size)
        j = 0
        while j < len(lids):
            bs = bs_now[sname]
            chunk = lids[j:j+bs]
            msgs = [build_messages(leaflets[lid], lang, exemplars=exemplars[:s["shots"]],
                                   glossary=glossary if s["glossary"] else None) for lid in chunk]
            oom = False
            try:
                # seed is offset by position so batches differ but runs stay reproducible
                outs = run_batch(llm, msgs, seed + j)
            except Exception as e:  # torch.cuda.OutOfMemoryError, without importing torch in mock mode
                if not is_oom(e) or bs == 1:
                    raise
                oom = True
            if oom:   # free memory outside the except block, so the traceback no longer holds tensors
                import gc, torch
                outs = msgs = None; gc.collect(); torch.cuda.empty_cache()
                bs_now[sname] = bs // 2
                print(f"  out of memory with batch {bs}; {sname} now uses batch {bs_now[sname]}", flush=True)
                continue
            for lid, r in zip(chunk, outs):
                store.add({"key": ResultStore.key(system=sname, model=mkey, lang=lang, seed=seed, leaflet=lid),
                           "system": sname, "model": mkey, "lang": lang, "seed": seed, "leaflet": lid,
                           "shots": s["shots"], "quantization": gen["quantization"], **r})
            j += len(chunk); done += len(chunk)
            ptok = max(r.get("prompt_tokens", 0) for r in outs)
            print(f"[{mkey}] {done}/{len(todo)} {sname} {lang} seed={seed} batch={len(chunk)} "
                  f"prompt<={ptok} tok {outs[-1]['latency_s']:.1f}s/item", flush=True)
    llm.unload()
print("generation finished")
