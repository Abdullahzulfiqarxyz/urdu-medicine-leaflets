"""Efficiency study (Fig. 2 extra points): one model, nf4 vs int8, 10 test leaflets, proposed prompt, Urdu.
Resumable into <workdir>/efficiency.jsonl. fp16 for 7-9B models does not fit a 16 GB T4, so it is omitted
there; on an A100 add 'fp16' to --modes.
"""
import json, argparse, os, yaml
from leaflets.store import ResultStore
from leaflets.textutils import load_glossary
from leaflets.prompts import build_messages

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml"); ap.add_argument("--workdir", default="outputs")
ap.add_argument("--model", default="qwen2.5-7b"); ap.add_argument("--modes", nargs="*", default=["nf4", "int8"])
ap.add_argument("--n", type=int, default=10); ap.add_argument("--mock", action="store_true")
args = ap.parse_args(); cfg = yaml.safe_load(open(args.config))
LLM = __import__("leaflets.mock" if args.mock else "leaflets.llm", fromlist=["x"])
LLM = LLM.MockLLM if args.mock else LLM.LocalLLM
leaflets = {l["id"]: l for l in map(json.loads, open(cfg["data"]["leaflets_out"], encoding="utf-8"))}
test = json.load(open("data/splits.json"))["test"][:args.n]
ex = [json.loads(l) for l in open("data/exemplars.jsonl", encoding="utf-8")]
for e in ex: e["leaflet"] = leaflets[e["id"]]
gloss = load_glossary("data/glossary.tsv")
store = ResultStore(os.path.join(args.workdir, "efficiency.jsonl"))
for mode in args.modes:
    todo = [l for l in test if not store.has(ResultStore.key(model=args.model, quant=mode, leaflet=l))]
    if not todo: continue
    llm = LLM(cfg["llms"][args.model], mode)
    for lid in todo:
        r = llm.generate(build_messages(leaflets[lid], "urdu", ex[:3], gloss), seed=42,
                         temperature=cfg["generation"]["temperature"], top_p=cfg["generation"]["top_p"],
                         max_new_tokens=cfg["generation"]["max_new_tokens"])
        store.add({"key": ResultStore.key(model=args.model, quant=mode, leaflet=lid), "model": args.model,
                   "quant": mode, "leaflet": lid, **r})
        print(mode, lid, f"{r['latency_s']:.1f}s {r['peak_vram_gb']:.1f}GB")
    llm.unload()
print("efficiency finished")
