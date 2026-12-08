"""Score every generation: readability, numeric safety recall, back-translation fidelity.

Resumable: per-generation scores are appended to <workdir>/scores.jsonl.
Back-translation: Urdu -> English with NLLB; Roman Urdu -> English with one fixed LLM (greedy).
Fidelity metrics: BERTScore-F1 and chrF between the original English and the back-translation,
plus LaBSE cosine between the original English and the output itself.
"""
import json, argparse, os, yaml
from leaflets.store import ResultStore, read_jsonl
from leaflets.textutils import load_glossary, leaflet_to_text
from leaflets.prompts import HEADINGS
from leaflets.metrics import readability, numeric_recall, heading_coverage
import sacrebleu

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--workdir", default="outputs")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--batch", type=int, default=16, help="outputs scored (and saved) together")
ap.add_argument("--rbt-batch", type=int, default=8, help="Roman Urdu back-translations run together on the GPU; halves itself on out-of-memory")
ap.add_argument("--seeds", nargs="*", type=int, default=None, help="score only these seeds (baselines, seed 0, are always included)")
ap.add_argument("--models", nargs="*", default=None, help="score only these models (e.g. qwen2.5-7b nllb)")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config)); ev = cfg["evaluation"]

leaflets = {l["id"]: l for l in map(json.loads, open(cfg["data"]["leaflets_out"], encoding="utf-8"))}
gloss = load_glossary("data/glossary.tsv")
jargon = [g["term"].lower() for g in gloss]
urdu_tech = [l.strip() for l in open("data/urdu_technical.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
gens = read_jsonl(os.path.join(args.workdir, "generations.jsonl"))
store = ResultStore(os.path.join(args.workdir, "scores.jsonl"))
todo = [g for g in gens if not store.has(g["key"])
        and (not args.seeds or g["seed"] in args.seeds or g["model"] == "nllb")
        and (not args.models or g["model"] in args.models)]
# same language together, so Roman Urdu items share GPU batches
todo.sort(key=lambda g: (g["lang"], g["model"], g["system"], g["seed"], g["leaflet"]))
print(f"{len(todo)} generations to score")
if not todo:
    raise SystemExit

if args.mock:
    from leaflets.mock import MockMT, MockLLM
    nllb, rbt = MockMT(), MockLLM("mock")
    bscore = lambda c, r: [0.5] * len(c)
    labse = lambda a, b: [0.5] * len(a)
else:
    import torch
    from leaflets.mt import NLLB
    from leaflets.llm import LocalLLM
    from bert_score import BERTScorer
    from sentence_transformers import SentenceTransformer
    nllb = NLLB(cfg["mt"]["model"], num_beams=cfg["mt"]["num_beams"])
    rbt = None   # loaded lazily, only if Roman outputs remain
    scorer = BERTScorer(model_type=ev["bertscore_model"], lang="en", rescale_with_baseline=True, batch_size=1)
    scorer._tokenizer.model_max_length = 512
    scorer._model.half()   # fp16: halves BERTScore memory so it fits next to Qwen on a T4   # offline tokenizer reports a huge max length
    bscore = lambda c, r: scorer.score(c, r)[2].tolist()
    st = SentenceTransformer(ev["labse_model"])
    def labse(a, b):
        ea = st.encode(a, convert_to_tensor=True, normalize_embeddings=True)
        eb = st.encode(b, convert_to_tensor=True, normalize_embeddings=True)
        return (ea * eb).sum(-1).tolist()

SAFETY_SECTIONS = ["dosage", "contraindications", "warnings"]
RBT_PROMPT = ("Translate this Roman Urdu text into English faithfully, sentence by sentence. "
              "Keep all numbers. Output only the translation.\n\n")

for i in range(0, len(todo), args.batch):
    batch = todo[i:i+args.batch]
    srcs = [leaflet_to_text(leaflets[g["leaflet"]], section_names=False) for g in batch]
    # numeric safety recall is computed on the safety-critical sections only
    safety_srcs = [" ".join(leaflets[g["leaflet"]]["sections"].get(k, "") for k in SAFETY_SECTIONS) for g in batch]
    bts = [None] * len(batch)
    for j, g in enumerate(batch):
        if g["lang"] == "urdu":
            bts[j] = nllb.translate([g["text"]], src="urd_Arab", tgt="eng_Latn")[0]
    roman = [j for j, g in enumerate(batch) if g["lang"] != "urdu"]
    if roman and rbt is None:
        from leaflets.llm import LocalLLM
        rbt = LocalLLM(cfg["llms"][ev["roman_backtranslator"]], cfg["generation"]["quantization"])
    k = 0
    while k < len(roman):   # batched greedy back-translation; halves the batch on out-of-memory
        idx = roman[k:k + args.rbt_batch]
        msgs = [[{"role": "user", "content": RBT_PROMPT + batch[j]["text"]}] for j in idx]
        try:
            outs = rbt.generate_batch(msgs, seed=0, max_new_tokens=1024, greedy=True)
        except Exception as e:
            if "out of memory" not in str(e).lower() or args.rbt_batch == 1:
                raise
            outs = None
        if outs is None:
            import gc; gc.collect(); torch.cuda.empty_cache()
            args.rbt_batch = max(1, args.rbt_batch // 2)
            print(f"  out of memory: back-translation batch now {args.rbt_batch}", flush=True)
            continue
        for j, o in zip(idx, outs):
            bts[j] = o["text"]
        k += len(idx)
    if not args.mock:
        torch.cuda.empty_cache()
    bs = bscore(bts, srcs)
    lb = labse(srcs, [g["text"] for g in batch])
    for g, src, ssrc, bt, b, l in zip(batch, srcs, safety_srcs, bts, bs, lb):
        rec = {"key": g["key"], **{k: g[k] for k in ("system", "model", "lang", "seed", "leaflet")},
               **readability(g["text"], jargon, urdu_tech),
               "numeric_recall": numeric_recall(ssrc, g["text"]),
               "dose_numeric_recall": numeric_recall(leaflets[g["leaflet"]]["sections"]["dosage"], g["text"]),
               "heading_coverage": heading_coverage(g["text"], HEADINGS[g["lang"]]),
               "bertscore_f1": b, "chrf": sacrebleu.sentence_chrf(bt, [src]).score, "labse": l,
               "latency_s": g.get("latency_s"), "peak_vram_gb": g.get("peak_vram_gb"),
               "backtranslation": bt}
        store.add(rec)
    print(f"scored {min(i+args.batch, len(todo))}/{len(todo)}", flush=True)
# source-side readability reference row (English originals)
ref = os.path.join(args.workdir, "source_readability.json")
if not os.path.exists(ref):
    rows = {lid: readability(leaflet_to_text(l, False), jargon, urdu_tech) for lid, l in leaflets.items()}
    json.dump(rows, open(ref, "w"), indent=1)
print("evaluation finished")
