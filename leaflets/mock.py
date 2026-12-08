"""Stand-ins used only by --mock to test the pipeline without a GPU. Never for results."""
import random, time
from .classical import transliterate

class MockMT:
    def translate(self, texts, src="eng_Latn", tgt="urd_Arab", **kw):
        if tgt == "eng_Latn":
            return [t.replace("دوا", "medicine") for t in texts]
        return ["یہ دوا " + " ".join(w for w in t.split() if any(c.isdigit() for c in w)) + " ہے۔" for t in texts]

class MockLLM:
    def __init__(self, model_id, quantization="nf4"):
        self.model_id = model_id
    def generate(self, messages, seed, **kw):
        rnd = random.Random(seed)
        src = messages[-1]["content"]
        nums = [w for w in src.split() if any(c.isdigit() for c in w)]
        keep = [n for n in nums if rnd.random() > 0.1]
        roman = "Roman Urdu" in messages[-1]["content"][:400]
        txt = ("Ye dawa " + " ".join(keep) + " mg lein.") if roman else ("یہ دوا " + " ".join(keep) + " ملی گرام لیں۔")
        return {"text": txt, "latency_s": rnd.uniform(5, 20), "prompt_tokens": len(src.split()),
                "output_tokens": len(txt.split()), "peak_vram_gb": 0.0}
    def generate_batch(self, batch_messages, seed, **kw):
        return [self.generate(m, seed + i, **kw) for i, m in enumerate(batch_messages)]
    def unload(self):
        pass
