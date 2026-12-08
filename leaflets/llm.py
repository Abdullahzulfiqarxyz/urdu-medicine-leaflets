"""Local Hugging Face LLM runner with 4-bit / 8-bit / fp16 loading and efficiency logging."""
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed

def compute_dtype():
    # T4 has no native bf16; L4/A100 do. Gemma-2 is more stable in bf16 where available.
    return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)) else torch.float16

def quant_config(mode):
    if mode == "nf4":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=compute_dtype(), bnb_4bit_use_double_quant=True)
    if mode == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None

class LocalLLM:
    def __init__(self, model_id, quantization="nf4"):
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", dtype=compute_dtype(),
            attn_implementation="eager" if "gemma" in model_id.lower() else "sdpa",
            quantization_config=quant_config(quantization)).eval()
        self.no_system = "gemma" in model_id.lower()   # Gemma chat template has no system role

    def _format(self, messages):
        if self.no_system and messages and messages[0]["role"] == "system":
            sys_txt, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
            rest[0]["content"] = sys_txt + "\n\n" + rest[0]["content"]
            messages = rest
        # string first, then tokenise: behaves the same across transformers 4.x and 5.x
        return self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def generate(self, messages, seed, temperature=0.7, top_p=0.9, max_new_tokens=1024):
        set_seed(seed)
        ids = self.tok(self._format(messages), return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(ids, do_sample=True, temperature=temperature, top_p=top_p,
                                  max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new = out[0, ids.shape[1]:]
        return {"text": self.tok.decode(new, skip_special_tokens=True).strip(),
                "latency_s": dt, "prompt_tokens": int(ids.shape[1]), "output_tokens": int(new.shape[0]),
                "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0}

    @torch.no_grad()
    def generate_batch(self, batch_messages, seed, temperature=0.7, top_p=0.9, max_new_tokens=1024, greedy=False):
        """Batched sampling (left padding). One seed per batch; per-item latency = batch time / size.
        greedy=True: deterministic decoding (used for back-translation)."""
        set_seed(seed)
        prompts = [self._format(m) for m in batch_messages]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=temperature, top_p=top_p)
        out = self.model.generate(**enc, **dec, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vram = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        res = []
        for i in range(len(prompts)):
            new = out[i, enc["input_ids"].shape[1]:]
            n_out = int((new != self.tok.pad_token_id).sum())
            res.append({"text": self.tok.decode(new, skip_special_tokens=True).strip(),
                        "latency_s": dt / len(prompts), "batch_size": len(prompts),
                        "prompt_tokens": int(enc["attention_mask"][i].sum()), "output_tokens": n_out,
                        "peak_vram_gb": vram})
        return res

    def unload(self):
        del self.model
        torch.cuda.empty_cache()
