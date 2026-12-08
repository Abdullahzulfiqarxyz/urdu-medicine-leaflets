"""NLLB-200 wrapper for English->Urdu translation and Urdu->English back-translation."""
import re, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class NLLB:
    def __init__(self, model_name, device=None, num_beams=4, max_length=512):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        self.beams, self.max_length = num_beams, max_length

    @torch.no_grad()
    def translate(self, texts, src="eng_Latn", tgt="urd_Arab", batch_size=8):
        """Sentence-level translation; each input text is split into sentences and rejoined."""
        out = []
        for text in texts:
            sents = [s for s in re.split(r"(?<=[.!?۔؟])\s+|\n", text) if s.strip()]
            res = []
            for i in range(0, len(sents), batch_size):
                self.tok.src_lang = src
                enc = self.tok(sents[i:i+batch_size], return_tensors="pt", padding=True,
                               truncation=True, max_length=self.max_length).to(self.device)
                gen = self.model.generate(**enc, num_beams=self.beams, max_length=self.max_length,
                                          forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt))
                res.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
            out.append(" ".join(res))
        return out
