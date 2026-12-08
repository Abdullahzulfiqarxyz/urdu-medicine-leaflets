"""B1: classical rule-based simplification.

Stage A  lexical substitution from a curated glossary (longest match first)
Stage B  syntactic splitting of long sentences at ; : and coordinating clauses
Stage C  removal of parentheticals and section cross-references
The simplified English is then translated by the MT system, and Roman Urdu is
produced by the deterministic character transliterator below.
"""
import re
from .textutils import load_glossary

class RuleSimplifier:
    def __init__(self, glossary_path, max_sentence_words=18):
        self.gloss = load_glossary(glossary_path)
        self.max_words = max_sentence_words
        self.patterns = [(re.compile(r"\b" + re.escape(g["term"]) + r"\b", re.I), g["plain_english"])
                         for g in self.gloss]

    def lexical(self, text):
        for pat, repl in self.patterns:
            text = pat.sub(repl, text)
        return text

    def split(self, sent):
        if len(sent.split()) <= self.max_words:
            return [sent]
        parts = re.split(r";|:|, (?:and|but|or|which|because) ", sent)
        parts = [p.strip(" ,") for p in parts if p and p.strip(" ,")]
        return [p[0].upper() + p[1:] + ("" if p.endswith(".") else ".") for p in parts]

    def __call__(self, text):
        text = re.sub(r"\([^)]*\)", "", text)               # drop parentheticals
        text = self.lexical(text)
        out = []
        for s in re.split(r"(?<=[.!?])\s+", text):
            out.extend(self.split(s.strip()))
        return re.sub(r"\s+", " ", " ".join(out)).strip()

# --- Rule-based Urdu -> Roman Urdu transliteration (used by B1 and B2) ---
CHAR_MAP = {
    "ا": "a", "آ": "aa", "ب": "b", "پ": "p", "ت": "t", "ٹ": "t", "ث": "s", "ج": "j", "چ": "ch",
    "ح": "h", "خ": "kh", "د": "d", "ڈ": "d", "ذ": "z", "ر": "r", "ڑ": "r", "ز": "z", "ژ": "zh",
    "س": "s", "ش": "sh", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "", "غ": "gh", "ف": "f",
    "ق": "q", "ک": "k", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ں": "n", "و": "o", "ہ": "h",
    "ھ": "h", "ء": "", "ی": "i", "ے": "e", "ئ": "", "ۓ": "e", "ۂ": "h", "ة": "h",
    "َ": "a", "ِ": "i", "ُ": "u", "ّ": "", "ْ": "", "۔": ".", "،": ",", "؟": "?", "؛": ";",
}

def transliterate(urdu):
    out = []
    for w in urdu.split(" "):
        r = "".join(CHAR_MAP.get(c, c) for c in w)
        # word-final "h" after a vowel-less consonant usually reads as "a" (e.g. کہ -> ka)
        r = re.sub(r"(?<=[^aeiou])h$", "a", r) if len(r) > 2 else r
        out.append(r)
    return " ".join(out)
