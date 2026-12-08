"""Readability, consistency and automatic safety metrics (no neural models needed)."""
import re
from collections import Counter, defaultdict
from .textutils import sentences, words, normalise, ARABIC_SCRIPT

def readability(text, jargon_terms, urdu_technical):
    sents, toks = sentences(text), words(text)
    if not toks:
        return {"asl": 0.0, "awl": 0.0, "tech_ratio": 0.0, "n_words": 0}
    low = normalise(text).lower()
    jargon_hits = sum(len(re.findall(r"\b" + re.escape(t) + r"\b", low)) for t in jargon_terms)
    urdu_hits = sum(low.count(t) for t in urdu_technical)
    return {"asl": len(toks) / max(1, len(sents)),                     # average sentence length (words)
            "awl": sum(len(t) for t in toks) / len(toks),              # average word length (characters)
            "tech_ratio": (jargon_hits + urdu_hits) / len(toks),       # share of technical vocabulary
            "n_words": len(toks)}

NUM = re.compile(r"\d+(?:[.,]\d+)?")
def numbers(text):
    return [n.replace(",", ".") for n in NUM.findall(normalise(text))]

def numeric_recall(source, output):
    """Share of DISTINCT numbers (doses, intervals, ages, durations) in the source that appear in the output.
    Distinct, not counted, so that merging repeated statements ("10 mg once daily" x5) is not penalised."""
    src = set(numbers(source))
    if not src:
        return None
    return len(src & set(numbers(output))) / len(src)

def heading_coverage(output, headings):
    """Share of the five required sections present (missing warnings/contraindications = omission)."""
    return sum(h.lower() in output.lower() for h in headings) / len(headings)

def skeleton(word):
    w = re.sub(r"[aeiouy]", "", word.lower())
    return re.sub(r"(.)\1+", r"\1", w) or word.lower()

def spelling_variation(texts):
    """Roman Urdu spelling inconsistency across a set of outputs.
    Tokens are grouped by consonant skeleton (e.g. 'khana','khaana','khna' -> 'khn');
    variation = share of tokens in multi-variant groups that are NOT the group's majority spelling."""
    groups = defaultdict(Counter)
    for t in texts:
        for w in words(t):
            if ARABIC_SCRIPT.search(w) or w.isdigit() or len(w) < 3:
                continue
            groups[skeleton(w)][w.lower()] += 1
    tot = minority = 0
    for c in groups.values():
        if len(c) > 1:
            n = sum(c.values()); tot += n; minority += n - max(c.values())
    return minority / tot if tot else 0.0
