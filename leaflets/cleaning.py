"""Deterministic clean-up of openFDA label text so leaflets read like leaflets.

Removes: ALL-CAPS section banners, template residue ("Click here to enter ..."),
numeric cross-references such as "( 2.4 , 8.6 )", subsection numbers such as "2.1",
the "To report SUSPECTED ADVERSE REACTIONS ..." contact sentence (phone numbers would
otherwise count as safety numbers), and sentences that repeat an earlier one.
"""
import re

BANNERS = r"(?:INDICATIONS AND USAGE|INDICATIONS & USAGE|DOSAGE AND ADMINISTRATION|DOSAGE & ADMINISTRATION|" \
          r"CONTRAINDICATIONS|WARNINGS AND PRECAUTIONS|WARNINGS|PRECAUTIONS|ADVERSE REACTIONS|BOXED WARNING)"

def _tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))

def dedupe_sentences(text, threshold=0.8):
    kept, seen = [], []
    # segments = sentences, and bullet items ("• ...") so repeated bullet lists are caught too
    for s in re.split(r"(?<=[.!?])\s+|\s+(?=•)", text):
        t = _tokens(s)
        if not t:
            continue
        if any(len(t & p) / len(t | p) >= threshold or t <= p for p in seen):
            continue
        kept.append(s); seen.append(t)
    return " ".join(kept)

def clean_section(text):
    text = re.sub(r"\bTo report SUSPECTED ADVERSE REACTIONS.*$", "", text, flags=re.S | re.I)
    text = re.sub(r"Click here to enter \w+", " ", text, flags=re.I)
    text = re.sub(r"\b" + BANNERS + r"\b", " ", text)
    text = re.sub(r"\(\s*[\d.,\s]+\)", " ", text)                   # ( 2.4 , 8.6 )
    text = re.sub(r"\(\s*see[^)]*\)", " ", text, flags=re.I)        # (see WARNINGS)
    text = re.sub(r"\[\s*see[^\]]*\]", " ", text, flags=re.I)
    text = re.sub(r"(?<![\d.])\b\d+\.\d+\s+(?=[A-Z])", " ", text)   # "2.1 Recommended Dosing"
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"([.;:])\s*\.", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return dedupe_sentences(text)
