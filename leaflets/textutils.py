"""Tokenisation and normalisation helpers shared by all systems and metrics."""
import re, csv, unicodedata

URDU_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
URDU_SENT_END = r"(?<=[.!?۔؟])\s+"
ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")

def normalise(text):
    text = unicodedata.normalize("NFC", text).translate(URDU_DIGITS)
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ه", "ہ")
    return re.sub(r"\s+", " ", text).strip()

def sentences(text):
    text = normalise(text)
    return [s for s in re.split(URDU_SENT_END, text) if s.strip()]

def words(text):
    # works for Latin and Arabic script; keeps numbers with decimals
    return re.findall(r"[\w؀-ۿ]+(?:[.,]\d+)?", normalise(text))

def leaflet_to_text(leaflet, section_names=True):
    titles = {"indications": "What it is used for", "dosage": "How to take it",
              "contraindications": "Do not take it if", "warnings": "Warnings",
              "side_effects": "Possible side effects"}
    parts = []
    for k, v in leaflet["sections"].items():
        if v:
            parts.append(f"{titles.get(k, k)}: {v}" if section_names else v)
    return "\n".join(parts)

def load_glossary(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # longest terms first so "renal impairment" wins over "renal"
    return sorted(rows, key=lambda r: -len(r["term"]))
