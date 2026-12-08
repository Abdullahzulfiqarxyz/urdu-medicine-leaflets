"""Prompt construction for zero-shot, few-shot and few-shot+glossary systems."""
import re
from .textutils import leaflet_to_text

HEADINGS = {
    "urdu": ["یہ دوا کس لیے ہے", "دوا کیسے لیں", "یہ دوا نہ لیں اگر", "احتیاط", "ممکنہ مضر اثرات"],
    "roman_urdu": ["Ye dawa kis liye hai", "Dawa kaise lein", "Ye dawa na lein agar", "Ehtiyaat", "Mumkina muzir asraat"],
}
LANG_NAME = {"urdu": "Urdu written in Urdu (Nastaliq/Arabic) script",
             "roman_urdu": "Roman Urdu (Urdu written in Latin letters, as Pakistanis type in SMS/WhatsApp)"}

SYSTEM = ("You are a careful pharmacist in Pakistan who rewrites medicine leaflets for patients "
          "with basic schooling.")

def instruction(lang):
    h = "\n".join(f"{i+1}. {x}" for i, x in enumerate(HEADINGS[lang]))
    return (
        f"Rewrite the English medicine leaflet below in plain {LANG_NAME[lang]}.\n"
        "Rules:\n"
        "- Use short sentences (at most 15 words) and everyday words a patient would say.\n"
        "- Keep EVERY dose, number, unit, time interval and frequency exactly as in the original.\n"
        "- Keep EVERY warning, contraindication and serious side effect. Do not add medical advice "
        "that is not in the leaflet.\n"
        "- Replace medical jargon with simple words; keep drug names unchanged.\n"
        f"- Use exactly these five headings, in this order:\n{h}\n"
        "Output only the rewritten leaflet.")

def glossary_hint(leaflet_text, glossary, lang, max_terms=25):
    col = "plain_urdu" if lang == "urdu" else "roman_urdu"
    hits, low = [], leaflet_text.lower()
    for g in glossary:
        if re.search(r"\b" + re.escape(g["term"]) + r"\b", low) and len(hits) < max_terms:
            hits.append(f"- {g['term']} -> {g[col]}")
    if not hits:
        return ""
    return "Use these plain-language equivalents where the terms appear:\n" + "\n".join(hits) + "\n\n"

def build_messages(leaflet, lang, exemplars=(), glossary=None):
    """Return a chat message list. Exemplars are dicts with 'leaflet' and gold text per language."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in exemplars:
        msgs.append({"role": "user", "content": instruction(lang) + "\n\nLEAFLET:\n" + leaflet_to_text(ex["leaflet"])})
        msgs.append({"role": "assistant", "content": ex[lang]})
    src = leaflet_to_text(leaflet)
    hint = glossary_hint(src, glossary, lang) if glossary else ""
    msgs.append({"role": "user", "content": instruction(lang) + "\n\n" + hint + "LEAFLET:\n" + src})
    return msgs
