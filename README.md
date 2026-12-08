# Plain-Language Medicine Leaflets for Pakistani Patients

Code for the paper *Plain-Language Medicine Leaflets for Pakistani Patients: Evaluating Large Language Models for
Cross-Lingual Simplification of Drug Information into Urdu and Roman Urdu*.

The pipeline turns English drug labels (openFDA) into plain-language Urdu and Roman Urdu, and compares:

| System | What it does |
|---|---|
| B1 classical | Glossary substitution and sentence splitting, NLLB-200 translation, rule-based Roman Urdu transliteration |
| B2 neural MT | NLLB-200 translation of the original leaflet |
| Zero-shot | Instruction only |
| Few-shot | Instruction plus 2 example leaflets with plain-language Urdu and Roman Urdu versions |
| Few-shot + glossary (proposed) | Few-shot plus plain-language equivalents of the medical terms found in the leaflet |

The three prompting regimes are run with Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct and Gemma-2-9B-it in 4-bit NF4.
Outputs are scored for readability (sentence length, technical-word ratio), fidelity (back-translation BERTScore
and chrF, LaBSE similarity) and safety (recall of the numbers in the dosage, contraindication and warning sections).

## Running it

Everything runs from **`run_all.ipynb`** on one Google Colab GPU (a free T4 is enough).

1. Copy this folder to Google Drive as `MyDrive/leaflets_code`.
2. Open `run_all.ipynb` in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. Accept the licences for `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it` on Hugging Face,
   and add a read token as the Colab secret `HF_TOKEN`.
4. *Runtime → Run all.*

Every output is appended to `outputs/` on Drive as soon as it is generated or scored. If Colab disconnects,
run all cells again and the pipeline continues where it stopped.

| Step | Script | Output |
|---|---|---|
| Leaflets | `01_fetch_leaflets.py`, `01b_clean_leaflets.py`, `02_make_splits.py`, `check_setup.py` | `data/leaflets.jsonl` (50 labels; 5 held out as exemplars, 45 test) |
| Generation | `03_generate.py` | `outputs/generations.jsonl` |
| Scoring | `04_evaluate.py` | `outputs/scores.jsonl` |
| Efficiency | `06_efficiency.py` | `outputs/efficiency.jsonl` (Qwen2.5-7B, NF4 vs INT8) |
| Tables and figure | `05_analyse.py` | `outputs/paper/` (LaTeX tables, `significance.csv`, Fig. 2) |
| Human review and errors | `07_annotation.py` | `outputs/annotation/` (blind sheets, Cohen's kappa, 60-case error sample) |

The paper's results use seed 42 (`SEEDS = [42]` in the notebook). Set `SEEDS = [42, 1024, 2026]` for three seeds.

On a T4, generation takes several GPU-hours per model, and scoring takes about 3 hours. The paper's runs took about 19 GPU-hours in total.

## Files

* `config.yaml`: models, seeds, decoding settings (temperature 0.7, top-p 0.9, up to 1280 new tokens) and metric settings.
* `data/drugs.txt`: the 50 medicines. `data/glossary.tsv`: 102 medical terms with plain English, Urdu and Roman Urdu equivalents.
* `data/exemplars.jsonl`: the 5 held-out exemplar leaflets with plain-language Urdu and Roman Urdu versions, drafted with an AI assistant from the cleaned labels (the first 2 are used as few-shot examples).
* `data/splits.json`: the fixed exemplar/test split. `data/urdu_technical.txt`: formal Urdu medical words for the technical-word ratio.
* `leaflets/`: prompts, LLM runner, NLLB wrapper, rule-based baseline, metrics, statistics and the resumable result store.

## Testing without a GPU

`--mock` on `03_generate.py`, `04_evaluate.py` and `06_efficiency.py` replaces the models with fakes so the pipeline can be
checked end to end on a CPU. Mock outputs are meaningless and must never be reported.
