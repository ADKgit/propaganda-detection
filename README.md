# Propaganda Technique Classification and Span Detection

NLP coursework for Advanced Natural Language Engineering (G5114), University of Sussex.
Detecting propaganda techniques in text, comparing a classical baseline (TF-IDF +
Logistic Regression) against a fine-tuned transformer (DistilBERT) across two tasks of
increasing difficulty.

## Overview

The project tackles two related tasks on a labelled dataset of sentences with annotated
propaganda spans (marked with `<BOS>`/`<EOS>`):

- **Task 1 — known-span technique classification.** Given a span already known to be
  propaganda, classify it into one of **8** technique labels.
- **Task 2 — full span + technique detection.** Decide *whether* a sentence contains
  propaganda, *where* the span is, and *which* technique it uses (**9** labels, including
  `not_propaganda`), framed as BIO sequence labelling.

The headline finding: known-span classification is achievable, but **exact** span +
technique detection is dramatically harder — and that gap is reported honestly rather
than hidden.

## Dataset

- TSV format, two columns: `label` and `tagged_in_context` (the full sentence with
  `<BOS>`/`<EOS>` markers around the annotated span).
- **2,560** training and **640** validation examples.
- 8 technique labels (`appeal_to_fear_prejudice`, `causal_oversimplification`, `doubt`,
  `exaggeration,minimisation`, `flag_waving`, `loaded_language`, `name_calling,labeling`,
  `repetition`) plus `not_propaganda`.
- Heavily imbalanced — `not_propaganda` is the largest class (1,269 train / 331 val).
  Macro F1 is therefore the primary metric, since accuracy is misleading under imbalance.
- Removing `not_propaganda` for Task 1 leaves **1,291** train / **309** validation spans.

The dataset is **not included** in this repository (provided as coursework material).
Place `propaganda_train.tsv` and `propaganda_val.tsv` in the project root before running.

## Approach

**Task 1**
- Majority-class baseline.
- **TF-IDF + Logistic Regression** — compared three inputs (span only / sentence only /
  span + sentence) and unigram vs unigram+bigram features, with a regularisation sweep
  (C = 0.01, 0.1, 1, 10, 100). Best: span-only, unigrams, C = 100 — the annotated span
  carried the strongest signal, and added sentence context introduced noise.
- **DistilBERT** fine-tuned on span-only input (4 epochs, lr 2e-5, batch 16, max length
  128, weight decay 0.01).

**Task 2**
- **Sentence-level TF-IDF + Logistic Regression** baseline on the cleaned sentence
  (unigram+bigram, `min_df=2`, `max_df=0.95`, `class_weight="balanced"`).
- **DistilBERT BIO token classifier** for joint span boundary + technique detection
  (max length 256, 6 epochs, lr 2e-5, batch 16, weight decay 0.01, capped class weights
  with a maximum weight of 10).

## Results

**Task 1 — known-span technique classification (validation)**

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|---------:|---------:|------------:|
| Majority baseline | 0.0971 | 0.0221 | 0.0172 |
| TF-IDF + Logistic Regression (span, C=100) | 0.5081 | 0.5078 | 0.5131 |
| **DistilBERT (span)** | **0.5761** | **0.5677** | **0.5757** |

**Task 2 — sentence-level baseline (validation)**

| Model | Accuracy | Macro F1 | Weighted F1 |
|-------|---------:|---------:|------------:|
| Majority baseline | 0.5172 | 0.0758 | 0.3526 |
| Sentence-level TF-IDF + Logistic Regression | 0.4234 | 0.3023 | 0.4516 |

The TF-IDF model scores *lower accuracy* but *much higher macro F1* than the majority
baseline — it sacrifices some `not_propaganda` accuracy to actually recognise minority
classes, which is the point.

**Task 2 — exact span + technique detection (seqeval, exact match)**

| Model | Span Precision | Span Recall | Span F1 |
|-------|---------------:|------------:|--------:|
| DistilBERT BIO (capped weight = 10) | 0.0050 | 0.0453 | 0.0090 |

Exact span detection is far harder than known-span classification. The model learned to
predict non-`O` labels but rarely matched exact gold boundaries *and* technique under the
strict seqeval criterion. (Token-level diagnostics: accuracy 0.4994, macro F1 0.1876.)

## Engineering: two bugs found and fixed

Both bugs initially produced misleading scores; finding and documenting them was part of
the work.

1. **Silent gold-span loss.** The first BIO preprocessing used whitespace tokenisation and
   missed `<BOS>`/`<EOS>` markers attached to nearby text — only **114 of 309** validation
   spans survived. Fixed with regex-based span extraction, recovering **all 309**.
2. **O-label collapse.** The unweighted BIO model predicted almost only `O`, giving ~78%
   token accuracy but near-zero macro F1. Fixed with a capped class-weighted loss.

## Error analysis

- **Task 1:** DistilBERT correctly classified 64 examples TF-IDF got wrong; TF-IDF got 43
  that DistilBERT missed; both correct on 114, both wrong on 88. Remaining errors cluster
  around semantically overlapping techniques (e.g. `doubt` vs `causal_oversimplification`).
- **Task 2:** the model over-predicted badly — **1,461 predicted spans vs 309 true**
  (~5×), giving very low precision. Breakdown: 274 false positives, 294 wrong/partial
  spans, 57 correct no-span, 14 exact/partly correct, 1 missed. Over-prediction is a direct
  side effect of up-weighting rare labels to escape the O-collapse.

## Limitations & future work

- The validation set was used for both model selection and final reporting, so results may
  be slightly optimistic — a held-out test set or cross-validation would be more robust.
- Future directions: stronger encoders (BERT / RoBERTa / DeBERTa); a **two-stage pipeline**
  separating span detection from technique classification (directly targeting the
  over-prediction problem); focal loss or span-token oversampling for imbalance; more data.

## Tech stack

Python 3.12 · scikit-learn · Hugging Face Transformers (DistilBERT) · PyTorch ·
seqeval · pandas · NumPy · matplotlib

## Repository structure

```
.
├── propaganda_detection.ipynb   # full pipeline: preprocessing, both tasks, evaluation, error analysis
├── propaganda_train.tsv         # not committed (coursework data)
├── propaganda_val.tsv           # not committed (coursework data)
├── outputs/                     # generated reports, predictions and metrics (CSV/TXT)
└── README.md
```

## How to run

1. Install Python 3.12 and the dependencies:
   ```
   pip install pandas numpy scikit-learn torch transformers seqeval matplotlib
   ```
2. Place `propaganda_train.tsv` and `propaganda_val.tsv` in the project root (see Dataset).
3. Open `propaganda_detection.ipynb` and run all cells. Results are written to `outputs/`.

> A GPU is recommended for the DistilBERT models; the TF-IDF + Logistic Regression
> baselines run in seconds on CPU.# propaganda-detection

