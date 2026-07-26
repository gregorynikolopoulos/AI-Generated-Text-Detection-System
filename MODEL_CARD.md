# Model card

## Model description

This repository contains two experimental approaches for distinguishing
AI-generated text from human-written text:

1. A reproducible baseline using word-level TF-IDF unigrams and bigrams with
   Logistic Regression.
2. An exploratory stacking ensemble using Word2Vec, Doc2Vec, and
   `all-MiniLM-L6-v2` Sentence-BERT embeddings.

The models were developed for machine-learning coursework and research
exploration, not as forensic authorship tools.

## Intended use

- Comparing model behavior on labeled scientific text.
- Estimating aggregate prediction rates across text collections.
- Demonstrating text feature extraction, classification, ensembling, and
  uncertainty analysis.

## Out-of-scope use

The models should not be used as the sole basis for academic misconduct,
employment, moderation, legal, or disciplinary decisions. A prediction does
not prove who or what produced a document.

## Training data

The included labeled dataset contains 100,561 samples:

| Label | Samples | Share |
| --- | ---: | ---: |
| AI | 62,701 | 62.35% |
| Human | 37,860 | 37.65% |

The original source, collection procedure, and dataset license are not yet
documented in the repository. This limits reproducibility and external use.

## Evaluation

The advanced notebook records the following validation results:

| Model | Accuracy | AI F1-score |
| --- | ---: | ---: |
| Logistic Regression with combined embeddings | 90.44% | 92.23% |
| Soft-voting ensemble | 89.92% | 91.99% |
| Stacking ensemble | 90.56% | 92.35% |

These measurements reflect the notebook's stratified 80/20 split. They do not
establish performance on unrelated domains, newer language models, edited AI
text, or adversarially modified text.

## Limitations and risks

- Performance may deteriorate under dataset shift.
- Scientific text is not representative of all writing.
- Paraphrasing and human editing can alter prediction behavior.
- Classifier probabilities may be poorly calibrated.
- Aggregate confidence intervals capture sampling uncertainty, not model error,
  label error, or dataset shift.
- False positives can cause serious harm if predictions are overinterpreted.

## Recommendations

Use predictions for exploratory, aggregate analysis. Report uncertainty,
inspect failure cases, evaluate new domains with verified labels, and require
human review for any consequential use.
