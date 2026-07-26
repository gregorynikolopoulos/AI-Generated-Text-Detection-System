# AI-Generated Text Detection System

[![Quality checks](https://github.com/gregorynikolopoulos/AI-Generated-Text-Detection-System/actions/workflows/quality.yml/badge.svg)](https://github.com/gregorynikolopoulos/AI-Generated-Text-Detection-System/actions/workflows/quality.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)

A reproducible machine-learning project for distinguishing AI-generated text
from human-written text. It combines a production-friendly TF-IDF baseline
with an exploratory neural-embedding ensemble and applies both approaches to
scientific-text classification.

Developed for the **COMP47750 Machine Learning with Python** assignment.

## Highlights

- Reusable training and prediction commands under `src/ai_text_detector/`
- A fast TF-IDF and Logistic Regression baseline
- Word2Vec, Doc2Vec, and Sentence-BERT experiments
- Voting and stacking ensemble comparisons
- Accuracy, precision, recall, F1, ROC-AUC, and confusion-matrix evaluation
- Wilson confidence intervals and statistical comparison of test corpora
- Automated tests and linting on Python 3.10–3.13
- Dedicated dataset documentation and model card

## How it works

```mermaid
flowchart LR
    A["Labeled text"] --> B["Validation and preprocessing"]
    B --> C1["TF-IDF baseline"]
    B --> C2["Word2Vec"]
    B --> C3["Doc2Vec"]
    B --> C4["Sentence-BERT"]
    C2 --> D["Combined embeddings"]
    C3 --> D
    C4 --> D
    C1 --> E["Model evaluation"]
    D --> E
    E --> F["Selected classifier"]
    F --> G["Predictions on unseen abstracts"]
    G --> H["Uncertainty analysis"]
```

## Recorded results

The reproducible baseline was rerun against the current repository data using
the default stratified 80/20 split:

| Model | Accuracy | AI F1-score |
| --- | ---: | ---: |
| TF-IDF and Logistic Regression | **92.27%** | **93.86%** |

Its aggregate predictions on the current test files are:

| Test set | Predicted AI | 95% Wilson interval |
| --- | ---: | ---: |
| A | 25.90% | 23.28%–28.70% |
| B | 5.40% | 4.16%–6.98% |

The detailed machine-readable results are stored in
`reports/baseline_validation.json` and `reports/current_test_summary.json`.

The advanced embedding notebook separately records these results from its
stratified 80/20 split:

| Model | Accuracy | AI F1-score |
| --- | ---: | ---: |
| Logistic Regression with combined embeddings | 90.44% | 92.23% |
| Soft-voting ensemble | 89.92% | 91.99% |
| Stacking ensemble | **90.56%** | **92.35%** |

Its test-set predictions differ from the baseline because it uses a distinct
embedding and ensemble pipeline. Model estimates are not ground-truth labels.
See [Dataset documentation](data/README.md).

## Quick start

### Installation

```bash
git clone https://github.com/gregorynikolopoulos/AI-Generated-Text-Detection-System.git
cd AI-Generated-Text-Detection-System

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

### Train the baseline

```bash
python -m ai_text_detector.train
```

This trains the TF-IDF and Logistic Regression pipeline, writes validation
metrics to `reports/baseline_validation.json`, retrains on the full labeled
dataset, and saves the generated model under `artifacts/`.

### Generate predictions

```bash
python -m ai_text_detector.predict \
  --model artifacts/tfidf_logistic.joblib \
  --input data/raw/test_Abst_A.csv \
  --output reports/predictions/test_set_a.csv
```

The output preserves the source columns and adds:

- `predicted_class`
- `probability_ai`
- `probability_human`

Summarize one or more prediction files with Wilson intervals:

```bash
python -m ai_text_detector.summarize \
  --input reports/predictions/test_set_a.csv \
  --output reports/test_set_a_summary.json
```

## Run the notebooks

Install the optional notebook environment:

```bash
pip install -r requirements.txt
jupyter lab notebooks
```

| Notebook | Purpose |
| --- | --- |
| `notebooks/01_tfidf_baseline.ipynb` | Compares count/TF-IDF features with Naive Bayes, Logistic Regression, and k-nearest neighbors. |
| `notebooks/02_embedding_ensemble.ipynb` | Compares neural embeddings, classifiers, voting, stacking, and statistical analyses. |

The first advanced-notebook run downloads `all-MiniLM-L6-v2` and NLTK
resources. Sentence-BERT embedding generation is the most computationally
expensive stage; a GPU can accelerate it but is not required.

## Project structure

```text
.
├── .github/workflows/quality.yml
├── data/
│   ├── README.md
│   └── raw/
├── notebooks/
│   ├── 01_tfidf_baseline.ipynb
│   └── 02_embedding_ensemble.ipynb
├── src/ai_text_detector/
│   ├── data.py
│   ├── model.py
│   ├── predict.py
│   ├── summarize.py
│   └── train.py
├── reports/
├── tests/
├── MODEL_CARD.md
├── pyproject.toml
└── requirements.txt
```

## Dataset

The labeled training file contains **100,561 samples**:

| Label | Samples | Share |
| --- | ---: | ---: |
| AI | 62,701 | 62.35% |
| Human | 37,860 | 37.65% |

The source, collection method, and license of the supplied datasets are not
currently documented. That provenance must be established before external
redistribution or use outside the original coursework context.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

GitHub Actions runs the same checks on every push and pull request. See
[CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance.

## Responsible use

This is an experimental classifier, not proof of authorship. Validation
performance may not transfer to creative writing, journalism, social media,
newer language models, paraphrased text, or heavily edited documents. Model
probabilities also do not capture label error or dataset shift.

Do not use predictions as the sole basis for disciplinary, academic,
employment, moderation, or legal decisions. See [MODEL_CARD.md](MODEL_CARD.md)
for intended uses, limitations, and risks.

## License

No software or dataset license has been selected yet. Until the repository
owner adds one, default copyright restrictions apply.
