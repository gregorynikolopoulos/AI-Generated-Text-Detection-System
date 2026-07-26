# AI-Generated Text Detection System

A machine-learning project for distinguishing AI-generated text from human-written text. The project compares traditional text features with neural embeddings, evaluates several classifiers and ensembles, and estimates the proportion of AI-generated content in two collections of scientific abstracts.

The analysis was developed for the **COMP47750 Machine Learning with Python** assignment.

## Project overview

The main notebook builds an end-to-end classification workflow:

1. Load and explore a labeled corpus of AI- and human-written text.
2. Clean and tokenize the text.
3. Create Word2Vec, Doc2Vec, and Sentence-BERT embeddings.
4. Train and compare Logistic Regression, Random Forest, Gradient Boosting, SVM, and Naive Bayes classifiers.
5. Evaluate voting and stacking ensembles.
6. Retrain the selected model on the full labeled dataset.
7. Predict AI-generated content in two unseen abstract collections.
8. Quantify uncertainty with Wilson confidence intervals, a chi-square test, and prediction-confidence analysis.

```mermaid
flowchart LR
    A["Labeled text"] --> B["Preprocessing"]
    B --> C1["Word2Vec"]
    B --> C2["Doc2Vec"]
    B --> C3["Sentence-BERT"]
    C1 --> D["Combined embeddings"]
    C2 --> D
    C3 --> D
    D --> E["Candidate classifiers"]
    E --> F["Voting and stacking ensembles"]
    F --> G["Validation and model selection"]
    G --> H["Predictions on test sets A and B"]
    H --> I["Confidence intervals and statistical analysis"]
```

## Repository contents

| File | Description |
| --- | --- |
| `ML_assignmentII.ipynb` | Main analysis using Word2Vec, Doc2Vec, Sentence-BERT, multiple classifiers, ensembles, and statistical testing. |
| `machineLearning_1.ipynb` | Lightweight baseline comparing count/TF-IDF features with Naive Bayes, Logistic Regression, and k-nearest neighbors. |
| `ai_hum_text.csv` | Labeled training data with `Text` and `Class` columns. |
| `test_Abst_A.csv` | Unlabeled scientific abstracts in the `clean_abstract` column. |
| `test_Abst_B.csv` | A second unlabeled scientific-abstract collection with the same schema. |

At the current revision, the training file contains **100,561 rows**: 62,701 labeled `AI` and 37,860 labeled `Human`.

## Methods

### Text representations

- **Word2Vec** captures word-level semantic relationships.
- **Doc2Vec** creates a fixed-length representation of each document.
- **Sentence-BERT** uses the `all-MiniLM-L6-v2` model to produce contextual sentence embeddings.
- **Combined embeddings** concatenate all three representations.
- The baseline notebook separately evaluates bag-of-words and TF-IDF word/character n-grams.

### Models

- Logistic Regression
- Random Forest
- Gradient Boosting
- Linear Support Vector Machine
- Gaussian/Multinomial Naive Bayes
- k-nearest neighbors (baseline notebook)
- Soft-voting ensemble
- Stacking ensemble

The main notebook uses a stratified 80/20 train-validation split and reports accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and class-specific performance. F1-score is used as the primary selection metric because the training classes are moderately imbalanced.

## Recorded results

These are the results saved in `ML_assignmentII.ipynb` from its recorded run:

| Model | Accuracy | F1-score |
| --- | ---: | ---: |
| Logistic Regression with combined embeddings | 90.44% | 92.23% |
| Soft-voting ensemble | 89.92% | 91.99% |
| Stacking ensemble | **90.56%** | **92.35%** |

The recorded test-set analysis used 1,000 documents from each test collection:

| Test set | Predicted AI | 95% Wilson interval |
| --- | ---: | ---: |
| A | 36.6% | 33.67%–39.63% |
| B | 19.8% | 17.45%–22.38% |

The notebook reports a statistically significant difference between the two predicted proportions (`p < 0.001`). These figures are model estimates, not verified ground-truth labels.

> **Data-version note:** the CSV files currently in the repository contain 1,337 rows in test set A and 1,282 rows in test set B, while the saved notebook outputs describe an earlier 1,000-row run. Re-running the notebook will therefore update the test-set results.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/gregorynikolopoulos/AI-Generated-Text-Detection-System.git
cd AI-Generated-Text-Detection-System
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
pip install jupyter pandas numpy scipy scikit-learn matplotlib seaborn gensim sentence-transformers torch nltk
```

### 4. Open the notebooks

```bash
jupyter lab
```

Open `ML_assignmentII.ipynb` for the complete analysis or `machineLearning_1.ipynb` for the faster baseline.

The first run requires an internet connection to download the `all-MiniLM-L6-v2` model and the NLTK `punkt_tab` and `stopwords` resources. Generating Sentence-BERT embeddings and fitting every model may take significant time; a GPU can accelerate the embedding stage but is not required.

## Reproducing the analysis

Run the cells in `ML_assignmentII.ipynb` from top to bottom. The notebook:

- sets NumPy and PyTorch seeds to `42`;
- performs a stratified split with `random_state=42`;
- trains the embedding models and classifiers;
- selects the best-performing approach;
- retrains it on all labeled examples; and
- evaluates the two unlabeled test collections.

For a quicker experiment, run `machineLearning_1.ipynb`. Its TF-IDF and conventional classifiers use substantially fewer computational resources than the embedding pipeline.

## Interpreting the predictions

This detector should be treated as an experimental classifier rather than proof of authorship:

- Its validation data comes from the same general distribution as its training data.
- Performance on creative writing, journalism, social media, or text from newer language models is unknown.
- Confidence intervals quantify sampling uncertainty, but not model error or dataset shift.
- A high predicted probability does not establish that an individual document was generated by AI.
- Human editing, paraphrasing, and changes in generation models may reduce accuracy.

The results are most useful for corpus-level exploration and comparison, with human review for any consequential decision.

## License

No license file is currently included. Unless a license is added, the repository remains under the copyright holder's default rights.
