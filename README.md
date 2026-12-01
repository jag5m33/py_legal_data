# LEDGAR: Legal Contract Clause Classification (NLP)

**Task:** read a clause from a commercial contract and predict which of 100 clause types it is (Governing Laws, Indemnifications, Confidentiality and so on).

**Why it matters:** reviewing contracts means finding and labelling clauses by hand, which takes lawyers hours. This model sorts each clause into one of 100 types automatically (test macro F1 0.82, accuracy 0.87), so a reviewer can go straight to the clauses that matter, such as indemnities or governing law. It also showed that most errors come from near-duplicate labels in the data, which tells a team where cleaning the labels would help most.

**Data:** the LEDGAR subset of [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue): 80,000 clauses from SEC filings.
**Tools:** Python, spaCy, scikit-learn, MLflow (experiment tracking), SHAP (explaining predictions).

## Results

Main metric: **macro F1**, which weights all 100 clause types equally, so rare types count as much as common ones.

| Model | Validation macro F1 | Test macro F1 | Test accuracy |
|---|---|---|---|
| **Logistic regression (TF-IDF, balanced)** | **0.81** | **0.82** | **0.87** |
| Complement Naive Bayes | 0.72 | 0.73 | 0.82 |

- Logistic regression won on every clause type.
- Train macro F1 is 0.99, so the model overfits. Most of the gap is in rare clause types.
- The test set was scored once, after the model was chosen.

## What I found

- **Most errors are label noise, not model errors.** The top confusions are near-synonyms: Governing Laws vs Applicable Laws, Amendments vs Modifications, Withholdings vs Tax Withholdings.
- **The EDA predicted this.** The duplicate clauses with conflicting labels were the same pairs the model later confused.
- **About three-quarters of "Applicable Laws" clauses are choice-of-law clauses**, the same kind as "Governing Laws" under a different heading. The model's top words for the two classes are almost identical.
- **The data is very imbalanced:** 3,167 examples of the largest class vs 23 of the smallest. That's why I use macro F1 and class weighting.

## How it works

Raw clause → cleaning → lemmatisation → stop words → TF-IDF → model → error analysis

- **Cleaning** (`src/clean.py`): lowercase; replace emails, URLs, money and numbers with tokens; strip list markers and punctuation.
- **Lemmatisation** (`src/lemmetizer.py`): spaCy, so "parties" becomes "party".
- **Stop words:** scikit-learn's list, but negations kept (no, not, without) because removing them flips meaning; legal filler added (shall, hereof, herein).
- **TF-IDF** (`src/tf_idf.py`): words and phrases up to 3 words, fitted on train only.
- **Models** (`src/models.py`): softmax logistic regression and Complement Naive Bayes.
- **MLflow:** logs every run's settings and scores, so the hyperparameters for both models were chosen from tracked runs.
- **SHAP** (`src/shap_ld.py`): waterfall and force plots showing which words pushed a clause towards its predicted type.
- **Error analysis** (`src/classification_error_analysis.py`): per-class scores, most-confused pairs, a confusion matrix and a table of wrong clauses to read.

Full stage-by-stage notes: [PIPELINE_NOTES.md](PIPELINE_NOTES.md)

## Repository

| Path | What it does |
|---|---|
| `notebooks/eda.ipynb` | Class balance, clause length, duplicates, leakage check |
| `notebooks/preprocess.ipynb` | Cleaning, lemmatisation and TF-IDF, saved to disk (run once) |
| `notebooks/models.ipynb` | Training, MLflow tracking, comparison, error analysis, SHAP, final test |
| `src/` | All reusable code used by the notebooks |

## Run it

```
python -m venv legal_venv
legal_venv\Scripts\activate        # Mac/Linux: source legal_venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Run `eda.ipynb`, `preprocess.ipynb`, then `models.ipynb`. To view tracked runs, run `mlflow ui` from `notebooks/`.

## Next steps

- Merge near-identical labels (e.g. Governing/Applicable Laws) to measure how much error is label noise.
- Compare against sentence-transformer embeddings.
