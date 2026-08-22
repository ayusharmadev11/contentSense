# ContentSense

> AI-powered content moderation using Toxic-BERT and a validation-tuned decision layer.

ContentSense is a multi-class content moderation system designed to detect and categorize toxic or harmful user-generated text.

The system uses **Toxic-BERT (`unitary/toxic-bert`)** to generate toxicity probabilities and applies a **frozen, validation-tuned decision layer** to convert those probabilities into a final moderation category.

The model is exposed through a lightweight **FastAPI** service for real-time inference.

---

## ✨ Features

- 🤖 Transformer-based toxicity detection
- 🧠 Toxic-BERT powered inference
- 🎯 Multi-class moderation
- ⚖️ Validation-tuned classification thresholds
- 🚀 FastAPI inference API
- 🍎 Apple Silicon / MPS acceleration
- 📊 Baseline comparison using TF-IDF + Logistic Regression
- 📈 Accuracy, Macro F1, Weighted F1 and confusion matrix evaluation
- 🔌 Clean separation between training, evaluation and production inference
- 🧪 Dedicated validation and held-out test datasets

---

# 🧠 Architecture

```text
                         ┌─────────────────────┐
                         │      User Text      │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │      FastAPI        │
                         │   POST /moderate    │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     Tokenizer       │
                         │   BERT Tokenizer    │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │     Toxic-BERT      │
                         │                     │
                         │ unitary/toxic-bert  │
                         └──────────┬──────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────┐
                    │     Toxicity Probabilities   │
                    │                              │
                    │ toxic                        │
                    │ severe_toxic                 │
                    │ obscene                      │
                    │ threat                       │
                    │ insult                       │
                    │ identity_hate                 │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │   Frozen Decision Layer      │
                    │                              │
                    │ Validation-tuned thresholds  │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                         ┌─────────────────────┐
                         │   Final Label       │
                         │                     │
                         │ clean               │
                         │ toxic               │
                         │ severe_toxic        │
                         │ obscene             │
                         │ threat              │
                         │ insult              │
                         │ identity_hate       │
                         └─────────────────────┘

```

# 🏷️ Supported Categories

ContentSense classifies text into the following categories:

| Label           | Description                                     |
| --------------- | ----------------------------------------------- |
| `clean`         | No detected toxicity                            |
| `toxic`         | General toxic or abusive language               |
| `severe_toxic`  | Highly toxic or aggressively abusive content    |
| `obscene`       | Obscene or sexually explicit offensive language |
| `threat`        | Threatening language                            |
| `insult`        | Direct insults or abusive language              |
| `identity_hate` | Hate or abuse targeting an identity/group       |

# 🤖 Model

### ContentSense uses:

Model: unitary/toxic-bert

Toxic-BERT is a BERT-based transformer model trained for toxicity-related text classification
Instead of directly selecting the label with the highest probability, ContentSense uses a separate decision layer.

### Why?

The raw model probabilities are not equally calibrated across the different toxicity categories.

For example, a model may produce:

```text
toxic:        0.87
threat:       0.81
insult:       0.42
```

Simply selecting the highest probability does not necessarily produce the best classification.
Therefore, thresholds were optimized on a validation set and then frozen before evaluation on the held-out test set.

# 🎯 Frozen Decision Thresholds

The final production thresholds are:
| Category        | Threshold |
| --------------- | --------: |
| `severe_toxic`  |    `0.35` |
| `threat`        |    `0.25` |
| `toxic`         |    `0.90` |
| `obscene`       |    `0.35` |
| `insult`        |    `0.15` |
| `identity_hate` |    `0.20` |

These thresholds are stored centrally in:

```code
ml/src/config.py
```

The production API does not perform threshold tuning.

# 📊 Model Evaluation

The dataset was split into:
```text
Training      → 2,974 samples
Validation    →   637 samples
Test          →   638 samples
```

The validation set was used exclusively for threshold optimization.

The test set remained untouched until final evaluation.

### Final Toxic-BERT Results
| Metric      |      Score |
| ----------- | ---------: |
| Accuracy    | **73.67%** |
| Macro F1    | **64.14%** |
| Weighted F1 | **72.31%** |

### Classification Performance
| Class         | Precision | Recall |   F1 |
| ------------- | --------: | -----: | ---: |
| clean         |      0.81 |   1.00 | 0.89 |
| toxic         |      0.67 |   0.51 | 0.58 |
| severe_toxic  |      0.63 |   0.76 | 0.69 |
| obscene       |      0.72 |   0.67 | 0.69 |
| threat        |      0.82 |   0.58 | 0.68 |
| insult        |      0.62 |   0.56 | 0.59 |
| identity_hate |      0.67 |   0.25 | 0.36 |

# 🆚 Baseline Comparison

A traditional machine-learning baseline was implemented using:
```text
TF-IDF
   ↓
Logistic Regression
```
The baseline achieved:
```text
Accuracy:  56.24%
Macro F1:   49.78%
```
The finalized Toxic-BERT system achieved:
```text
Accuracy:  73.67%
Macro F1:   64.14%
```

This demonstrated that the transformer-based approach provided substantially better overall performance for the balanced multi-class dataset.

# 🧪 Development Experiments

Several approaches were evaluated during development.
TF-IDF + Logistic Regression
Used as the traditional ML baseline.

```text
Accuracy: 56.24%
Macro F1: 49.78%
```

# 🚀 API

ContentSense exposes a REST API using FastAPI.
Start the API

From the project root:
```code
uvicorn backend.main:app --reload
```

The API will start at:
```text
http://127.0.0.1:8000
```

Interactive API documentation:
```text
http://127.0.0.1:8000/docs 
```

# 📁 Project Structure

contentSense/
│
├── backend/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── raw/
│   │
│   └── processed/
│       ├── toxicity.csv
│       ├── toxicity_cleaned.csv
│       ├── toxicity_features.csv
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       ├── validation_with_bert_predictions.csv
│       ├── validation_with_bert_tuned_predictions.csv
│       └── test_with_final_bert_predictions.csv
│
├── ml/
│   ├── __init__.py
│   │
│   └── src/
│       ├── __init__.py
│       ├── config.py
│       │
│       ├── preprocessing/
│       │   ├── __init__.py
│       │   ├── prepare_dataset.py
│       │   ├── build_features.py
│       │   ├── feature_extractor.py
│       │   ├── text_cleaner.py
│       │   ├── train_test_split.py
│       │   └── create_validation_split.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── baseline.py
│       │   ├── toxic_bert_inference.py
│       │   └── hybrid_baseline.py
│       │
│       ├── inference/
│       │   ├── __init__.py
│       │   └── moderate_text.py
│       │
│       └── evaluation/
│           ├── __init__.py
│           ├── evaluate_bert.py
│           ├── compare_models.py
│           ├── tune_bert_thresholds.py
│           ├── final_bert_evaluation.py
│           ├── confusion_matrix.py
│           └── fusion_model.py
│
├── .venv/
│
├── requirements.txt
├── README.md
└── .gitignore

# 🔄 ML Pipeline

Raw Dataset
     │
     ▼
Dataset Preparation
     │
     ▼
Text Cleaning
     │
     ▼
Feature Extraction
     │
     ▼
Balanced Dataset
     │
     ▼
Train / Validation / Test Split
     │
     ├───────────────┐
     │               │
     ▼               ▼
Baseline         Toxic-BERT
     │               │
     │               ▼
     │        Validation Threshold
     │            Optimization
     │               │
     │               ▼
     │        Frozen Thresholds
     │               │
     └───────┬───────┘
             ▼
       Model Evaluation
             │
             ▼
      Final Toxic-BERT
             │
             ▼
          FastAPI


