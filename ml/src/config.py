BERT_MODEL_NAME = "unitary/toxic-bert"

BERT_THRESHOLDS = {
    "severe_toxic": 0.35,
    "threat": 0.25,
    "toxic": 0.90,
    "obscene": 0.35,
    "insult": 0.15,
    "identity_hate": 0.20,
}

BERT_LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]