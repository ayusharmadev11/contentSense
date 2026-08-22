import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


INPUT_PATH = (
    "data/processed/"
    "test_with_bert_predictions.csv"
)


# The dataset was converted from multi-label
# Jigsaw data into a single-label problem using
# this priority order.
LABEL_PRIORITY = [
    "severe_toxic",
    "threat",
    "toxic",
    "obscene",
    "insult",
    "identity_hate"
]


# Initial thresholds.
# We will tune these after seeing the results.
THRESHOLDS = {
    "severe_toxic": 0.50,
    "threat": 0.50,
    "toxic": 0.50,
    "obscene": 0.50,
    "insult": 0.50,
    "identity_hate": 0.50
}


def predict_single_label(row):

    # Check labels according to priority.
    for label in LABEL_PRIORITY:

        score = row[
            f"bert_{label}"
        ]

        threshold = THRESHOLDS[
            label
        ]

        if score >= threshold:
            return label

    # No toxicity category crossed its threshold.
    return "clean"


def main():

    df = pd.read_csv(
        INPUT_PATH
    )

    df[
        "bert_decision_label"
    ] = df.apply(
        predict_single_label,
        axis=1
    )

    y_true = df["label"]

    y_pred = df[
        "bert_decision_label"
    ]

    print("\nBERT Decision Layer")
    print("===================")

    print("\nPrediction distribution:")
    print(
        y_pred.value_counts()
    )

    print("\nAccuracy:")
    print(
        accuracy_score(
            y_true,
            y_pred
        )
    )

    print("\nMacro F1:")
    print(
        f1_score(
            y_true,
            y_pred,
            average="macro"
        )
    )

    print("\nWeighted F1:")
    print(
        f1_score(
            y_true,
            y_pred,
            average="weighted"
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=[
                "clean",
                "toxic",
                "severe_toxic",
                "obscene",
                "threat",
                "insult",
                "identity_hate"
            ]
        )
    )

    df.to_csv(
        INPUT_PATH,
        index=False
    )

    print(
        "\nSaved BERT decision labels."
    )


if __name__ == "__main__":
    main()