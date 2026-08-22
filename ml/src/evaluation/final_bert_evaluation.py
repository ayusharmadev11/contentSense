import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


TEST_PATH = (
    "data/processed/"
    "test_with_bert_predictions.csv"
)


LABELS = [
    "clean",
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


BERT_LABELS = [
    "severe_toxic",
    "threat",
    "toxic",
    "obscene",
    "insult",
    "identity_hate",
]


# These thresholds were selected ONLY
# using the validation set.

THRESHOLDS = {
    "severe_toxic": 0.35,
    "threat": 0.25,
    "toxic": 0.90,
    "obscene": 0.35,
    "insult": 0.15,
    "identity_hate": 0.20,
}


def predict_label(row):

    # Priority order.
    #
    # More severe categories are checked first.

    for label in BERT_LABELS:

        score = row[
            f"bert_{label}"
        ]

        if score >= THRESHOLDS[label]:

            return label

    return "clean"


def main():

    df = pd.read_csv(
        TEST_PATH
    )

    print(
        f"Test samples: {len(df)}"
    )

    # Generate predictions.

    df[
        "final_bert_predicted_label"
    ] = df.apply(
        predict_label,
        axis=1
    )

    y_true = df["label"]

    y_pred = df[
        "final_bert_predicted_label"
    ]

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "FINAL TOXIC-BERT EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        "\nFrozen thresholds:"
    )

    for label, threshold in (
        THRESHOLDS.items()
    ):

        print(
            f"{label}: {threshold}"
        )

    print(
        f"\nAccuracy: "
        f"{accuracy:.4f}"
    )

    print(
        f"Macro F1: "
        f"{macro_f1:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{weighted_f1:.4f}"
    )

    print(
        "\nPrediction distribution:"
    )

    print(
        y_pred.value_counts()
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    print(
        "\nConfusion Matrix:"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    print(
        matrix_df
    )

    output_path = (
        "data/processed/"
        "test_with_final_bert_predictions.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved final predictions to:"
    )

    print(
        output_path
    )


if __name__ == "__main__":
    main()