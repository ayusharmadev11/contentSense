import pandas as pd

from sklearn.metrics import (
    f1_score,
    classification_report,
)


VALIDATION_PATH = (
    "data/processed/"
    "validation_with_bert_predictions.csv"
)


OUTPUT_PATH = (
    "data/processed/"
    "validation_with_bert_tuned_predictions.csv"
)


BERT_LABELS = [
    "severe_toxic",
    "threat",
    "toxic",
    "obscene",
    "insult",
    "identity_hate",
]


LABELS = [
    "clean",
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


THRESHOLD_VALUES = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


def predict_label(
    row,
    thresholds
):

    # Priority order matters.
    #
    # More severe categories are checked first.

    for label in BERT_LABELS:

        score = row[
            f"bert_{label}"
        ]

        if score >= thresholds[label]:
            return label

    return "clean"


def generate_predictions(
    df,
    thresholds
):

    return [
        predict_label(
            row,
            thresholds
        )
        for _, row in df.iterrows()
    ]


def calculate_macro_f1(
    df,
    thresholds
):

    predictions = generate_predictions(
        df,
        thresholds
    )

    return f1_score(
        df["label"],
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )


def main():

    df = pd.read_csv(
        VALIDATION_PATH
    )

    print(
        "Validation samples:",
        len(df)
    )

    # Start with the standard 0.50 threshold.

    thresholds = {
        label: 0.50
        for label in BERT_LABELS
    }

    starting_score = calculate_macro_f1(
        df,
        thresholds
    )

    print(
        f"\nStarting Macro F1: "
        f"{starting_score:.4f}"
    )

    print(
        "\nOptimizing thresholds..."
    )

    # Greedy coordinate search.
    #
    # Optimize one class at a time while
    # keeping the others fixed.

    for label in BERT_LABELS:

        best_threshold = thresholds[
            label
        ]

        best_score = calculate_macro_f1(
            df,
            thresholds
        )

        for threshold in THRESHOLD_VALUES:

            candidate_thresholds = (
                thresholds.copy()
            )

            candidate_thresholds[
                label
            ] = threshold

            score = calculate_macro_f1(
                df,
                candidate_thresholds
            )

            if score > best_score:

                best_score = score

                best_threshold = (
                    threshold
                )

        thresholds[label] = (
            best_threshold
        )

        print(
            f"\n{label}"
        )

        print(
            f"Best threshold: "
            f"{best_threshold:.2f}"
        )

        print(
            f"Macro F1 after optimization: "
            f"{best_score:.4f}"
        )

    # Generate final validation predictions.

    df[
        "bert_tuned_predicted_label"
    ] = generate_predictions(
        df,
        thresholds
    )

    final_macro_f1 = f1_score(
        df["label"],
        df[
            "bert_tuned_predicted_label"
        ],
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "VALIDATION THRESHOLD RESULTS"
    )

    print(
        "=" * 60
    )

    print(
        "\nOptimized thresholds:"
    )

    for label, threshold in (
        thresholds.items()
    ):

        print(
            f"{label}: "
            f"{threshold:.2f}"
        )

    print(
        f"\nStarting Macro F1: "
        f"{starting_score:.4f}"
    )

    print(
        f"Final Macro F1: "
        f"{final_macro_f1:.4f}"
    )

    print(
        "\nPrediction distribution:"
    )

    print(
        df[
            "bert_tuned_predicted_label"
        ].value_counts()
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            df["label"],
            df[
                "bert_tuned_predicted_label"
            ],
            labels=LABELS,
            zero_division=0
        )
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nSaved validation results to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()