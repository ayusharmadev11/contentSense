import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


LABELS = [
    "clean",
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

BERT_LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

THRESHOLDS = {
    "severe_toxic": 0.35,
    "threat": 0.25,
    "toxic": 0.90,
    "obscene": 0.35,
    "insult": 0.15,
    "identity_hate": 0.20
}


def get_bert_scores(row):

    return {
        label: float(row[f"bert_{label}"])
        for label in BERT_LABELS
    }


def bert_decision(scores):

    triggered = [
        label
        for label in BERT_LABELS
        if scores[label] >= THRESHOLDS[label]
    ]

    if not triggered:
        return "clean"

    return max(
        triggered,
        key=lambda label: scores[label]
    )


def main():

    bert_df = pd.read_csv(
        "data/processed/test_with_final_bert_predictions.csv"
    )

    baseline_df = pd.read_csv(
        "data/processed/test_with_baseline_predictions.csv"
    )

    # Keep only the columns required for fusion
    df = bert_df[
        [
            "id",
            "label",
            "bert_toxic",
            "bert_severe_toxic",
            "bert_obscene",
            "bert_threat",
            "bert_insult",
            "bert_identity_hate"
        ]
    ].copy()

    baseline_df = baseline_df[
        [
            "id",
            "baseline_predicted_label"
        ]
    ].copy()

    # Remove duplicate IDs before merging
    baseline_df = baseline_df.drop_duplicates(
        subset=["id"]
    )

    df = df.merge(
        baseline_df,
        on="id",
        how="left"
    )

    # Make sure the baseline prediction is always a string
    df["baseline_predicted_label"] = (
        df["baseline_predicted_label"]
        .fillna("clean")
        .astype(str)
    )

    predictions = []

    for _, row in df.iterrows():

        scores = get_bert_scores(row)

        bert_label = bert_decision(scores)

        baseline_label = row[
            "baseline_predicted_label"
        ]

        # Safety check
        if baseline_label not in LABELS:
            baseline_label = "clean"

        # --------------------------------------------------
        # Fusion strategy
        # --------------------------------------------------
        #
        # BERT remains the primary model.
        #
        # If BERT says the text is toxic, trust BERT.
        #
        # If BERT says clean but the baseline detects
        # a non-clean class, use the baseline signal.
        #
        # This allows TF-IDF to recover some cases that
        # BERT may miss.
        # --------------------------------------------------

        if bert_label == "clean":

            if baseline_label != "clean":
                predictions.append(
                    baseline_label
                )
            else:
                predictions.append(
                    "clean"
                )

        else:

            predictions.append(
                bert_label
            )

    df["fusion_predicted_label"] = predictions

    # Final safety check
    df["fusion_predicted_label"] = (
        df["fusion_predicted_label"]
        .fillna("clean")
        .astype(str)
    )

    y_true = df["label"].astype(str)

    y_pred = df[
        "fusion_predicted_label"
    ].astype(str)

    print("\n" + "=" * 60)
    print("BERT + BASELINE FUSION")
    print("=" * 60)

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
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    )

    print("\nWeighted F1:")
    print(
        f1_score(
            y_true,
            y_pred,
            labels=LABELS,
            average="weighted",
            zero_division=0
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    print(
        pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS
        )
    )

    print("\nPrediction Distribution:")

    print(
        df[
            "fusion_predicted_label"
        ].value_counts()
    )

    output_path = (
        "data/processed/"
        "test_with_fusion_predictions.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved predictions to:\n{output_path}"
    )


if __name__ == "__main__":
    main()