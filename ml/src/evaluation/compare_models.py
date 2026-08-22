import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


BASELINE_PATH = (
    "data/processed/"
    "test_with_baseline_predictions.csv"
)

BERT_PATH = (
    "data/processed/"
    "test_with_bert_predictions.csv"
)


def evaluate_model(
    y_true,
    y_pred,
    model_name
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    print(
        f"\n{'=' * 60}"
    )

    print(
        f"{model_name}"
    )

    print(
        f"{'=' * 60}"
    )

    print(
        f"Accuracy:    {accuracy:.4f}"
    )

    print(
        f"Macro F1:    {macro_f1:.4f}"
    )

    print(
        f"Weighted F1: {weighted_f1:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


def main():

    baseline_df = pd.read_csv(
        BASELINE_PATH
    )

    bert_df = pd.read_csv(
        BERT_PATH
    )

    # Ensure both files refer to the same
    # test examples.
    if not baseline_df["id"].equals(
        bert_df["id"]
    ):

        raise ValueError(
            "Baseline and BERT test rows "
            "do not match."
        )

    y_true = baseline_df["label"]

    baseline_pred = baseline_df[
        "baseline_predicted_label"
    ]

    bert_pred = bert_df[
        "bert_decision_label"
    ]

    baseline_result = evaluate_model(
        y_true,
        baseline_pred,
        "TF-IDF + Logistic Regression"
    )

    bert_result = evaluate_model(
        y_true,
        bert_pred,
        "Toxic-BERT + Decision Layer"
    )

    comparison = pd.DataFrame(
        [
            baseline_result,
            bert_result
        ]
    )

    print(
        "\nModel Comparison:"
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    comparison.to_csv(
        "data/processed/"
        "model_comparison.csv",
        index=False
    )


if __name__ == "__main__":
    main()