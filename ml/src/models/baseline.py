import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)


TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
OUTPUT_PATH = "data/processed/test_with_baseline_predictions.csv"


def main():

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    train_df = train_df.dropna(
        subset=["clean_text", "label"]
    )

    test_df = test_df.dropna(
        subset=["clean_text", "label"]
    )

    X_train = train_df["clean_text"]
    y_train = train_df["label"]

    X_test = test_df["clean_text"]
    y_test = test_df["label"]

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    test_df["baseline_predicted_label"] = y_pred

    test_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("\nMacro F1:")
    print(
        f1_score(
            y_test,
            y_pred,
            average="macro"
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    print(
        f"\nSaved predictions to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()