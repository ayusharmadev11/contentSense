import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TRAIN_PATH = (
    "data/processed/train.csv"
)

TEST_PATH = (
    "data/processed/test.csv"
)

OUTPUT_PATH = (
    "data/processed/"
    "test_with_hybrid_baseline_predictions.csv"
)


TEXT_COLUMN = "clean_text"

NUMERIC_COLUMNS = [
    "text_length",
    "caps_ratio",
    "punctuation_density",
    "url_count",
    "exclamation_count",
]


def main():

    train_df = pd.read_csv(
        TRAIN_PATH
    )

    test_df = pd.read_csv(
        TEST_PATH
    )

    train_df = train_df.dropna(
        subset=[
            TEXT_COLUMN,
            "label"
        ]
    )

    test_df = test_df.dropna(
        subset=[
            TEXT_COLUMN,
            "label"
        ]
    )

    X_train = train_df[
        [
            TEXT_COLUMN,
            *NUMERIC_COLUMNS
        ]
    ]

    y_train = train_df[
        "label"
    ]

    X_test = test_df[
        [
            TEXT_COLUMN,
            *NUMERIC_COLUMNS
        ]
    ]

    y_test = test_df[
        "label"
    ]

    # TF-IDF text features

    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_df=0.98
    )

    # Structured numerical features

    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Combine text + structured features

    preprocessor = ColumnTransformer(
        [
            (
                "text",
                tfidf,
                TEXT_COLUMN
            ),
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_COLUMNS
            )
        ]
    )

    model = Pipeline(
        [
            (
                "features",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    C=2.0,
                    random_state=42
                )
            )
        ]
    )

    print(
        "Training hybrid baseline..."
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    test_df[
        "hybrid_baseline_predicted_label"
    ] = predictions

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    print(
        "\n"
        + "=" * 60
    )

    print(
        "HYBRID BASELINE"
    )

    print(
        "=" * 60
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
        "\nClassification Report:"
    )

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "\nConfusion Matrix:"
    )

    labels = sorted(
        y_test.unique()
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    print(
        matrix_df
    )

    test_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"\nSaved predictions to:"
    )

    print(
        OUTPUT_PATH
    )


if __name__ == "__main__":
    main()
