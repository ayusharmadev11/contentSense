import pandas as pd

from ml.src.preprocessing.text_cleaner import clean_text
from ml.src.preprocessing.feature_extractor import extract_features


INPUT_PATH = "data/processed/toxicity.csv"
OUTPUT_PATH = "data/processed/toxicity_features.csv"


def main():

    df = pd.read_csv(INPUT_PATH)

    df["clean_text"] = df["comment_text"].apply(
        clean_text
    )

    feature_data = df["comment_text"].apply(
        extract_features
    )

    features_df = pd.DataFrame(
        feature_data.tolist()
    )

    df = pd.concat(
        [
            df[
                [
                    "id",
                    "comment_text",
                    "clean_text",
                    "label"
                ]
            ],
            features_df
        ],
        axis=1
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        f"Saved {len(df)} rows to "
        f"{OUTPUT_PATH}"
    )

    print("\nClass distribution:")
    print(
        df["label"].value_counts()
    )

    print("\nColumns:")
    print(
        df.columns.tolist()
    )


if __name__ == "__main__":
    main()