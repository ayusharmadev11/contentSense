import pandas as pd

from sklearn.model_selection import train_test_split


INPUT_PATH = "data/processed/toxicity_features.csv"

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"


def main():

    df = pd.read_csv(INPUT_PATH)

    df = df.dropna(
        subset=[
            "clean_text",
            "label"
        ]
    )

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=42,
        stratify=df["label"]
    )

    train_df.to_csv(
        TRAIN_PATH,
        index=False
    )

    test_df.to_csv(
        TEST_PATH,
        index=False
    )

    print(f"Train set: {len(train_df)} rows")
    print(f"Test set: {len(test_df)} rows")

    print("\nTrain distribution:")
    print(
        train_df["label"].value_counts()
    )

    print("\nTest distribution:")
    print(
        test_df["label"].value_counts()
    )


if __name__ == "__main__":
    main()