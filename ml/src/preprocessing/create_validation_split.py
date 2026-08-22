import pandas as pd

from sklearn.model_selection import train_test_split


INPUT_PATH = "data/processed/toxicity_features.csv"

TRAIN_PATH = "data/processed/train.csv"
VALIDATION_PATH = "data/processed/validation.csv"
TEST_PATH = "data/processed/test.csv"


def main():

    df = pd.read_csv(INPUT_PATH)

    df = df.dropna(
        subset=["clean_text", "label"]
    )

    # 70% train, 15% validation, 15% test
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["label"]
    )

    validation_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=42,
        stratify=temp_df["label"]
    )

    train_df.to_csv(
        TRAIN_PATH,
        index=False
    )

    validation_df.to_csv(
        VALIDATION_PATH,
        index=False
    )

    test_df.to_csv(
        TEST_PATH,
        index=False
    )

    print(
        f"Train set: {len(train_df)} rows"
    )

    print(
        f"Validation set: "
        f"{len(validation_df)} rows"
    )

    print(
        f"Test set: {len(test_df)} rows"
    )

    print(
        "\nTrain distribution:"
    )

    print(
        train_df["label"].value_counts()
    )

    print(
        "\nValidation distribution:"
    )

    print(
        validation_df["label"].value_counts()
    )

    print(
        "\nTest distribution:"
    )

    print(
        test_df["label"].value_counts()
    )


if __name__ == "__main__":
    main()