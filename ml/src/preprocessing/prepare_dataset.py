import pandas as pd


LABEL_PRIORITY = [
    "severe_toxic",
    "threat",
    "toxic",
    "obscene",
    "insult",
    "identity_hate",
]


TARGET_COUNTS = {
    "clean": 1500,
    "toxic": 1000,
    "severe_toxic": 500,
    "obscene": 500,
    "threat": 500,
    "insult": 500,
    "identity_hate": 500,
}


def assign_priority_label(row):

    for label in LABEL_PRIORITY:

        if row[label] == 1:
            return label

    return "clean"


def prepare_dataset(
    input_path,
    output_path,
    random_state=42
):

    df = pd.read_csv(input_path)

    # Convert the original Jigsaw multi-label
    # problem into our single-label problem.
    df["label"] = df.apply(
        assign_priority_label,
        axis=1
    )

    selected_parts = []

    for label, target_count in TARGET_COUNTS.items():

        label_df = df[
            df["label"] == label
        ]

        sample_count = min(
            target_count,
            len(label_df)
        )

        if sample_count == 0:
            continue

        sampled = label_df.sample(
            n=sample_count,
            random_state=random_state
        )

        selected_parts.append(
            sampled
        )

    result = pd.concat(
        selected_parts,
        ignore_index=True
    )

    # Shuffle the final dataset.
    result = result.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    # Keep only required columns.
    result = result[
        [
            "id",
            "comment_text",
            "label"
        ]
    ]

    result.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved {len(result)} rows to "
        f"{output_path}"
    )

    print("\nClass distribution:")
    print(
        result["label"].value_counts()
    )


if __name__ == "__main__":

    prepare_dataset(
        input_path="data/raw/train.csv",
        output_path="data/processed/toxicity.csv"
    )