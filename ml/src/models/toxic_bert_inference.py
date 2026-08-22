import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


MODEL_NAME = "unitary/toxic-bert"

INPUT_FILES = {
    "validation": "data/processed/validation.csv",
    "test": "data/processed/test.csv"
}


OUTPUT_FILES = {
    "validation": (
        "data/processed/"
        "validation_with_bert_predictions.csv"
    ),
    "test": (
        "data/processed/"
        "test_with_bert_predictions.csv"
    )
}


LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]


def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_model(device):

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    return tokenizer, model


def predict_batch(
    texts,
    tokenizer,
    model,
    device,
    batch_size=32
):

    all_probabilities = []

    for start in range(
        0,
        len(texts),
        batch_size
    ):

        batch = texts[
            start:start + batch_size
        ]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = model(
                **inputs
            )

        probabilities = torch.sigmoid(
            outputs.logits
        )

        all_probabilities.append(
            probabilities.cpu()
        )

        processed = min(
            start + batch_size,
            len(texts)
        )

        print(
            f"Processed "
            f"{processed}/{len(texts)}"
        )

    return torch.cat(
        all_probabilities,
        dim=0
    )


def process_dataset(
    name,
    tokenizer,
    model,
    device
):

    input_path = INPUT_FILES[name]
    output_path = OUTPUT_FILES[name]

    df = pd.read_csv(
        input_path
    )

    print(
        f"\nRunning BERT inference on "
        f"{len(df)} {name} samples"
    )

    texts = df[
        "clean_text"
    ].fillna("").tolist()

    probabilities = predict_batch(
        texts,
        tokenizer,
        model,
        device
    )

    id2label = model.config.id2label

    for index, label in id2label.items():

        df[
            f"bert_{label}"
        ] = probabilities[
            :, index
        ].numpy()

    # Initial raw BERT prediction.
    #
    # This is NOT the final decision layer.
    # It is useful for analysis.

    df[
        "bert_raw_predicted_label"
    ] = probabilities.argmax(
        dim=1
    ).numpy()

    df[
        "bert_raw_predicted_label"
    ] = df[
        "bert_raw_predicted_label"
    ].map(
        {
            index: label
            for index, label
            in id2label.items()
        }
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved predictions to "
        f"{output_path}"
    )


def main():

    device = get_device()

    print(
        f"Using device: {device}"
    )

    tokenizer, model = load_model(
        device
    )

    process_dataset(
        "validation",
        tokenizer,
        model,
        device
    )

    process_dataset(
        "test",
        tokenizer,
        model,
        device
    )


if __name__ == "__main__":
    main()