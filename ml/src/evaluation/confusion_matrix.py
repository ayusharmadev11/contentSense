import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix


INPUT_PATH = "data/processed/bert_evaluation_results.csv"


LABELS = [
    "clean",
    "severe_toxic",
    "threat",
    "toxic",
    "obscene",
    "insult",
    "identity_hate"
]


def main():
    df = pd.read_csv(INPUT_PATH)

    y_true = df["label"]
    y_pred = df["bert_predicted_label"]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=LABELS
    )

    display.plot(
        xticks_rotation=45
    )

    plt.title("Toxic-BERT Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        "ml/artifacts/bert_confusion_matrix.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()

    