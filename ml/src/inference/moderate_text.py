import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from ml.src.config import (
    BERT_MODEL_NAME,
    BERT_THRESHOLDS,
    BERT_LABELS
)


class ToxicityModel:

    def __init__(self):

        self.device = (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )

        print(f"Using device: {self.device}")
        print("Loading Toxic-BERT...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            BERT_MODEL_NAME
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            BERT_MODEL_NAME
        )

        self.model.to(self.device)
        self.model.eval()

        print("Toxic-BERT loaded successfully.")

    def predict(self, text):

        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(
                **inputs
            )

        probabilities = torch.sigmoid(
            outputs.logits
        )[0]

        scores = {}

        for index, label in self.model.config.id2label.items():

            scores[label] = float(
                probabilities[index].detach().cpu()
            )

        predicted_label = self._apply_thresholds(
            scores
        )

        return {
            "label": predicted_label,
            "scores": scores
        }

    def _apply_thresholds(self, scores):

        candidates = []

        for label in BERT_LABELS:

            score = scores.get(
                label,
                0.0
            )

            threshold = BERT_THRESHOLDS[
                label
            ]

            if score >= threshold:

                candidates.append(
                    (
                        label,
                        score,
                        threshold
                    )
                )

        if not candidates:

            return "clean"

        # Select the label with the strongest
        # score relative to its threshold.
        predicted_label = max(
            candidates,
            key=lambda item: item[1] / item[2]
        )[0]

        return predicted_label