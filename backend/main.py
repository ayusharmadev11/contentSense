from fastapi import FastAPI
from pydantic import BaseModel

from ml.src.inference.moderate_text import ToxicityModel


app = FastAPI(
    title="ContentSense Moderation API",
    version="1.0.0"
)


model = ToxicityModel()


class ModerationRequest(BaseModel):

    text: str


@app.get("/")
def root():

    return {
        "service": "ContentSense",
        "status": "running",
        "model": "unitary/toxic-bert",
        "decision_layer": "frozen_thresholds"
    }


@app.post("/moderate")
def moderate(
    request: ModerationRequest
):

    result = model.predict(
        request.text
    )

    return {
        "text": request.text,
        "label": result["label"],
        "scores": result["scores"]
    }