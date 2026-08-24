from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ml.src.inference.moderate_text import ToxicityModel


app = FastAPI(
    title="ContentSense Moderation API"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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