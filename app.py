import json
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints
from tokenizers import Tokenizer

model_folder = Path(__file__).resolve().parent / "models"

tokenizer = Tokenizer.from_file(str(model_folder / "tokenizer.json"))

config = json.loads((model_folder / "config.json").read_text(encoding="utf-8"))
labels = config["id2label"]

options = ort.SessionOptions()
options.intra_op_num_threads = 1
session = ort.InferenceSession(
    str(model_folder / "model.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
)
input_names = [item.name for item in session.get_inputs()]

app = FastAPI(title="Sentiment Analysis API")


class PredictionRequest(BaseModel):
    text: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=2000),
    ]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    encoded = tokenizer.encode(request.text)
    inputs = {
        "input_ids": np.asarray([encoded.ids], dtype=np.int64),
        "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
        "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
    }

    if len(encoded.ids) > 128:
        for name, values in inputs.items():
            inputs[name] = np.concatenate((values[:, :127], values[:, -1:]), axis=1)

    logits = session.run(None, {name: inputs[name] for name in input_names})[0][0]
    weights = np.exp(logits - np.max(logits))
    probabilities = weights / weights.sum()
    best_match = int(np.argmax(probabilities))

    return {
        "sentiment": labels[str(best_match)].lower(),
        "confidence": round(float(probabilities[best_match]), 4),
    }


