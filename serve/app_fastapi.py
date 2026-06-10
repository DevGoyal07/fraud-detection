"""
Production REST server for real-time fraud scoring (FastAPI).

NOTE: FastAPI/uvicorn are intentionally NOT required by the core pipeline so the project
runs in a bare environment. Install the extras and run this for the production-style API:

    pip install fastapi uvicorn
    uvicorn serve.app_fastapi:app --host 0.0.0.0 --port 8000

POST /score  with a transaction JSON body returns probability + decision + reason codes.
"""
from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
from serve.score import Scorer

app = FastAPI(title="Fraud Scoring API")
scorer = Scorer()


class Transaction(BaseModel):
    card_id: int
    timestamp: str
    amount: float
    merchant_category: str
    device_type: str
    country: str


@app.get("/health")
def health():
    return {"status": "ok", "threshold": scorer.threshold}


@app.post("/score")
def score(txn: Transaction):
    return scorer.score(txn.model_dump())
