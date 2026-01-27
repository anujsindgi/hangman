from fastapi import FastAPI
from pydantic import BaseModel
import torch
import json

from models import build_model
from inference import encode_masked_word, predict_topk

app = FastAPI(title="Hangman AI API")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ---------- Load artifacts ----------
input_space = '_abcdefghijklmnopqrstuvwxyz'
input_dict = {l:n+1 for n,l in enumerate(input_space)}

# create reverse mapping for decoding letters
id_to_char = {v: k for k, v in input_dict.items()}

ckpt = torch.load("artifacts/hangman_ckpt.pt", map_location=device)

input_vocab_size = ckpt["config"]["input_vocab_size"]
output_vocab_size = ckpt["config"]["output_vocab_size"]

model = build_model(
    model_name=ckpt["model_name"],
    input_vocab_size=input_vocab_size,
    output_vocab_size=output_vocab_size,
    embed_dim=ckpt["config"]["embed_dim"],
    hidden_dim=ckpt["config"]["hidden_dim"],
    num_layers=ckpt["config"]["num_layers"],
    dropout=ckpt["config"]["dropout"],
).to(device)

model.load_state_dict(ckpt["model_state"])
model.eval()

# ---------- Request schema ----------
class PredictRequest(BaseModel):
    masked_word: str
    top_k: int = 5
    banned_letters: list[str] = []


@app.get("/health")
def health():
    return {"status": "ok", "device": str(device), "model": ckpt["model_name"]}


@app.post("/predict")
def predict(req: PredictRequest):
    x = encode_masked_word(req.masked_word, input_dict, maxlen=28).to(device)

    # Convert banned letters to input_dict IDs
    banned_ids = None
    if req.banned_letters:
        banned_ids = {input_dict.get(letter, 0) for letter in req.banned_letters if letter in input_dict}

    # Get top-k predictions
    topk_idx = predict_topk(model, x, k=req.top_k, banned_ids=banned_ids)
    
    # Convert indices to letters
    letters = [chr(ord("a") + i) for i in topk_idx]

    return {
        "masked_word": req.masked_word,
        "top_k": req.top_k,
        "guesses": letters
    }