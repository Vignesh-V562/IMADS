import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel, AutoConfig
from torchcrf import CRF

import nltk
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

# ============================================================================
#  CONFIGURATION
# ============================================================================
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "./imads_model"))
# Fallback to check parent directory if "./imads_model" doesn't exist
if not MODEL_DIR.exists():
    MODEL_DIR = Path(".")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load saved config
config_path = MODEL_DIR / "config.json"
if config_path.exists():
    with open(config_path) as f:
        cfg = json.load(f)
else:
    cfg = {
        "model_name": "microsoft/deberta-v3-base",
        "num_labels": 3,
        "max_seq_len": 512,
        "freeze_layers": 0,
        "id2label": {"0": "O", "1": "B-AI", "2": "I-AI"},
        "label2id": {"O": 0, "B-AI": 1, "I-AI": 2},
    }

# Normalise id2label keys to int
ID2LABEL = {int(k): v for k, v in cfg["id2label"].items()}
LABEL2ID = cfg["label2id"]
NUM_LABELS = cfg["num_labels"]
MAX_SEQ_LEN = cfg["max_seq_len"]
MODEL_NAME = cfg["model_name"]
IG_STEPS = 50

# ============================================================================
#  MODEL ARCHITECTURE
# ============================================================================
class DeBERTaCRFModel(nn.Module):
    def __init__(self, model_name, num_labels=3, freeze_layers=0, dropout=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.config = AutoConfig.from_pretrained(model_name)
        self.deberta = AutoModel.from_pretrained(model_name, config=self.config)
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        emissions = self.classifier(sequence_output)
        result = {"emissions": emissions}

        if labels is not None:
            crf_mask = (labels != -100).to(torch.bool)
            safe_labels = labels.clone()
            safe_labels[~crf_mask] = 0
            crf_ll = self.crf(emissions, safe_labels, mask=crf_mask, reduction="mean")
            result["crf_loss"] = -crf_ll
        else:
            crf_mask = attention_mask.to(torch.bool)
            decoded = self.crf.decode(emissions, mask=crf_mask)
            max_len = emissions.size(1)
            padded = [seq + [0] * (max_len - len(seq)) for seq in decoded]
            result["predictions"] = torch.tensor(padded, device=emissions.device)
        return result

    def get_emissions(self, input_ids, attention_mask):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(outputs.last_hidden_state))

# ============================================================================
#  LOAD MODEL & TOKENIZER
# ============================================================================
print(f"⏳ Loading model from {MODEL_DIR} on {DEVICE} …")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_DIR / "tokenizer") if (MODEL_DIR / "tokenizer").exists() else MODEL_NAME,
    use_fast=True,
    model_max_length=MAX_SEQ_LEN,
)

model = DeBERTaCRFModel(MODEL_NAME, NUM_LABELS, freeze_layers=0)

# Check different weight locations
weights_path = MODEL_DIR / "model_weights.pt"
best_ckpt_path = MODEL_DIR / "best_model.pt"
root_weights_path = Path("model_weights.pt")
root_best_ckpt_path = Path("best_model.pt")

loaded = False
for path in [weights_path, best_ckpt_path, root_weights_path, root_best_ckpt_path]:
    if path.exists():
        print(f"Checking {path}...")
        try:
            state = torch.load(path, map_location=DEVICE)
            if "model_state_dict" in state:
                # Strip multi-GPU module prefix if present
                clean_state = {}
                for k, v in state["model_state_dict"].items():
                    name = k.replace("module.", "") if k.startswith("module.") else k
                    clean_state[name] = v
                model.load_state_dict(clean_state)
            else:
                model.load_state_dict(state)
            print(f"✅ Loaded weights from {path}")
            loaded = True
            break
        except Exception as e:
            print(f"Failed loading {path}: {e}")

if not loaded:
    print("⚠️ No weights found — running with pre-trained DeBERTa (untrained head).")

model = model.to(DEVICE).eval()

# ============================================================================
#  XAI — INTEGRATED GRADIENTS SETUP
# ============================================================================
XAI_AVAILABLE = False
try:
    from captum.attr import LayerIntegratedGradients

    class EmissionWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            emissions = self.model.get_emissions(input_ids, attention_mask)
            probs = F.softmax(emissions, dim=-1)
            ai_prob = (probs[:, :, 1] + probs[:, :, 2]) * attention_mask.float()
            return ai_prob.sum(dim=1)

    emission_wrapper = EmissionWrapper(model).to(DEVICE).eval()
    lig = LayerIntegratedGradients(
        emission_wrapper, model.deberta.embeddings.word_embeddings
    )
    XAI_AVAILABLE = True
    print("✅ Captum Integrated Gradients ready.")
except ImportError:
    print("⚠️ Captum not installed — XAI explanations disabled.")

# ============================================================================
#  FASTAPI APP
# ============================================================================
app = FastAPI(title="IMADS XAI API")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeRequest(BaseModel):
    text: str
    show_explanation: bool = False

@app.post("/api/detect")
def analyze(request: AnalyzeRequest):
    if not request.text or len(request.text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Text must be at least 10 characters.")

    # Get standard predictions
    enc = tokenizer(request.text, max_length=MAX_SEQ_LEN, truncation=True,
                    padding="max_length", return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attn_mask = enc["attention_mask"].to(DEVICE)

    with torch.no_grad():
        out = model(input_ids, attn_mask, labels=None)
    preds = out["predictions"][0].cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    real_len = int(attn_mask.sum().item())

    # Build predictions array matching frontend expected formats
    predictions = []
    for idx in range(real_len):
        tok = tokens[idx]
        if tok in (tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token):
            continue
        
        # Calculate character offsets in the original text (fallback logic)
        # Note: Huggingface fast tokenizer has offset_mapping which is much better
        # Let's use offsets if possible
        pass

    # Quick way using offset mapping from tokenizer
    offsets = tokenizer(request.text, max_length=MAX_SEQ_LEN, truncation=True,
                        padding="max_length", return_offsets_mapping=True)["offset_mapping"]

    predictions = []
    for idx in range(real_len):
        tok = tokens[idx]
        if tok in (tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token):
            continue
        start, end = offsets[idx]
        label = ID2LABEL.get(preds[idx], "O")
        predictions.append({
            "entity": label,
            "score": 0.99,  # placeholder since CRF gives binary tags
            "index": idx,
            "word": tok,
            "start": start,
            "end": end
        })

    result = {"predictions": predictions}

    # Add explanations if requested
    if request.show_explanation:
        if not XAI_AVAILABLE:
            result["explanation_error"] = "Captum is not installed on the backend server."
        else:
            try:
                baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
                attributions = lig.attribute(
                    inputs=input_ids,
                    baselines=baseline_ids,
                    additional_forward_args=(attn_mask,),
                    n_steps=IG_STEPS,
                    return_convergence_delta=False,
                )
                attr_scores = attributions.sum(dim=-1).squeeze(0)
                norm = attr_scores.norm(p=2)
                if norm > 0:
                    attr_scores = attr_scores / norm

                explanations = []
                for idx in range(real_len):
                    tok = tokens[idx]
                    if tok in (tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token):
                        continue
                    start, end = offsets[idx]
                    explanations.append({
                        "token": tok,
                        "attribution": attr_scores[idx].item(),
                        "prediction": ID2LABEL.get(preds[idx], "O"),
                        "start": start,
                        "end": end
                    })
                result["explanations"] = explanations
            except Exception as e:
                result["explanation_error"] = f"Failed computing Integrated Gradients: {str(e)}"

    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
