"""
IMADS — HuggingFace Spaces Gradio App
======================================
Standalone deployment app for the Interpretable Mixed-Authorship Detection System.
Loads trained DeBERTa-v3-base + CRF model and provides:
  - Document-level AI percentage
  - Sentence-level breakdown
  - Optional Integrated Gradients XAI heatmap

Deploy on HuggingFace Spaces:
  1. Create a new Gradio Space
  2. Upload this file as app.py
  3. Upload requirements.txt
  4. Upload your trained model files (model_weights.pt, config.json, tokenizer/)
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gradio as gr
from transformers import AutoTokenizer, AutoModel, AutoConfig
from torchcrf import CRF

import nltk
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import sent_tokenize

# ============================================================================
#  CONFIGURATION
# ============================================================================
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "./imads_model"))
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
#  MODEL ARCHITECTURE (must match training)
# ============================================================================

class DeBERTaCRFModel(nn.Module):
    """DeBERTa-v3-base + CRF — mirrors the training architecture exactly."""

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
weights_path = MODEL_DIR / "model_weights.pt"
if weights_path.exists():
    state = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state)
    print("✅ Loaded trained weights.")
else:
    # Try best_model.pt (checkpoint format)
    ckpt_path = MODEL_DIR / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state_dict"])
        print("✅ Loaded from checkpoint.")
    else:
        print("⚠️  No weights found — running with pre-trained DeBERTa (untrained head).")

model = model.to(DEVICE).eval()
print(f"✅ Model ready on {DEVICE}")

# ============================================================================
#  XAI — INTEGRATED GRADIENTS SETUP
# ============================================================================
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
    XAI_AVAILABLE = False
    print("⚠️  Captum not installed — XAI explanations disabled.")


def compute_ig(text: str):
    """Compute token-level IG attributions."""
    if not XAI_AVAILABLE:
        return None

    enc = tokenizer(text, max_length=MAX_SEQ_LEN, truncation=True,
                    padding="max_length", return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attn_mask = enc["attention_mask"].to(DEVICE)
    baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)

    attributions = lig.attribute(
        inputs=input_ids, baselines=baseline_ids,
        additional_forward_args=(attn_mask,),
        n_steps=IG_STEPS, return_convergence_delta=False,
    )
    attr_scores = attributions.sum(dim=-1).squeeze(0)
    norm = attr_scores.norm(p=2)
    if norm > 0:
        attr_scores = attr_scores / norm

    with torch.no_grad():
        out = model(input_ids, attn_mask, labels=None)
        preds = out["predictions"][0]

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    real_len = int(attn_mask.sum().item())

    results = []
    for idx in range(real_len):
        tok = tokens[idx]
        if tok in (tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token):
            continue
        results.append({
            "token": tok,
            "attribution": attr_scores[idx].item(),
            "prediction": ID2LABEL.get(preds[idx].item(), "O"),
        })
    return results


def render_heatmap(results):
    """Render HTML heatmap from IG results."""
    if results is None:
        return "<p style='color:#888;'>XAI not available.</p>"

    parts = [
        "<div style='font-family:monospace;line-height:2.2;padding:12px;"
        "background:#1a1a2e;border-radius:10px;'>"
    ]
    for r in results:
        attr = r["attribution"]
        pred = r["prediction"]
        tok = r["token"].replace("▁", " ").replace("Ġ", " ").replace("##", "")

        if attr > 0:
            bg = f"rgba(233,69,96,{min(abs(attr)*5, 1.0):.2f})"
        else:
            bg = f"rgba(46,204,113,{min(abs(attr)*5, 1.0):.2f})"

        border = "2px solid #e94560" if pred != "O" else "none"
        parts.append(
            f"<span style='background:{bg};padding:2px 5px;margin:1px;"
            f"border-radius:4px;border:{border};color:#fff;'>{tok}</span>"
        )

    parts.append("</div>")
    parts.append(
        "<div style='font-size:12px;color:#888;margin-top:6px;'>"
        "🟥 Red = drives AI prediction &nbsp; "
        "🟩 Green = drives Human prediction &nbsp; "
        "🔴 Red border = predicted AI token</div>"
    )
    return "".join(parts)


# ============================================================================
#  INFERENCE
# ============================================================================

def predict(text: str, show_explanation: bool = False) -> Tuple[str, str, str]:
    """Main prediction function for Gradio."""
    if not text or len(text.strip()) < 10:
        return "⚠️ Please enter at least 10 characters.", "", ""

    sentences = sent_tokenize(text)
    all_token_preds = []
    sentence_results = []

    for sent in sentences:
        enc = tokenizer(sent, max_length=MAX_SEQ_LEN, truncation=True,
                        padding="max_length", return_tensors="pt")
        ids = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)

        with torch.no_grad():
            out = model(ids, mask, labels=None)
        preds = out["predictions"][0].cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids[0].cpu().tolist())
        real_len = int(mask.sum().item())

        ai_count = total_count = 0
        for idx in range(real_len):
            tok = tokens[idx]
            if tok in (tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token):
                continue
            label = ID2LABEL.get(preds[idx], "O")
            all_token_preds.append(label)
            total_count += 1
            if label != "O":
                ai_count += 1

        pct = (ai_count / max(total_count, 1)) * 100
        sentence_results.append({"text": sent, "ai_pct": round(pct, 1), "is_ai": pct > 50})

    total_ai = sum(1 for l in all_token_preds if l != "O")
    overall_pct = round((total_ai / max(len(all_token_preds), 1)) * 100, 1)

    # Sentence breakdown markdown
    md = f"## 📊 Overall AI Score: **{overall_pct}%**\n\n"
    md += "| # | Verdict | AI % | Sentence |\n|---|---------|------|----------|\n"
    for i, s in enumerate(sentence_results, 1):
        icon = "🔴 AI" if s["is_ai"] else "✅ Human"
        preview = s["text"][:120] + ("…" if len(s["text"]) > 120 else "")
        md += f"| {i} | {icon} | {s['ai_pct']}% | {preview} |\n"

    # XAI heatmap
    if show_explanation and XAI_AVAILABLE:
        ig = compute_ig(text)
        heatmap = render_heatmap(ig)
    else:
        heatmap = (
            "<p style='color:#888;'>ℹ️ Enable <b>Show Explanation</b> "
            "to see token-level attributions.</p>"
        )

    return md, heatmap, f"{overall_pct}%"


# ============================================================================
#  GRADIO UI
# ============================================================================

with gr.Blocks(
    title="IMADS — AI Text Detector",
    theme=gr.themes.Soft(primary_hue="red", secondary_hue="green"),
    css="""
    .gradio-container { max-width: 960px !important; }
    .score-box textarea { font-size: 28px !important; text-align: center !important;
                          font-weight: bold !important; }
    """,
) as demo:
    gr.Markdown(
        "# 🧠 IMADS — Interpretable Mixed-Authorship Detection\n"
        "*Detect AI-generated text with sentence-level precision and "
        "token-level XAI explanations.*\n\n"
        "---"
    )

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="📝 Paste your text",
                placeholder="Enter text to analyse for AI content …",
                lines=12,
            )
            with gr.Row():
                show_xai = gr.Checkbox(
                    label="🔍 Show Explanation (Integrated Gradients)",
                    value=False,
                    info="Adds ~2-3 seconds for token-level attribution heatmap",
                )
                submit_btn = gr.Button("🚀 Analyse", variant="primary", size="lg")

        with gr.Column(scale=1):
            score_box = gr.Textbox(
                label="🎯 AI Score", interactive=False, elem_classes=["score-box"],
            )

    sentence_out = gr.Markdown(label="📋 Sentence Breakdown")
    xai_out = gr.HTML(label="🔥 XAI Heatmap")

    submit_btn.click(
        fn=predict,
        inputs=[text_input, show_xai],
        outputs=[sentence_out, xai_out, score_box],
    )

    gr.Examples(
        examples=[
            [
                "I went to the store yesterday and got milk for the cat. "
                "Furthermore, it is important to note that the implications of this "
                "decision extend far beyond the immediate context, encompassing a "
                "wide range of socioeconomic factors that merit careful consideration. "
                "My dog hates thunderstorms lol.",
                True,
            ],
            [
                "The experimental results demonstrate a statistically significant "
                "correlation between variables. In conclusion, these findings have "
                "important implications for future research directions.",
                False,
            ],
        ],
        inputs=[text_input, show_xai],
    )

    gr.Markdown(
        "---\n"
        "*Built with DeBERTa-v3-base + CRF • XAI via Captum Integrated Gradients • "
        "Trained on LLMTrace dataset*"
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
