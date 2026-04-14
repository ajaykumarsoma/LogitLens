"""
Logit Lens + Direct Logit Attribution on MinimalTransformer
============================================================
Two complementary techniques for reading the residual stream of a trained
character-level Transformer (MinimalTransformer, trained on Tiny Shakespeare).

Technique 1 — Logit Lens  (Nostalgebraist 2020)
-------------------------------------------------
At each layer l, take the residual stream h_l and apply the model's own
final LayerNorm + unembedding matrix to get a probability distribution:

    logits_l = W_U  @  ln_final(h_l)      shape: (T, vocab_size)

This answers: "If the model stopped processing after layer l, what would it
predict for each position?"  Watching how probabilities shift across layers
reveals when and where the model "figures out" the correct next character.

Technique 2 — Direct Logit Attribution  (Elhage et al. 2021)
--------------------------------------------------------------
The residual stream is a sum of component deltas:

    h_final = h_embed + Σ_l (Δattn_l + Δffn_l)

Each component's contribution to the logit for token v is approximated by
projecting its delta through the unembedding matrix W_U directly:

    DLA_component(v) ≈ Δ_component @ W_U[v, :]

This is a linear approximation that bypasses LayerNorm (which is non-linear).
The approximation is reasonable when the residual stream is well-normalised
and the LayerNorm scale factors are close to 1.0. See Limitations in README.

Model: MinimalTransformer — 4 layers, 4 heads, d_model=128, vocab_size=65
       Character-level, trained on Tiny Shakespeare, val_loss ≈ 1.447
Hardware: CPU. Runtime < 2 seconds.
"""

import os, sys
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from einops import rearrange

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_PATH = os.path.join(ROOT, "checkpoints", "best_model.pt")
TEXT_PATH = os.path.join(ROOT, "data", "shakespeare.txt")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "MinimalTransformer"))

from model import TransformerLM          # noqa: E402
from data  import CharTokenizer          # noqa: E402

# ── Load model and tokenizer ──────────────────────────────────────────────────
print("=" * 60)
print("Logit Lens + Direct Logit Attribution")
print("MinimalTransformer on Tiny Shakespeare")
print("=" * 60)

ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
cfg  = ckpt["config"]
cfg.device = "cpu"
model = TransformerLM(cfg)
model.load_state_dict(ckpt["model_state"])
model.eval()
N_LAYERS = cfg.n_layers    # 4
VOCAB    = cfg.vocab_size  # 65

text = open(TEXT_PATH).read()
tok  = CharTokenizer(text)
print(f"  val_loss={ckpt['val_loss']:.3f}  |  {N_LAYERS} layers  "
      f"|  d_model={cfg.d_model}  |  vocab={VOCAB} chars")

# ── Snippet to analyse ────────────────────────────────────────────────────────
# A 40-char window from the opening of the training text.
# Short enough for clear visualisation; long enough to show layer dynamics.
SNIPPET = "First Citizen:\nBefore we proceed any fu"
assert all(c in tok.stoi for c in SNIPPET), "Unknown char in snippet"
tokens = torch.tensor([tok.encode(SNIPPET)], dtype=torch.long)  # (1, T)
T      = tokens.shape[1]
chars  = list(SNIPPET)                       # for x-axis labels
print(f"\nSnippet ({T} chars): {repr(SNIPPET)}")
