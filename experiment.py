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

# ── Instrumented forward pass ─────────────────────────────────────────────────
# Reproduces TransformerLM.forward() exactly, capturing intermediate tensors.
# Nothing is changed in the model; we only save copies at key points.
@torch.no_grad()
def forward_with_cache(model, tokens):
    """
    Returns (logits, cache) where cache holds:
      'embed'    : initial embedding + positional encoding  (1, T, d_model)
      'resid_l'  : residual stream after block l            (1, T, d_model)
      'attn_l'   : attention delta  in block l              (1, T, d_model)
      'ffn_l'    : FFN delta        in block l              (1, T, d_model)
    """
    _, T = tokens.shape
    mask = model.causal_mask[:, :, :T, :T]

    h = model.pos_enc(model.token_emb(tokens))   # (1, T, d_model)
    cache = {"embed": h.clone()}

    for i, block in enumerate(model.blocks):
        attn_out, _ = block.attn(block.ln1(h), mask)
        h = h + attn_out
        cache[f"attn_{i}"] = attn_out.clone()

        ffn_out = block.ffn(block.ln2(h))
        h = h + ffn_out
        cache[f"ffn_{i}"] = ffn_out.clone()

        cache[f"resid_{i}"] = h.clone()

    logits = model.unembed(model.ln_final(h))     # (1, T, vocab)
    cache["final_resid"] = h.clone()
    return logits, cache

logits, cache = forward_with_cache(model, tokens)
print("  Instrumented forward pass: OK")

# ── Logit Lens ────────────────────────────────────────────────────────────────
# At each layer, apply ln_final + W_U to the intermediate residual stream.
# Use the model's own final LN — this is the standard logit lens approximation.
def logit_lens(resid):
    """resid: (1, T, d_model) → log-probs: (T, vocab)"""
    return F.log_softmax(model.unembed(model.ln_final(resid))[0], dim=-1)

# Collect lens predictions at embed, after each block, and at final output
lens_stages = ["embed"] + [f"after L{l}" for l in range(N_LAYERS)]
lens_logprobs = []
for stage, key in zip(lens_stages, ["embed"] + [f"resid_{l}" for l in range(N_LAYERS)]):
    lens_logprobs.append(logit_lens(cache[key]))   # each: (T, vocab)

# For each position t (0..T-2), extract log-prob of the CORRECT next character
# (the character at position t+1 is what the model should predict at position t)
correct_ids = tokens[0, 1:].tolist()   # (T-1,)  ground-truth next chars
lens_correct = np.zeros((len(lens_stages), T - 1))
for si, lp in enumerate(lens_logprobs):
    for t, cid in enumerate(correct_ids):
        lens_correct[si, t] = lp[t, cid].item()

# ── Direct Logit Attribution ──────────────────────────────────────────────────
# Project each component's delta directly through W_U (bypasses LN).
# W_U shape: (vocab, d_model).  DLA(v) = delta @ W_U[v, :]
W_U = model.unembed.weight.detach()   # (vocab, d_model)

component_names = ["embed"] + [f"attn_{l}" for l in range(N_LAYERS)] \
                             + [f"ffn_{l}"  for l in range(N_LAYERS)]
# Sort in layer order: embed, attn_0, ffn_0, attn_1, ffn_1, ...
component_names = ["embed"]
for l in range(N_LAYERS):
    component_names += [f"attn_{l}", f"ffn_{l}"]

# DLA at each (component, position t) for the correct next token at t
dla_grid = np.zeros((len(component_names), T - 1))
for ci, name in enumerate(component_names):
    delta = cache[name][0]              # (T, d_model)
    dla_logits = delta @ W_U.T          # (T, vocab)
    for t, cid in enumerate(correct_ids):
        dla_grid[ci, t] = dla_logits[t, cid].item()
