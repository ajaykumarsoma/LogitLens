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

# ── Plot 1: Logit Lens Heatmap ────────────────────────────────────────────────
# Rows = lens stages (embed → L0 → L1 → L2 → L3)
# Columns = token positions 0..T-2
# Color = log-probability of correct next character (warmer = more confident)
x_labels = [repr(c)[1:-1] for c in chars[:-1]]   # escape special chars neatly

fig, ax = plt.subplots(figsize=(16, 4))
im = ax.imshow(lens_correct, aspect="auto", cmap="Blues",
               vmin=np.percentile(lens_correct, 5), vmax=0.0, origin="upper")
plt.colorbar(im, ax=ax, label="log P(correct next char)   [0 = certain, more negative = uncertain]")
ax.set_xticks(range(T - 1))
ax.set_xticklabels(x_labels, fontsize=7, rotation=45, ha="right")
ax.set_yticks(range(len(lens_stages)))
ax.set_yticklabels(lens_stages, fontsize=9)
ax.set_xlabel("Current token (model predicts the NEXT character)", fontsize=11)
ax.set_ylabel("Layer at which prediction is read", fontsize=11)
ax.set_title(
    f"Logit Lens — MinimalTransformer on Shakespeare\n"
    f"Snippet: {repr(SNIPPET[:20])}...   "
    f"Color = log P(correct next char) after each layer\n"
    "(darker blue = higher confidence in the correct character)",
    fontsize=11,
)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "logit_lens.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"\nSaved → {p1}")

# ── Plot 2: DLA Heatmap ───────────────────────────────────────────────────────
# Rows = components (embed, attn_0, ffn_0, …, attn_3, ffn_3)
# Columns = token positions
# Color = contribution of that component to the correct next char's logit
# (blue = pushes toward correct prediction; red = pushes away)
fig, ax = plt.subplots(figsize=(16, 5))
vabs = np.percentile(np.abs(dla_grid), 95)
im = ax.imshow(dla_grid, aspect="auto", cmap="RdBu",
               vmin=-vabs, vmax=vabs, origin="upper")
plt.colorbar(im, ax=ax, label="DLA contribution to correct-next-char logit  "
                               "(blue = pushes toward correct, red = pushes away)")
ax.set_xticks(range(T - 1))
ax.set_xticklabels(x_labels, fontsize=7, rotation=45, ha="right")
ax.set_yticks(range(len(component_names)))
ax.set_yticklabels(component_names, fontsize=9)
ax.set_xlabel("Current token position", fontsize=11)
ax.set_ylabel("Model component", fontsize=11)
ax.set_title(
    "Direct Logit Attribution (DLA) — MinimalTransformer\n"
    "DLA(component, t) = Δ_component[t] @ W_U[correct_next_char]  "
    "(linear approx; bypasses LayerNorm — see README)\n"
    "Blue = component pushes toward the correct prediction  |  "
    "Red = pushes against it",
    fontsize=11,
)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "dla_heatmap.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p2}")

# ── Plot 3: Prediction Evolution at interesting positions ─────────────────────
# For 4 selected positions, show how the top-3 predicted characters change
# across layers. Positions chosen for variety:
#   - after 'F' (pos 0): expect 'i', 'r', 'a' in early layers
#   - after ':' (pos 14): expect newline '\n'
#   - after '\n' (pos 15): expect 'B'
#   - after ' ' (pos 23): expect common word-start chars
interesting = [0, 14, 15, 23]
top_k = 3

fig, axes = plt.subplots(1, len(interesting), figsize=(14, 5), sharey=False)
stage_labels = ["embed", "L0", "L1", "L2", "L3"]

for ax, pos in zip(axes, interesting):
    ctx_char = repr(chars[pos])[1:-1]
    true_next = repr(chars[pos + 1])[1:-1] if pos + 1 < T else "?"

    # Collect top-k predictions at this position across layers
    topk_by_stage = []
    for si, lp in enumerate(lens_logprobs):
        probs = lp[pos].exp()          # (vocab,)
        top_idx = probs.topk(top_k).indices.tolist()
        top_chars = [repr(tok.itos[i])[1:-1] for i in top_idx]
        top_probs = [probs[i].item()    for i in top_idx]
        topk_by_stage.append(list(zip(top_chars, top_probs)))

    # Plot as grouped bars (one group per layer stage)
    colors_k = ["#2563eb", "#f59e0b", "#10b981"]
    n_stages  = len(stage_labels)
    x = np.arange(n_stages)
    width = 0.22
    for ki in range(top_k):
        probs_ki = [topk_by_stage[si][ki][1] for si in range(n_stages)]
        ax.bar(x + ki * width, probs_ki, width,
               label=f"Rank {ki+1}", color=colors_k[ki], alpha=0.85)

    # Annotate with character labels
    for si in range(n_stages):
        for ki in range(top_k):
            ch, pr = topk_by_stage[si][ki]
            ax.text(si + ki * width, pr + 0.01, ch,
                    ha="center", va="bottom", fontsize=7, rotation=45)

    ax.set_xticks(x + width)
    ax.set_xticklabels(stage_labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"After '{ctx_char}' (pos {pos})\nCorrect next: '{true_next}'",
                 fontsize=10)
    ax.set_ylabel("P(char)" if pos == interesting[0] else "", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle(
    "Prediction Evolution Across Layers — Top-3 predicted chars at each stage\n"
    "(embed only → after L0 → L1 → L2 → L3)",
    fontsize=12,
)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "prediction_evolution.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"Saved → {p3}")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)

# Which component has the largest average DLA toward correct predictions?
avg_dla = dla_grid.mean(axis=1)
ranked  = sorted(zip(avg_dla, component_names), reverse=True)
print("\nComponents ranked by mean DLA contribution to correct next char:")
for score, name in ranked:
    bar = "█" * int(abs(score) * 8) if score > 0 else "▒" * int(abs(score) * 8)
    sign = "+" if score > 0 else ""
    print(f"  {name:10s}  {sign}{score:+.3f}  {bar}")

# Logit lens: at which layer does the model first become confident (logP > -1)?
print("\nLayer at which log P(correct) first exceeds -1.0 (confident), per position:")
for t, cid in list(enumerate(correct_ids))[:15]:
    for si in range(len(lens_stages)):
        if lens_correct[si, t] > -1.0:
            print(f"  pos={t} '{chars[t]}→{tok.itos[cid]}'  first confident at: {lens_stages[si]}")
            break
    else:
        print(f"  pos={t} '{chars[t]}→{tok.itos[cid]}'  never confident (max logP={lens_correct[:, t].max():.2f})")

print(f"\nPlots saved to {PLOTS_DIR}/")
print("  1. logit_lens.png         — P(correct next char) at each layer × position")
print("  2. dla_heatmap.png        — which component drives each character prediction")
print("  3. prediction_evolution.png — how top-3 predictions change across layers")
