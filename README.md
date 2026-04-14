# Logit Lens + Direct Logit Attribution on MinimalTransformer

Mechanistic interpretability experiment: **reading the residual stream of a trained character-level Transformer at every layer** using two complementary techniques — the Logit Lens and Direct Logit Attribution.

Unlike the other projects in this portfolio that analyse GPT-2, this experiment turns the lens on our own trained model: [MinimalTransformer](https://github.com/ajaykumarsoma/MinimalTransformer) — a 4-layer, 128-dimensional, character-level Transformer trained on Tiny Shakespeare.

> *"The residual stream is the central object of the transformer. Every component reads from it and writes to it — and that makes it decomposable."*
> — Elhage et al. (2021), A Mathematical Framework for Transformer Circuits

---

## Techniques

### 1. Logit Lens (Nostalgebraist 2020)

At each layer `l`, take the intermediate residual stream `h_l` and apply the model's own final LayerNorm + unembedding matrix `W_U`:

```
logits_l = W_U @ ln_final(h_l)      shape: (T, vocab_size)
```

This asks: *"If the model stopped after layer `l`, what character would it predict?"* Watching the answer evolve across layers reveals *when* the model "figures out" the correct next character.

### 2. Direct Logit Attribution — DLA (Elhage et al. 2021)

The residual stream is a sum of component deltas:

```
h_final = h_embed + Δattn_0 + Δffn_0 + Δattn_1 + Δffn_1 + Δattn_2 + Δffn_2 + Δattn_3 + Δffn_3
```

Each component's contribution to the logit for the correct next character is approximated by projecting its delta directly through `W_U`:

```
DLA(component, t) ≈ Δ_component[t] @ W_U[correct_char]
```

This is a **linear approximation** that bypasses LayerNorm. See Limitations.

---

## Model

MinimalTransformer: 4 layers · 4 heads · d_model=128 · vocab=65 chars · weight-tied unembed  
Trained on Tiny Shakespeare · val_loss=1.447 · ~800K parameters

---

## Results

### Experiment 1 — Logit Lens

![Logit Lens](plots/logit_lens.png)

Snippet: `"First Citizen:\nBefore we proceed any fu"`

**Key findings:**

- **Most predictions solidify only at the final layer (L3).** The model works hard through all 4 layers — there is no "early shortcut" for most characters.
- **Some positions become confident by L2.** Specifically:  
  - `'t' → ' '` (space after a word boundary) — confident at L2  
  - `':' → '\n'` (newline after a speaker label) — confident at L2  
  - `'e' → 'n'` within "Citizen" — confident at L2  
  These are high-frequency, locally-deducible patterns.
- **Positions requiring long-range context remain uncertain throughout.** After a space `' '`, the model never becomes confident about the next word-starting character (`' ' → 'C'`; max logP = −4.26). After `'F'`, it never confidently predicts `'i'` (max logP = −2.07). The 4-layer model doesn't have enough capacity to resolve far-future characters from position alone.

### Experiment 2 — Direct Logit Attribution

![DLA Heatmap](plots/dla_heatmap.png)

| Component | Mean DLA | Interpretation |
|---|---|---|
| **ffn_3** | **+3.156** | Final FFN layer: by far the dominant contributor |
| ffn_2 | +0.762 | Second-to-last FFN also positive |
| ffn_0, ffn_1 | +0.39, +0.39 | Early FFN layers: smaller positive contributions |
| attn_3 | +0.317 | Final attention: moderate positive effect |
| attn_0–2 | +0.25–0.29 | Earlier attention heads: small positive contributions |
| **embed** | **−0.967** | Raw token embedding: **negative on average** |

**Key finding — FFN layers dominate prediction:** `ffn_3` contributes 3.2× more than the next component. This is consistent with the hypothesis that FFN layers act as "key-value memories" that store and retrieve character-level sequence statistics learned during training (Geva et al. 2021).

**Key finding — embeddings hurt on average:** The raw token embedding (without any contextual processing) pushes *against* the correct next character. This makes intuitive sense: the embedding of `'F'` is the same regardless of whether the next char is `'i'` (in "First"), `'a'` (in "Father"), or `'r'` (in "France"). Context — provided by attention and FFN — is what disambiguates. Without it, the embedding defaults to a prior that is wrong more often than right in this snippet.

### Experiment 3 — Prediction Evolution

![Prediction Evolution](plots/prediction_evolution.png)

Shows top-3 predicted characters across layers for 4 positions:
- **After `'F'` (pos 0):** Model never converges to `'i'` — genuinely ambiguous from the first character alone
- **After `':'` (pos 14):** Model quickly converges to `'\n'` — colons consistently precede newlines in Shakespeare's stage format
- **After `'\n'` (pos 15):** Model cannot confidently predict `'B'` — the newline could precede any character
- **After `' '` (pos 23):** Highly uncertain throughout — spaces precede many characters

---

## Key Findings

| Finding | Status |
|---|---|
| FFN layers (especially final) dominate direct logit attribution | ✅ Confirmed — ffn_3 contributes 3.2× more than next component |
| Raw token embeddings have negative average DLA | ✅ Confirmed — context is necessary for character prediction |
| Most character predictions solidify only at the final layer | ✅ Confirmed — logit lens shows convergence primarily at L3 |
| Long-range context predictions remain uncertain across all layers | ✅ Confirmed — ' '→'C' never exceeds logP = −4.26 |
| Attention layers contribute meaningfully to predictions | ⚠️ Partially — positive DLA, but substantially smaller than FFN layers |

---

## Limitations and What I'd Do Differently

- **DLA bypasses LayerNorm.** The actual logit is `W_U @ ln_final(h_final)`. Since `ln_final` is non-linear, the correct decomposition is `W_U @ ln_final(Σ Δ_i)`, not `Σ W_U @ Δ_i`. The linear DLA is a standard approximation but it means individual component contributions don't sum exactly to the final logit. For a 4-layer, well-trained model the LayerNorm scale factors are typically close to 1.0, so the approximation is reasonable — but this should be verified per-layer.

- **Weight tying links embedding and unembedding.** `W_U = W_E.T` in this model. The DLA for `embed` therefore also captures how the unembedding matrix is biased toward or away from the initial token representation — it's not purely a "what the embedding says" signal.

- **Single 40-character snippet.** The DLA averages are snippet-specific. Running over the full validation set would give more reliable component-level statistics and separate "easy" positions from hard ones.

- **Character-level limits interpretability.** Individual characters carry less semantic meaning than subwords or words. A word-level model would show cleaner semantic attribution (e.g., "this FFN head fires for character sequences that form pronouns").

- **Next step: per-head DLA.** Instead of attributing to attention layers as a whole, decomposing into per-head contributions (`Δattn_l_h = A_h V_h W_O_h`) would show which individual heads contribute to which character predictions.

---

## How to Run

```bash
# Requires MinimalTransformer checkpoint at ../checkpoints/best_model.pt
# See: https://github.com/ajaykumarsoma/MinimalTransformer

git clone https://github.com/ajaykumarsoma/LogitLens.git
cd LogitLens
python -m venv venv && source venv/bin/activate
pip install torch einops matplotlib numpy

python experiment.py
# < 2 seconds on any hardware — no GPU needed
# Saves 3 plots to plots/
```

---

## Code Structure

```
LogitLens/
├── experiment.py   # forward_with_cache(), logit_lens(), dla(), 3 plots
└── plots/          # Generated outputs (3 PNG files)
```

---

## References

- Nostalgebraist (2020) — [Interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)
- Elhage et al. (2021) — [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- Geva et al. (2021) — [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)
- Dar et al. (2022) — [Analyzing Transformers in Embedding Space](https://arxiv.org/abs/2209.02535)

---

## Related Projects

| Project | Connection |
|---|---|
| [MinimalTransformer](https://github.com/ajaykumarsoma/MinimalTransformer) | The model being analysed |
| [ActivationPatching](https://github.com/ajaykumarsoma/ActivationPatching) | Causal analysis (this project is correlational) |
| [ToyModelsOfSuperposition](https://github.com/ajaykumarsoma/ToyModelsOfSuperposition) | Explains *why* FFN layers are polysemantic — they operate in superposition |

---

*Experiment verified on Apple M4 MacBook Air (CPU), April 2026. Runtime < 2 seconds (`python experiment.py`).*
