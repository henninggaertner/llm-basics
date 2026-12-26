# Learner profile and study log

## Learner profile and goal

Henning is a computer science student who knows Python and basic deep learning terms, with some gaps in mechanics. His goal is to build modern LLMs from scratch, understand every component without black boxes, and prototype looped latent-space reasoning architectures on a Google Colab L4 GPU.

He prefers reviewing clean Python modules in git over editing raw Jupyter notebooks. He does not need to type every line of boilerplate by hand. He learns fastest when an agent introduces one concept clearly, builds clean code and an interactive visual, and then lets him explain his mental model back for targeted correction.

## What worked

**Prose first, then visual, then code (one concept at a time).** Milestone 1 clicked immediately because we explained character tokenization and the `V x V` lookup table in plain text before opening `visuals/m1_bigram_sampling.html`. Every step that followed this sequence landed smoothly.

**Progressive-unlock visuals with hover-to-define glossaries.** Rebuilding `visuals/m2_causal_attention.html` and `visuals/m3_m4_residual_rope.html` into narrow article-style pages solved visual overwhelm. Each page starts with only Step 1 visible, unlocks one card at a time via a button, and wraps jargon in dotted-underlined `.gloss` tooltips that pop up definitions right under the cursor.

**Concrete analogies and actual nodes and edges.** Abstract descriptions of Query, Key, and Value stayed fuzzy until we anchored them in a YouTube search analogy and a 2-number vector example (`"cat"` vs. `"its"`). In Milestone 3, boxes labeled `MLP` felt opaque until Step 1 rendered the actual `4 -> 8 -> 4` neurons, weighted edges, GELU activations, and green residual skip wires.

**Teach-back loops with short sanity checks.** Asking Henning to ramble back his understanding surfaced subtle bugs fast:

- Treating broadcasting as elementwise execution, and wondering if size `4` stretches to `8` (fixed via the zero-copy `stride = 0` rule).
- Confusing Sigmoid (1 scalar to `[0, 1]`) with Softmax (a vector of logits to probabilities summing to `1`).
- Flipping the sign of a negative gradient (`w.grad = -18` means `w` is too small, not too big).
- Reading `1 / sqrt(d_k)` as taking the square root of the logit rather than dividing by the square root of the vector dimension.
- Catching that `W_Q` has shape `(C, d_k)` with no batch dimension, while `Q = X @ W_Q` carries `(B, T, d_k)`.

**Apples-to-apples benchmark tracking.** Logging every TinyShakespeare run to `visuals/shakespeare_progress.html` by equivalent loss per byte, bits per byte (BPB), and training time made architectural gains concrete. Seeing 4-head attention beat 1-head attention at the exact same 26,881 parameter count, and seeing 84.5k-param BPE attention beat 262k-param BPE bigram, anchored the theory in real numbers.

## What did not work

**Opening straight into a dense dashboard.** The first version of `visuals/m2_causal_attention.html` dropped transport buttons, head switchers, formula crumbs, and five tabs on screen with no narrative bridge from Milestone 1. Henning felt bombarded and could not tell where to look. Never ship a control cockpit without a guided step-by-step path.

**Bundling multiple concepts into one message.** Milestone 0 initially packed shapes, broadcasting, matmul, autograd, cross-entropy, and the training loop into a single walkthrough. Slowing down to one concept per turn immediately raised comprehension.

**External data scripts in standalone HTML.** Loading `shakespeare_data.js` via `<script src>` failed in single-file HTML previews and rendered an empty progress page. Inlining the JSON data directly inside `visuals/shakespeare_progress.html` fixed offline viewing permanently.

**Stacked PRs targeting a branch that is about to merge.** Opening PR #2 against `m2-causal-attention` after PR #1 merged caused PR #2 to merge into the deleted feature branch instead of `main`, requiring a manual cherry-pick. Target `main` directly once the prior PR merges.

## Current mastery map (2026-12-26)

| Area | Status | Key mental models locked in |
|---|---|---|
| Foundations (M0) | Solid | `(B, T, C)` shapes, right-aligned size-1 broadcasting, batched `@`, reverse-mode backprop as local multipliers, `zero_grad()` scratchpad, Softmax vs. Sigmoid, cross-entropy as `-ln(p_true)` |
| Bigram and BPE (M1, M1b) | Solid | Character and from-scratch BPE tokenization, `one_hot @ W == row lookup`, autoregressive loop, temperature scaling (`logits / T`), loss per byte comparison across vocabularies |
| Causal Self-Attention (M2) | Solid | `Q, K, V` projections, asymmetric `Q @ K^T / sqrt(d_k)`, parallel training via causal `tril(-inf)` mask vs. sequential generation, value blending, emergent head specialization, head concatenation |
| Mini-GPT and RoPE (M3, M4 concepts) | Solid | Attention (mixes `T`) vs. GELU MLP (thinks across `C`), residual whiteboard and slope-1 gradient highway, Pre-LayerNorm, RoPE 2D clock pairs, fixed frequencies vs. learned head selection, relative-distance invariance |
| Next milestones | Up next | Colab L4 run of 5M-param Mini-GPT, Milestone 4 (`m4_modern_gpt.py`: RoPE, RMSNorm, SwiGLU, FlashAttention, TinyStories), Stage 3 looped latent-space reasoning (upgrade `visuals/s3_looped_latent.html` to progressive-unlock and hover-glossary style first) |
