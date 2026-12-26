# Agent instructions for llm-basics

Read [LEARNER.md](LEARNER.md) before teaching a concept, writing milestone code, or building a visualization. That file records how Henning learns best, what broke in earlier sessions, and which concepts are already solid.

## Teaching rhythm

1. Introduce one concept at a time in short, plain prose before opening a visual or writing code.
2. Anchor every new idea in a concrete analogy or small numerical example (2 to 4 numbers) before showing general tensor formulas.
3. Invite a brief teach-back and ask 1 or 2 focused check questions before moving to the next milestone.
4. When a mental model has a small flaw, affirm what is right first and fix the exact detail cleanly.

## Visualization standards

Every HTML explainer in `visuals/` must follow these rules:

- Ship a single self-contained HTML file with no external CDNs and no external `<script src>` files so it works offline via `file://` and in single-file HTML viewers.
- Start with only Step 1 visible and unlock subsequent steps via clear buttons (include an optional "Unlock all steps" toggle in the header).
- Wrap technical terms in dotted-underlined `.gloss` spans that show a short plain-English definition right underneath on hover or tap.
- When visualizing a neural network layer (such as an MLP or Transformer block), render actual neurons and weighted edges rather than opaque labeled boxes.
- Validate balanced HTML tags, confirm every `getElementById` target exists, and run `node --check` on extracted `<script>` blocks before finishing.
- Keep `visuals/s3_looped_latent.html` upgraded to this progressive-unlock and hover-glossary format before starting Stage 3.

## Code, experiments, and git workflow

- Keep milestone scripts (`m0_*.py`, `m1_*.py`, ...) small, readable, and runnable both locally on CPU (`uv run python ...`) and on Google Colab L4 via `colab_runner.ipynb`.
- Log every TinyShakespeare training run through `experiment_log.py` so `experiments/results.json` and the inline data inside `visuals/shakespeare_progress.html` stay synced.
- Put each new milestone on its own feature branch and open a pull request targeting `main`.
- When retiring a throwaway scratch folder or single-use document, ensure `.archive/` is git-ignored and move it to `.archive/YYYY-MM-DD-<name>`.
