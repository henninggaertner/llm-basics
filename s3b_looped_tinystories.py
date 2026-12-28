"""Stage 3b: Looped Modern GPT (Recurrent-Depth LM) on TinyStories.

Direct head-to-head against Milestone 4 ModernGPT (val = 1.9118, 6 distinct blocks):
  - Prelude: 1 ModernBlock (encodes raw tokens -> anchored h)
  - Core:    2 ModernBlocks looped R times with bounded input injection
             state = Core(RMSNorm(state + h))
  - Coda:    1 ModernBlock + RMSNorm + tied lm_head
  - Unique blocks: 4 total (33% FEWER transformer parameters than M4's 6 blocks!)
  - Training: random R in [1..5] per step, Truncated BPTT (last k=3 loops), bf16 + FlashAttention
  - Test-time compute scaling: evaluate the SAME trained weights at R = 1, 2, 3, 4, 6, 8
    (4 to 18 effective layers!) and compare val loss + story samples directly against M4.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from m3b_tinystories import CKPT_DIR, get_cosine_lr, get_memmap_batch, prepare_tinystories
from m4_modern_gpt import ModernBlock, RMSNorm, precompute_rope_cache


class CoreStack(nn.Module):
    """Shared recurrent block stack (default 2 ModernBlocks) applied on every loop."""

    def __init__(self, n_embd: int, n_head: int, n_core_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_norm = RMSNorm(n_embd)
        self.blocks = nn.ModuleList([ModernBlock(n_embd, n_head, dropout) for _ in range(n_core_layers)])

    def forward(self, state: torch.Tensor, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(state + h)
        for block in self.blocks:
            x = block(x, cos, sin)
        return x


class LoopedModernGPT(nn.Module):
    """Huginn-style Recurrent-Depth ModernGPT: Prelude -> [Core(state + h) x R] -> Coda."""

    def __init__(
        self,
        vocab_size: int = 50257,
        n_embd: int = 384,
        n_head: int = 6,
        n_core_layers: int = 2,
        block_size: int = 256,
        dropout: float = 0.1,
        tbptt_k: int = 3,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.n_core_layers = n_core_layers
        self.tbptt_k = tbptt_k

        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.prelude = ModernBlock(n_embd, n_head, dropout)
        self.core = CoreStack(n_embd, n_head, n_core_layers=n_core_layers, dropout=dropout)
        self.coda = ModernBlock(n_embd, n_head, dropout)
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight  # weight tying

        cos, sin = precompute_rope_cache(block_size, n_embd // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def effective_layers(self, n_loops: int) -> int:
        return 1 + self.n_core_layers * n_loops + 1

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.prelude(self.drop(self.token_emb(idx)), self.rope_cos, self.rope_sin)
        state = torch.zeros_like(h)

        # Truncated BPTT: early loops run under no_grad -> constant O(tbptt_k) VRAM
        no_grad_loops = max(0, n_loops - self.tbptt_k) if self.training else 0
        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    state = self.core(state, h, self.rope_cos, self.rope_sin)
            state = state.detach()

        for _ in range(n_loops - no_grad_loops):
            state = self.core(state, h, self.rope_cos, self.rope_sin)

        out = self.coda(state, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm_f(out))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def eval_loop_convergence(
        self, idx: torch.Tensor, targets: torch.Tensor, max_loops: int = 8
    ) -> list[tuple[int, float, float]]:
        """Return (loop_r, val_loss, mean_cos_sim_vs_prev_loop) for r = 1..max_loops."""
        self.eval()
        h = self.prelude(self.token_emb(idx), self.rope_cos, self.rope_sin)
        state = torch.zeros_like(h)
        results: list[tuple[int, float, float]] = []
        for r in range(1, max_loops + 1):
            prev = state
            state = self.core(state, h, self.rope_cos, self.rope_sin)
            cos_sim = (
                F.cosine_similarity(prev.float(), state.float(), dim=-1).mean().item()
                if r > 1
                else 0.0
            )
            logits = self.lm_head(self.norm_f(self.coda(state, self.rope_cos, self.rope_sin)))
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)).item()
            results.append((r, loss, cos_sim))
        self.train()
        return results

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 200,
        n_loops: int = 4,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond, n_loops=n_loops)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


def train_looped_tinystories(
    n_train_stories: int = 200_000,
    n_embd: int = 384,
    n_head: int = 6,
    n_core_layers: int = 2,
    block_size: int = 256,
    batch_size: int = 64,
    max_steps: int = 3000,
    max_lr: float = 6e-4,
    dropout: float = 0.1,
    train_loop_range: tuple[int, int] = (1, 5),
    tbptt_k: int = 3,
    compile_blocks: bool = True,
) -> tuple[LoopedModernGPT, object]:
    import tiktoken

    torch.manual_seed(1337)
    rng = random.Random(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    train_bin, val_bin, vocab_size = prepare_tinystories(n_train_stories=n_train_stories)
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    model = LoopedModernGPT(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_core_layers=n_core_layers,
        block_size=block_size,
        dropout=dropout,
        tbptt_k=tbptt_k,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    non_emb_params = total_params - model.token_emb.weight.numel()
    tokens_per_step = batch_size * block_size
    r_lo, r_hi = train_loop_range

    print(
        f"\n=== Stage 3b: Looped Modern GPT on TinyStories "
        f"(Prelude 1L + Core {n_core_layers}L x R in [{r_lo}..{r_hi}] + Coda 1L, C={n_embd}, T={block_size}) ==="
    )
    print(
        f"Device: {device} (bf16={use_bf16}) | Total params: {total_params:,} "
        f"(transformer blocks: {non_emb_params:,} vs M4's 10,621,824 = 33% fewer!) "
        f"| TBPTT k={tbptt_k} | {tokens_per_step * max_steps / 1e6:.1f}M tokens"
    )

    # Compile prelude/core/coda individually so arbitrary R values cause ZERO recompilation
    if compile_blocks and device == "cuda":
        model.prelude = torch.compile(model.prelude)
        model.core = torch.compile(model.core)
        model.coda = torch.compile(model.coda)

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = math.inf
    eval_every = max(1, max_steps // 10)
    t0 = time.perf_counter()

    @torch.no_grad()
    def eval_splits(n_loops: int = 4) -> tuple[float, float]:
        model.eval()
        out = []
        for split in (train_data, val_data):
            losses = []
            for _ in range(20):
                xb, yb = get_memmap_batch(split, batch_size, block_size, device)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(xb, yb, n_loops=n_loops)
                losses.append(loss.item())
            out.append(sum(losses) / len(losses))
        model.train()
        return out[0], out[1]

    for step in range(max_steps + 1):
        lr = get_cosine_lr(step, max_steps, max_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % eval_every == 0 or step == max_steps:
            tr, va = eval_splits(n_loops=4)
            elapsed = time.perf_counter() - t0
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            tag = ""
            if va < best_val:
                best_val = va
                torch.save(model.state_dict(), CKPT_DIR / "s3b_looped_tinystories_best.pt")
                tag = " *best*"
            print(
                f"  step {step:4d} | lr={lr:.1e} | R=4 train={tr:.4f} | val={va:.4f} "
                f"| {tok_s/1e3:6.1f}k tok/s | {elapsed:5.1f}s{tag}"
            )
            if step == max_steps:
                break

        r_loops = rng.randint(r_lo, r_hi)
        xb, yb = get_memmap_batch(train_data, batch_size, block_size, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(xb, yb, n_loops=r_loops)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Load best checkpoint for Test-Time Compute Scaling evaluation
    model.load_state_dict(torch.load(CKPT_DIR / "s3b_looped_tinystories_best.pt", map_location=device))
    print("\n=== Test-Time Compute Scaling on TinyStories Val (Same Weights, Varying R!) ===")
    print(f"Reference baselines (3,000 steps): M3b GPT-2 = 2.0416 | M4 ModernGPT (6L, 10.6M block params) = 1.9118\n")
    print("  Loops R | Eff. Layers | Val Loss | Avg cos_sim(prev, cur)")
    print("  ---------------------------------------------------------")
    loss_acc = {r: 0.0 for r in range(1, 9)}
    cos_acc = {r: 0.0 for r in range(1, 9)}
    n_eval_batches = 20
    for _ in range(n_eval_batches):
        xb, yb = get_memmap_batch(val_data, batch_size, block_size, device)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            res = model.eval_loop_convergence(xb, yb, max_loops=8)
        for r, lv, cs in res:
            loss_acc[r] += lv / n_eval_batches
            cos_acc[r] += cs / n_eval_batches

    for r in (1, 2, 3, 4, 5, 6, 8):
        tag = "  <-- iso-depth vs M4 (6L)" if model.effective_layers(r) == 6 else ""
        tag = "  <-- OOD test-time scaling!" if r > r_hi else tag
        print(
            f"  R = {r:2d}  | {model.effective_layers(r):6d}L     | {loss_acc[r]:8.4f} "
            f"| {cos_acc[r]:10.4f}{tag}"
        )

    enc = tiktoken.get_encoding("gpt2")
    prompt = "Once upon a time, there was a little"
    for r_gen in (1, 4, 8):
        print(f"\n--- Looped Story Sample (R={r_gen}, {model.effective_layers(r_gen)} effective layers) ---")
        ids = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=120, n_loops=r_gen, temperature=0.8, top_k=50)[0].tolist()
        print(enc.decode(out))

    return model, enc


def _cpu_sanity_check() -> None:
    """Fast local CPU check: parameter count, TBPTT gradients, test-time scaling, generation."""
    torch.manual_seed(0)
    m = LoopedModernGPT(vocab_size=256, n_embd=64, n_head=4, n_core_layers=2, block_size=32, tbptt_k=3)
    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))
    logits, loss = m(x, y, n_loops=5)
    loss.backward()
    assert logits.shape == (4, 32, 256)
    assert m.core.blocks[0].attn.qkv.weight.grad is not None
    conv = m.eval_loop_convergence(x, y, max_loops=6)
    gen = m.generate(x[:1, :4], max_new_tokens=6, n_loops=4)
    assert gen.shape == (1, 10)
    full_m = LoopedModernGPT(vocab_size=50257, n_embd=384, n_head=6, n_core_layers=2, block_size=256)
    full_total = sum(p.numel() for p in full_m.parameters())
    full_blocks = full_total - full_m.token_emb.weight.numel()
    print(f"CPU sanity check passed! loss={loss.item():.4f} | loops tested={len(conv)}")
    print(f"Full TinyStories config: {full_total:,} total params ({full_blocks:,} transformer block params vs M4's 10,621,824)")


if __name__ == "__main__":
    if torch.cuda.is_available():
        train_looped_tinystories()
    else:
        _cpu_sanity_check()
