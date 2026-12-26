"""Milestone 3: Full Multi-Layer Mini-GPT (Pre-Norm Transformer Blocks: Attention + GELU MLP + Residual Stream)."""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment_log import log_run
from m1_bigram import estimate_loss, get_batch, load_tinyshakespeare
from m1b_bpe_bigram import BPETokenizer


class CausalSelfAttention(nn.Module):
    """Vectorized multi-head causal attention (same math as M2's ModuleList, faster in one matmul)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # Split C into (n_head, head_dim) and move n_head before T so matmul runs all heads in parallel
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)  # (B, H, T, T)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = self.attn_drop(F.softmax(scores, dim=-1))

        out = weights @ v                                             # (B, H, T, d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, C)          # concat heads back to (B, T, C)
        return self.resid_drop(self.proj(out))


class FeedForward(nn.Module):
    """Per-token 2-layer MLP: expand C -> 4C -> GELU -> compress 4C -> C."""

    def __init__(self, n_embd: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Block: Attention (talk across T) + MLP (think within C) on a residual highway."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 96,
        n_head: int = 4,
        n_layer: int = 4,
        block_size: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, V)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


def train_minigpt(
    vocab_size: int = 512,
    n_embd: int = 96,
    n_head: int = 4,
    n_layer: int = 4,
    block_size: int = 64,
    max_steps: int = 1200,
    batch_size: int = 32,
    lr: float = 3e-3,
    dropout: float = 0.1,
) -> tuple[MiniGPT, BPETokenizer]:
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_tinyshakespeare()
    tokenizer = BPETokenizer.train(text, vocab_size=vocab_size)
    token_ids = tokenizer.encode(text)
    ratio = len(text.encode("utf-8")) / len(token_ids)

    data = torch.tensor(token_ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = MiniGPT(tokenizer.vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Milestone 3: Mini-GPT ({n_layer} layers, {n_head} heads, C={n_embd}, T={block_size}, BPE-{vocab_size}) ===")
    print(f"Device: {device} | Params: {n_params:,} | Compression: {ratio:.2f}x (~{int(block_size * ratio)} chars context)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    loss_curve: list[dict[str, float]] = []
    best_val = math.inf
    eval_every = max(1, max_steps // 6)
    t0 = time.perf_counter()

    for step in range(max_steps + 1):
        if step % eval_every == 0 or step == max_steps:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device, eval_iters=25)
            val_per_byte = losses["val"] / ratio
            best_val = min(best_val, losses["val"])
            loss_curve.append({"step": step, "train": round(losses["train"], 4), "val_per_byte": round(val_per_byte, 4)})
            print(f"  step {step:4d} | train={losses['train']:.4f} | val={losses['val']:.4f} | loss/byte={val_per_byte:.4f}")

        xb, yb = get_batch(train_data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    elapsed = time.perf_counter() - t0
    start_id = tokenizer.encode("\n")[0]
    start_ctx = torch.tensor([[start_id]], dtype=torch.long, device=device)
    sample = tokenizer.decode(model.generate(start_ctx, max_new_tokens=160, temperature=0.8)[0].tolist()).strip()
    print(f"\n--- Mini-GPT Sample ({n_layer}L, T=0.8, {elapsed:.1f}s) ---")
    print(sample)

    log_run(
        run_id=f"m3_minigpt_{n_layer}L_bpe{vocab_size}",
        milestone="M3",
        name=f"Mini-GPT ({n_layer}L, BPE-{vocab_size})",
        architecture=f"{n_layer}-layer Pre-Norm GPT ({n_head} heads, C={n_embd}, 4C GELU MLP, T={block_size})",
        tokenizer="BPE",
        vocab_size=tokenizer.vocab_size,
        params=n_params,
        compression_ratio=ratio,
        train_loss=loss_curve[-1]["train"],
        val_loss=best_val,
        steps=max_steps,
        train_time_sec=elapsed,
        device=device,
        sample_text=sample,
        loss_curve=loss_curve,
        notes=f"Full {n_layer}-block Mini-GPT (Attention + GELU MLP + Residual Stream + Pre-LayerNorm) over ~{int(block_size * ratio)} chars of context.",
    )
    return model, tokenizer


if __name__ == "__main__":
    train_minigpt()
