"""Milestone 2: Causal Self-Attention & Multi-Head Attention from Scratch on TinyShakespeare."""

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment_log import log_run
from m1_bigram import CharTokenizer, estimate_loss, get_batch, load_tinyshakespeare
from m1b_bpe_bigram import BPETokenizer


class Head(nn.Module):
    """One head of causal self-attention written explicitly from raw linear layers."""

    def __init__(self, n_embd: int, head_size: int, block_size: int) -> None:
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        k = self.key(x)    # (B, T, d_k)
        q = self.query(x)  # (B, T, d_k)
        v = self.value(x)  # (B, T, d_k)

        d_k = k.shape[-1]
        scores = q @ k.transpose(-2, -1) * (d_k ** -0.5)  # (B, T, T)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)               # (B, T, T)
        return weights @ v                                # (B, T, d_k)


class MultiHeadAttention(nn.Module):
    """Run multiple attention heads in parallel, concatenate, and project back to C."""

    def __init__(self, n_embd: int, n_head: int, block_size: int) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)  # W_O: mixes information across heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        concat = torch.cat([h(x) for h in self.heads], dim=-1)  # (B, T, C)
        return self.proj(concat)


class AttentionLanguageModel(nn.Module):
    """Milestone 1 Bigram upgraded with Positional Embeddings + 1 Causal Multi-Head Attention layer."""

    def __init__(self, vocab_size: int, n_embd: int = 64, n_head: int = 4, block_size: int = 32) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        # Attention is permutation-invariant without positions, so add a learned slot per index 0..T-1
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        tok = self.token_emb(idx)                                       # (B, T, C)
        pos = self.pos_emb(torch.arange(T, device=idx.device))          # (T, C) -> broadcasts to (B, T, C)
        x = tok + pos
        x = x + self.sa(x)                                              # residual add keeps raw token info too
        logits = self.lm_head(x)                                        # (B, T, V)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]  # crop to context window T <= block_size
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def train_attention(
    n_head: int = 4,
    n_embd: int = 64,
    block_size: int = 32,
    max_steps: int = 2500,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> tuple[AttentionLanguageModel, CharTokenizer]:
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_tinyshakespeare()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = AttentionLanguageModel(tokenizer.vocab_size, n_embd, n_head, block_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Milestone 2: Causal Self-Attention ({n_head} head{'s' if n_head > 1 else ''}, C={n_embd}, d_k={n_embd // n_head}, T={block_size}) ===")
    print(f"Device: {device} | Params: {n_params:,} | Random baseline ln(V) = {math.log(tokenizer.vocab_size):.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_curve: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(max_steps + 1):
        if step % 500 == 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device)
            loss_curve.append({"step": step, "train": round(losses["train"], 4), "val_per_byte": round(losses["val"], 4)})
            print(f"  step {step:4d} | train={losses['train']:.4f} | val={losses['val']:.4f}")

        xb, yb = get_batch(train_data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0
    start_ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
    sample = tokenizer.decode(model.generate(start_ctx, max_new_tokens=200, temperature=0.8)[0].tolist()).strip()
    print(f"\n--- Sample (n_head={n_head}, T=0.8, {elapsed:.1f}s) ---")
    print(sample)

    log_run(
        run_id=f"m2_char_attn_{n_head}h",
        milestone="M2",
        name=f"Char Attention ({n_head}h)",
        architecture=f"1-layer Causal Multi-Head Attention ({n_head}x d_k={n_embd // n_head}, C={n_embd}, T={block_size})",
        tokenizer="Char",
        vocab_size=tokenizer.vocab_size,
        params=n_params,
        compression_ratio=1.0,
        train_loss=loss_curve[-1]["train"],
        val_loss=loss_curve[-1]["val_per_byte"],
        steps=max_steps,
        train_time_sec=elapsed,
        device=device,
        sample_text=sample,
        loss_curve=loss_curve,
        notes=f"Char-level with {n_head} causal attention head(s) over T={block_size} context window.",
    )
    return model, tokenizer


def train_bpe_attention(
    vocab_size: int = 512,
    n_head: int = 4,
    n_embd: int = 64,
    block_size: int = 32,
    max_steps: int = 2500,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> tuple[AttentionLanguageModel, BPETokenizer]:
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_tinyshakespeare()
    tokenizer = BPETokenizer.train(text, vocab_size=vocab_size)
    token_ids = tokenizer.encode(text)
    ratio = len(text.encode("utf-8")) / len(token_ids)

    data = torch.tensor(token_ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = AttentionLanguageModel(tokenizer.vocab_size, n_embd, n_head, block_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Milestone 2b: BPE-{vocab_size} Causal Self-Attention ({n_head} heads, C={n_embd}, T={block_size}) ===")
    print(f"Device: {device} | Params: {n_params:,} | Compression: {ratio:.2f}x | Random baseline ln(V) = {math.log(vocab_size):.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_curve: list[dict[str, float]] = []
    best_val = math.inf
    t0 = time.perf_counter()

    for step in range(max_steps + 1):
        if step % 500 == 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device)
            val_per_byte = losses["val"] / ratio
            best_val = min(best_val, losses["val"])
            loss_curve.append({"step": step, "train": round(losses["train"], 4), "val_per_byte": round(val_per_byte, 4)})
            print(f"  step {step:4d} | train={losses['train']:.4f} | val={losses['val']:.4f} | loss/byte={val_per_byte:.4f}")

        xb, yb = get_batch(train_data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0
    start_id = tokenizer.encode("\n")[0]
    start_ctx = torch.tensor([[start_id]], dtype=torch.long, device=device)
    sample = tokenizer.decode(model.generate(start_ctx, max_new_tokens=100, temperature=0.8)[0].tolist()).strip()
    print(f"\n--- Sample (BPE-{vocab_size} Attention {n_head}h, T=0.8, {elapsed:.1f}s) ---")
    print(sample)

    log_run(
        run_id=f"m2_bpe{vocab_size}_attn_{n_head}h",
        milestone="M2",
        name=f"BPE-{vocab_size} Attention ({n_head}h)",
        architecture=f"1-layer Causal Multi-Head Attention ({n_head}x d_k={n_embd // n_head}, C={n_embd}, T={block_size})",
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
        notes=f"BPE-{vocab_size} ({ratio:.2f}x) + {n_head}-head causal attention over T={block_size} tokens (~{int(block_size * ratio)} chars). 3x fewer params than BPE Bigram!",
    )
    return model, tokenizer


if __name__ == "__main__":
    train_attention(n_head=1)
    train_attention(n_head=4)
    train_bpe_attention(vocab_size=512, n_head=4)
