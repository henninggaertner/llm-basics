"""Milestone 4: Modern Mini-GPT (RoPE + RMSNorm + SwiGLU + FlashAttention SDPA + bf16) on TinyStories."""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from m3b_tinystories import CKPT_DIR, get_cosine_lr, get_memmap_batch, prepare_tinystories


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization: skips mean subtraction and shift beta."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm + self.eps)
        return out.type_as(x) * self.weight


def precompute_rope_cache(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute fixed 2D clock rotation cos/sin tables for RoPE."""
    assert head_dim % 2 == 0, "RoPE pairs adjacent dimensions so head_dim must be even"
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)  # (max_seq_len, head_dim // 2)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent 2D pairs in Q or K of shape (B, H, T, d_k) by position angle m*theta."""
    T = x.shape[2]
    cos_t = cos[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)  # (1, 1, T, d_k // 2)
    sin_t = sin[:T].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * cos_t - x_odd * sin_t
    rot_odd = x_even * sin_t + x_odd * cos_t
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


class RoPECausalSelfAttention(nn.Module):
    """Multi-head causal FlashAttention with Rotary Positional Embeddings on Q and K."""

    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Rotate Q and K by their token positions; leave V unrotated
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class SwiGLU(nn.Module):
    """Gated MLP: (SiLU(x W_gate) * (x W_up)) W_down with hidden = (8/3)C (iso-param to 4C GELU)."""

    def __init__(self, n_embd: int, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = int(round((8 * n_embd / 3) / 64) * 64)
        self.w_gate = nn.Linear(n_embd, hidden, bias=False)
        self.w_up = nn.Linear(n_embd, hidden, bias=False)
        self.w_down = nn.Linear(hidden, n_embd, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class ModernBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = RoPECausalSelfAttention(n_embd, n_head, dropout)
        self.norm2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class ModernGPT(nn.Module):
    """2025/2026 Mini-GPT: RoPE (0 pos params) + RMSNorm + SwiGLU + FlashAttention + Weight Tying."""

    def __init__(
        self,
        vocab_size: int = 50257,
        n_embd: int = 384,
        n_head: int = 6,
        n_layer: int = 6,
        block_size: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([ModernBlock(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight

        cos, sin = precompute_rope_cache(block_size, n_embd // n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.drop(self.token_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int = 200, temperature: float = 0.8, top_k: int = 50
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        self.train()
        return idx


def train_modern_tinystories(
    n_train_stories: int = 200_000,
    n_embd: int = 384,
    n_head: int = 6,
    n_layer: int = 6,
    block_size: int = 256,
    batch_size: int = 64,
    max_steps: int = 3000,
    max_lr: float = 6e-4,
    dropout: float = 0.1,
    compile_model: bool = True,
) -> tuple[ModernGPT, object]:
    import tiktoken

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    train_bin, val_bin, vocab_size = prepare_tinystories(n_train_stories=n_train_stories)
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    raw_model = ModernGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
    total_params = sum(p.numel() for p in raw_model.parameters())
    non_emb_params = total_params - raw_model.token_emb.weight.numel()
    tokens_per_step = batch_size * block_size

    print(f"\n=== Milestone 4: Modern GPT (RoPE + RMSNorm + SwiGLU) on TinyStories ({n_layer}L, {n_head}H, C={n_embd}, T={block_size}) ===")
    print(
        f"Device: {device} (bf16={use_bf16}) | Total params: {total_params:,} "
        f"(transformer blocks: {non_emb_params:,}, pos_emb: 0!) | {tokens_per_step * max_steps / 1e6:.1f}M tokens"
    )

    model = torch.compile(raw_model) if (compile_model and device == "cuda") else raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = math.inf
    eval_every = max(1, max_steps // 10)
    t0 = time.perf_counter()

    @torch.no_grad()
    def eval_splits() -> tuple[float, float]:
        model.eval()
        out = []
        for split in (train_data, val_data):
            losses = []
            for _ in range(20):
                xb, yb = get_memmap_batch(split, batch_size, block_size, device)
                with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    _, loss = model(xb, yb)
                losses.append(loss.item())
            out.append(sum(losses) / len(losses))
        model.train()
        return out[0], out[1]

    for step in range(max_steps + 1):
        lr = get_cosine_lr(step, max_steps, max_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step % eval_every == 0 or step == max_steps:
            tr, va = eval_splits()
            elapsed = time.perf_counter() - t0
            tok_s = (step * tokens_per_step) / max(elapsed, 1e-6)
            tag = ""
            if va < best_val:
                best_val = va
                torch.save(raw_model.state_dict(), CKPT_DIR / "m4_modern_tinystories_best.pt")
                tag = " *best*"
            print(
                f"  step {step:4d} | lr={lr:.1e} | train={tr:.4f} | val={va:.4f} "
                f"| {tok_s/1e3:6.1f}k tok/s | {elapsed:5.1f}s{tag}"
            )

        xb, yb = get_memmap_batch(train_data, batch_size, block_size, device)
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
            _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optimizer.step()

    enc = tiktoken.get_encoding("gpt2")
    raw_model.load_state_dict(torch.load(CKPT_DIR / "m4_modern_tinystories_best.pt", map_location=device))
    for prompt_text in ("Once upon a time, there was a little", "Lily went to the park with her dog"):
        prompt = torch.tensor([enc.encode_ordinary(prompt_text)], dtype=torch.long, device=device)
        out = raw_model.generate(prompt, max_new_tokens=160, temperature=0.8, top_k=50)[0].tolist()
        print(f"\n--- Modern GPT Sample (prompt: {prompt_text!r}) ---")
        print(enc.decode(out))

    return raw_model, enc


if __name__ == "__main__":
    train_modern_tinystories()
