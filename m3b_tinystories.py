"""Milestone 3b: M3 Mini-GPT Architecture Scaled to TinyStories (bf16 + FlashAttention SDPA + Cosine LR)."""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = Path("data/tinystories")
CKPT_DIR = Path("checkpoints")


def prepare_tinystories(
    n_train_stories: int = 200_000,
    n_val_stories: int = 2_000,
) -> tuple[Path, Path, int]:
    """Download a TinyStories slice from HuggingFace and cache GPT-2 BPE uint16 token files."""
    import tiktoken
    from datasets import load_dataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_bin = DATA_DIR / f"train_{n_train_stories}.bin"
    val_bin = DATA_DIR / f"val_{n_val_stories}.bin"
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    if not train_bin.exists():
        print(f"Downloading & tokenizing {n_train_stories:,} TinyStories (train)...")
        ds = load_dataset("roneneldan/TinyStories", split=f"train[:{n_train_stories}]")
        chunks: list[np.ndarray] = []
        for story in ds["text"]:
            ids = enc.encode_ordinary(story)
            ids.append(eot)
            chunks.append(np.array(ids, dtype=np.uint16))
        arr = np.concatenate(chunks)
        arr.tofile(train_bin)
        print(f"  Saved {len(arr):,} train tokens -> {train_bin}")

    if not val_bin.exists():
        print(f"Downloading & tokenizing {n_val_stories:,} TinyStories (val)...")
        ds = load_dataset("roneneldan/TinyStories", split=f"validation[:{n_val_stories}]")
        chunks = []
        for story in ds["text"]:
            ids = enc.encode_ordinary(story)
            ids.append(eot)
            chunks.append(np.array(ids, dtype=np.uint16))
        arr = np.concatenate(chunks)
        arr.tofile(val_bin)
        print(f"  Saved {len(arr):,} val tokens -> {val_bin}")

    return train_bin, val_bin, enc.n_vocab


def get_memmap_batch(
    data: np.memmap, batch_size: int, block_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + block_size + 1].astype(np.int64)) for i in ix])
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


class FlashCausalSelfAttention(nn.Module):
    """Exact same math as M3 CausalSelfAttention, fused via PyTorch FlashAttention (SDPA)."""

    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = FlashCausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class FastMiniGPT(nn.Module):
    """M3 Pre-Norm Mini-GPT (Learned pos_emb + LayerNorm + GELU MLP) with weight tying & FlashAttention."""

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
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(n_embd, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        # Weight tying shares the token embedding table with the output projection (standard GPT-2)
        self.token_emb.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        x = self.drop(self.token_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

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


def get_cosine_lr(step: int, max_steps: int, max_lr: float, warmup_steps: int = 150) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    min_lr = max_lr * 0.1
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train_tinystories(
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
) -> tuple[FastMiniGPT, object]:
    import tiktoken

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    if device == "cuda":
        torch.set_float32_matmul_precision("high")

    train_bin, val_bin, vocab_size = prepare_tinystories(n_train_stories=n_train_stories)
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    raw_model = FastMiniGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
    total_params = sum(p.numel() for p in raw_model.parameters())
    non_emb_params = total_params - raw_model.token_emb.weight.numel() - raw_model.pos_emb.weight.numel()
    tokens_per_step = batch_size * block_size

    print(f"\n=== Milestone 3b: M3 Mini-GPT on TinyStories ({n_layer}L, {n_head}H, C={n_embd}, T={block_size}) ===")
    print(
        f"Device: {device} (bf16={use_bf16}) | Total params: {total_params:,} "
        f"(transformer blocks: {non_emb_params:,}) | {tokens_per_step:,} tok/step -> {tokens_per_step * max_steps / 1e6:.1f}M tokens"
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
                torch.save(raw_model.state_dict(), CKPT_DIR / "m3b_tinystories_best.pt")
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
    raw_model.load_state_dict(torch.load(CKPT_DIR / "m3b_tinystories_best.pt", map_location=device))
    for prompt_text in ("Once upon a time, there was a little", "Lily went to the park with her dog"):
        prompt = torch.tensor([enc.encode_ordinary(prompt_text)], dtype=torch.long, device=device)
        out = raw_model.generate(prompt, max_new_tokens=160, temperature=0.8, top_k=50)[0].tolist()
        print(f"\n--- Story Sample (prompt: {prompt_text!r}) ---")
        print(enc.decode(out))

    return raw_model, enc


if __name__ == "__main__":
    train_tinystories()
