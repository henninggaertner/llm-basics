"""Milestone 1: Character-Level Bigram Language Model on TinyShakespeare."""

import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment_log import log_run

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path("data/tinyshakespeare.txt")


def load_tinyshakespeare() -> str:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading TinyShakespeare to {DATA_PATH}...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return DATA_PATH.read_text(encoding="utf-8")


class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.token_embedding_table(idx)  # (B, T, V)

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
            logits, _ = self(idx)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: str,
    eval_iters: int = 50,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, split_data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train_bigram(
    max_steps: int = 3000,
    batch_size: int = 32,
    block_size: int = 8,
    lr: float = 1e-2,
) -> tuple[BigramLanguageModel, CharTokenizer]:
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_tinyshakespeare()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = BigramLanguageModel(tokenizer.vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Corpus: {len(data):,} chars | Vocab: {tokenizer.vocab_size}")
    print(f"Params: {n_params:,} ({tokenizer.vocab_size}x{tokenizer.vocab_size} table) | Random baseline ln(V) = {math.log(tokenizer.vocab_size):.4f}")

    start_ctx = torch.zeros((1, 1), dtype=torch.long, device=device)  # starts with '\n'
    before_sample = tokenizer.decode(model.generate(start_ctx, max_new_tokens=120)[0].tolist())
    print("\n--- Sample BEFORE training (random weights) ---")
    print(before_sample.strip())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_curve: list[dict[str, float]] = []
    t0 = time.perf_counter()
    print("\n--- Training Bigram Model ---")
    for step in range(max_steps + 1):
        if step % 600 == 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device)
            loss_curve.append({"step": step, "train": round(losses["train"], 4), "val_per_byte": round(losses["val"], 4)})
            print(f"  step {step:4d} | train loss={losses['train']:.4f} | val loss={losses['val']:.4f}")

        xb, yb = get_batch(train_data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0
    samples: dict[float, str] = {}
    for temp in (1.0, 0.5):
        out = model.generate(start_ctx, max_new_tokens=200, temperature=temp)[0].tolist()
        samples[temp] = tokenizer.decode(out).strip()
        print(f"\n--- Sample AFTER training (temperature={temp}) ---")
        print(samples[temp])

    log_run(
        run_id="m1_char_bigram",
        milestone="M1",
        name="Char Bigram",
        architecture="1-layer lookup table (65x65)",
        tokenizer="Char",
        vocab_size=tokenizer.vocab_size,
        params=n_params,
        compression_ratio=1.0,
        train_loss=loss_curve[-1]["train"],
        val_loss=loss_curve[-1]["val_per_byte"],
        steps=max_steps,
        train_time_sec=elapsed,
        device=device,
        sample_text=samples[1.0],
        loss_curve=loss_curve,
        notes="1-character memory wall; learned English pairs & ALL-CAPS speaker cues.",
    )
    return model, tokenizer


if __name__ == "__main__":
    train_bigram()
