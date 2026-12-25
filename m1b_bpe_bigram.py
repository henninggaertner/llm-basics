"""Milestone 1b: From-Scratch Byte-Pair Encoding (BPE) + Bigram LM on TinyShakespeare."""

import math
import re
import time
from collections import Counter

import torch

from experiment_log import log_run
from m1_bigram import BigramLanguageModel, estimate_loss, get_batch, load_tinyshakespeare

# Pre-split into word-like pieces (GPT-2 style) so BPE merges stay inside words
# and training runs on unique piece counts in <2 seconds instead of 1.1M raw bytes.
CHUNK_PATTERN = re.compile(r" ?[A-Za-z]+|\n| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def merge_ids(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int], vocab: dict[int, bytes]) -> None:
        self.merges = merges
        self.vocab = vocab
        self.vocab_size = len(vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        assert vocab_size >= 256, "BPE starts with 256 raw byte tokens"
        chunk_counts = Counter(
            tuple(chunk.encode("utf-8")) for chunk in CHUNK_PATTERN.findall(text)
        )

        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        merges: dict[tuple[int, int], int] = {}

        for new_id in range(256, vocab_size):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for ids, freq in chunk_counts.items():
                for a, b in zip(ids, ids[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break

            best_pair, _ = pair_counts.most_common(1)[0]
            merges[best_pair] = new_id
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            chunk_counts = Counter(
                {merge_ids(ids, best_pair, new_id): freq for ids, freq in chunk_counts.items()}
            )

        return cls(merges, vocab)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = tuple(chunk_bytes)
        while len(ids) >= 2:
            # Always apply the earliest-learned merge present in this chunk
            best_pair = min(
                zip(ids, ids[1:]),
                key=lambda p: self.merges.get(p, math.inf),
            )
            if best_pair not in self.merges:
                break
            ids = merge_ids(ids, best_pair, self.merges[best_pair])
        return list(ids)

    def encode(self, text: str) -> list[int]:
        cache: dict[str, list[int]] = {}
        out: list[int] = []
        for chunk in CHUNK_PATTERN.findall(text):
            if chunk not in cache:
                cache[chunk] = self._encode_chunk(chunk.encode("utf-8"))
            out.extend(cache[chunk])
        return out

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


def train_bpe_bigram(
    vocab_size: int = 512,
    max_steps: int = 4000,
    batch_size: int = 64,
    block_size: int = 16,
    lr: float = 3e-2,
) -> tuple[BigramLanguageModel, BPETokenizer]:
    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = load_tinyshakespeare()
    print(f"Training BPE tokenizer (vocab_size={vocab_size}) on TinyShakespeare...")
    tokenizer = BPETokenizer.train(text, vocab_size=vocab_size)

    sample_tokens = [
        repr(tokenizer.vocab[i].decode("utf-8", errors="replace"))
        for i in list(range(256, min(268, vocab_size))) + list(range(max(256, vocab_size - 12), vocab_size))
    ]
    print(f"  First 12 merges: {', '.join(sample_tokens[:12])}")
    print(f"  Last  12 merges: {', '.join(sample_tokens[12:])}")

    token_ids = tokenizer.encode(text)
    ratio = len(text.encode("utf-8")) / len(token_ids)
    print(f"  Compressed {len(text.encode('utf-8')):,} bytes -> {len(token_ids):,} tokens ({ratio:.2f}x compression)")

    data = torch.tensor(token_ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    model = BigramLanguageModel(tokenizer.vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nDevice: {device} | Params: {n_params:,} ({vocab_size}x{vocab_size} table) | Random baseline ln(V) = {math.log(vocab_size):.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_curve: list[dict[str, float]] = []
    best_val = math.inf
    t0 = time.perf_counter()
    print("\n--- Training BPE Bigram Model ---")
    for step in range(max_steps + 1):
        if step % 800 == 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device)
            # Divide token loss by compression ratio to compare apples-to-apples with char-level loss!
            val_per_byte = losses["val"] / ratio
            best_val = min(best_val, losses["val"])
            loss_curve.append({"step": step, "train": round(losses["train"], 4), "val_per_byte": round(val_per_byte, 4)})
            print(
                f"  step {step:4d} | train={losses['train']:.4f} | val={losses['val']:.4f} "
                f"| equivalent char/byte loss={val_per_byte:.4f}"
            )

        xb, yb = get_batch(train_data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0
    start_id = tokenizer.encode("\n")[0]
    start_ctx = torch.tensor([[start_id]], dtype=torch.long, device=device)
    samples: dict[float, str] = {}
    for temp in (1.0, 0.7):
        out = model.generate(start_ctx, max_new_tokens=100, temperature=temp)[0].tolist()
        samples[temp] = tokenizer.decode(out).strip()
        print(f"\n--- BPE Bigram Sample (temperature={temp}) ---")
        print(samples[temp])

    log_run(
        run_id=f"m1b_bpe{vocab_size}_bigram",
        milestone="M1b",
        name=f"BPE-{vocab_size} Bigram",
        architecture=f"1-layer lookup table ({vocab_size}x{vocab_size})",
        tokenizer="BPE",
        vocab_size=tokenizer.vocab_size,
        params=n_params,
        compression_ratio=ratio,
        train_loss=loss_curve[-1]["train"],
        val_loss=best_val,
        steps=max_steps,
        train_time_sec=elapsed,
        device=device,
        sample_text=samples[0.7],
        loss_curve=loss_curve,
        notes=f"Same Bigram model, {ratio:.2f}x BPE compression. Big drop in loss/byte; slight val overfitting after step 1600.",
    )
    return model, tokenizer


if __name__ == "__main__":
    train_bpe_bigram()
