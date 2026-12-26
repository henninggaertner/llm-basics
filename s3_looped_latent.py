"""Stage 3: Looped Reasoning in Latent Space (Recurrent-Depth Transformer).

Iso-parameter head-to-head on Multi-Hop Graph Reachability (Parallel BFS):
  - Input: N=10 graph nodes (one token per node). Each node's input vector encodes
    its node identity, its incoming edges (adjacency row), and whether it is `src`.
  - Why this is pure Q, K, V reasoning:
      * Each loop of Core runs Self-Attention (each node Queries its incoming
        neighbors' Keys to read their reachability Values) + SwiGLU MLP (updates
        its own latent reachability state).
      * 1 loop of Core == 1 hop of BFS!
  - Head-to-head (exact same parameter count: 3 Transformer blocks each):
      1. Fixed-Depth Modern Transformer (3 distinct blocks) -> hard wall at ~3 hops
      2. Looped Latent Transformer: Prelude (1L) -> [Shared Core(state + h) x R] -> Coda (1L)
         - Input injection: Core(RMSNorm(state + h)) anchors every loop to the graph
         - Random training depth R with Truncated BPTT (last k=3 loops)
         - Depth extrapolation: trained ONLY on 1-3 hop chains, tested on 4-7 hop
           chains by cranking R_test up to 12 at inference!
         - Logit Lens per loop + Cosine-Similarity Early Exit on an unseen 6-hop chain
"""

from __future__ import annotations

import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from m4_modern_gpt import RMSNorm, SwiGLU

# ---------------------------------------------------------------------------
# 1. Multi-Hop Graph Reachability Generator (N=10 nodes: A..J)
# ---------------------------------------------------------------------------
NUM_NODES = 10
NODE_NAMES = [chr(ord("A") + i) for i in range(NUM_NODES)]


def bfs_distances(edges: list[tuple[int, int]], src: int) -> list[int]:
    """Shortest directed hop distance from src to each node (-1 if unreachable)."""
    adj: dict[int, list[int]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    dist = [-1] * NUM_NODES
    dist[src] = 0
    frontier = [src]
    d = 0
    while frontier:
        d += 1
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                if dist[v] == -1:
                    dist[v] = d
                    nxt.append(v)
        frontier = nxt
    return dist


def generate_graph_example(
    chain_len: int,
    num_edges: int = 9,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Generate a directed graph with a chain of `chain_len` hops from `src`.

    Distractor edges are placed strictly inside the unreachable component (and as
    backward edges inside the chain) so degree statistics cannot leak reachability.
    Returns:
      node_feats: (NUM_NODES, NUM_NODES + 1) float tensor [incoming_adj_row, is_src]
      labels:     (NUM_NODES,) long tensor (1 if reachable from src, else 0)
      dists:      list[int] exact hop distance from src (-1 if unreachable)
    """
    r = rng or random
    assert 1 <= chain_len <= NUM_NODES - 2

    nodes = list(range(NUM_NODES))
    r.shuffle(nodes)
    chain = nodes[: chain_len + 1]
    src = chain[0]
    unreachable = nodes[chain_len + 1 :]

    edges: list[tuple[int, int]] = [(chain[i], chain[i + 1]) for i in range(chain_len)]
    used = set(edges)

    # Distractor edges inside unreachable component + backward edges inside chain
    candidates: list[tuple[int, int]] = []
    for u in unreachable:
        for v in unreachable:
            if u != v and (u, v) not in used:
                candidates.append((u, v))
    for i in range(len(chain)):
        for j in range(i):
            if (chain[i], chain[j]) not in used:
                candidates.append((chain[i], chain[j]))
    r.shuffle(candidates)
    for e in candidates:
        if len(edges) >= num_edges:
            break
        edges.append(e)

    dists = bfs_distances(edges, src)
    labels = torch.tensor([1 if d >= 0 else 0 for d in dists], dtype=torch.long)

    # Node feature i: incoming adjacency row (1.0 at col u if edge u -> i exists) + is_src flag
    feats = torch.zeros(NUM_NODES, NUM_NODES + 1, dtype=torch.float32)
    for u, v in edges:
        feats[v, u] = 1.0
    feats[src, NUM_NODES] = 1.0
    return feats, labels, dists


def sample_batch(
    batch_size: int,
    chain_choices: list[int],
    device: str,
    rng: random.Random | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r = rng or random
    xs, ys = [], []
    for _ in range(batch_size):
        f, y, _ = generate_graph_example(r.choice(chain_choices), rng=r)
        xs.append(f)
        ys.append(y)
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


def make_eval_set(
    chain_lens: tuple[int, ...], per_len: int = 128, seed: int = 99
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    xs, ys, ds = [], [], []
    for cl in chain_lens:
        for _ in range(per_len):
            f, y, d = generate_graph_example(cl, rng=rng)
            xs.append(f)
            ys.append(y)
            ds.append(d)
    return torch.stack(xs), torch.stack(ys), torch.tensor(ds, dtype=torch.long)


# ---------------------------------------------------------------------------
# 2. Modern Transformer Block (RMSNorm + Multi-Head QKV Attention + SwiGLU)
# ---------------------------------------------------------------------------
class ModernGraphBlock(nn.Module):
    """Pre-RMSNorm Self-Attention (Q, K, V) + SwiGLU MLP over the N node tokens."""

    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.norm1 = RMSNorm(n_embd)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.norm2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).split(C, dim=-1)
        q = q.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_head, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(B, N, C))
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# 3. Iso-Parameter Models: Fixed 3L Baseline vs. Looped Latent (1 + 1xR + 1)
# ---------------------------------------------------------------------------
class FixedModernGraphNet(nn.Module):
    """Fixed-depth 3-layer Modern Transformer (cannot extrapolate past ~3 hops)."""

    def __init__(self, n_embd: int = 64, n_head: int = 4, n_layer: int = 3) -> None:
        super().__init__()
        self.node_emb = nn.Embedding(NUM_NODES, n_embd)
        self.in_proj = nn.Linear(NUM_NODES + 1, n_embd)
        self.blocks = nn.ModuleList([ModernGraphBlock(n_embd, n_head) for _ in range(n_layer)])
        self.norm_f = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, 2, bias=False)
        self.register_buffer("node_ids", torch.arange(NUM_NODES), persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, feats: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.in_proj(feats) + self.node_emb(self.node_ids)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm_f(x))
        loss = (
            F.cross_entropy(logits.reshape(-1, 2), targets.reshape(-1))
            if targets is not None
            else None
        )
        return logits, loss


class LoopedLatentGraphNet(nn.Module):
    """Recurrent-Depth Transformer: Linear Prelude -> [Shared Core(norm(state + h)) x R] -> Linear Coda.

    - 3x FEWER parameters than FixedModernGraphNet(n_layer=3) (1 shared block vs 3!)
    - Keeping Prelude & Coda purely linear (no attention) forces 100% of multi-hop
      message passing to live inside the shared `Core` block -> true BFS induction!
    - Input injection: RMSNorm(state + h) anchors every loop to the graph without drift
    - Truncated BPTT: only the last `tbptt_k` loops keep gradients during training (O(k) VRAM)
    """

    def __init__(self, n_embd: int = 64, n_head: int = 4, tbptt_k: int = 4) -> None:
        super().__init__()
        self.tbptt_k = tbptt_k
        self.node_emb = nn.Embedding(NUM_NODES, n_embd)
        self.in_proj = nn.Linear(NUM_NODES + 1, n_embd)
        self.in_norm = RMSNorm(n_embd)
        self.core = ModernGraphBlock(n_embd, n_head)
        self.norm_f = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, 2, bias=False)
        self.register_buffer("node_ids", torch.arange(NUM_NODES), persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _encode(self, feats: torch.Tensor) -> torch.Tensor:
        return self.in_proj(feats) + self.node_emb(self.node_ids)

    def _decode(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm_f(state))

    def forward(
        self,
        feats: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self._encode(feats)
        state = torch.zeros_like(h)

        # Truncated BPTT: early loops run under no_grad -> constant O(tbptt_k) VRAM
        no_grad_loops = max(0, n_loops - self.tbptt_k) if self.training else 0
        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    state = self.core(self.in_norm(state + h))
            state = state.detach()

        for _ in range(n_loops - no_grad_loops):
            state = self.core(self.in_norm(state + h))

        logits = self._decode(state)
        loss = (
            F.cross_entropy(logits.reshape(-1, 2), targets.reshape(-1))
            if targets is not None
            else None
        )
        return logits, loss

    @torch.no_grad()
    def trace_loops(
        self, feats: torch.Tensor, max_loops: int = 12, early_exit_cos: float = 0.995
    ) -> list[dict]:
        """Logit Lens P(reachable) per node + cosine-similarity convergence at every loop."""
        self.eval()
        h = self._encode(feats)
        state = torch.zeros_like(h)
        trace: list[dict] = []
        exited_at: int | None = None

        for r in range(1, max_loops + 1):
            prev = state.clone()
            state = self.core(self.in_norm(state + h))
            cos_sim = (
                F.cosine_similarity(prev, state, dim=-1).mean().item()
                if r > 1
                else 0.0
            )
            probs = F.softmax(self._decode(state), dim=-1)[0, :, 1].tolist()
            if exited_at is None and r > 1 and cos_sim >= early_exit_cos:
                exited_at = r
            trace.append({
                "loop": r,
                "probs": probs,
                "cos_sim": cos_sim,
                "early_exit": exited_at == r,
            })
        self.train()
        return trace


# ---------------------------------------------------------------------------
# 4. Evaluation & Head-to-Head Training
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_by_hop_distance(
    model: nn.Module,
    eval_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: str,
    n_loops: int | None = None,
) -> dict[str, float]:
    model.eval()
    x, y, dists = (t.to(device) for t in eval_data)
    logits, _ = model(x, n_loops=n_loops) if n_loops is not None else model(x)
    correct = (logits.argmax(dim=-1) == y).float()

    metrics: dict[str, float] = {}
    for d in (1, 2, 3, 4, 5, 6, 7):
        mask = dists == d
        if mask.any():
            metrics[f"{d}-hop"] = correct[mask].mean().item()
    metrics["Unreach"] = correct[dists == -1].mean().item()
    model.train()
    return metrics


def _cosine_lr(step: int, total_steps: int, max_lr: float, warmup: int = 80) -> float:
    if step <= warmup:
        return max_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return max_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


def train_and_compare(
    steps: int = 2000,
    batch_size: int = 64,
    n_embd: int = 64,
    n_head: int = 4,
    lr: float = 3e-3,
    train_chains: tuple[int, ...] = (1, 2, 3, 4),
    train_loop_range: tuple[int, int] = (4, 6),
    tbptt_k: int = 4,
    seed: int = 1337,
) -> tuple[FixedModernGraphNet, LoopedLatentGraphNet]:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eval_data = make_eval_set(chain_lens=(1, 2, 3, 4, 5, 6, 7), per_len=128, seed=99)

    fixed = FixedModernGraphNet(n_embd=n_embd, n_head=n_head, n_layer=3).to(device)
    looped = LoopedLatentGraphNet(n_embd=n_embd, n_head=n_head, tbptt_k=tbptt_k).to(device)

    fixed_p = sum(p.numel() for p in fixed.parameters())
    looped_p = sum(p.numel() for p in looped.parameters())

    print("=== Stage 3: Looped Latent Reasoning on Multi-Hop Graph Reachability ===")
    print(f"Device: {device} | Steps: {steps} | Train chains: 1-4 hops | OOD test chains: 5-7 hops")
    print(f"Fixed 3L Modern Transformer: {fixed_p:,} params")
    print(f"Looped Latent (1 shared Core): {looped_p:,} params ({fixed_p/looped_p:.1f}x FEWER params!)\n")

    # 1. Train Fixed 3L Baseline
    opt_fixed = torch.optim.AdamW(fixed.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    print("--- Training Fixed 3-Layer Baseline (1-4 hops only) ---")
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in opt_fixed.param_groups:
            pg["lr"] = cur_lr
        xb, yb = sample_batch(batch_size, list(train_chains), device, rng=rng)
        _, loss = fixed(xb, yb)
        opt_fixed.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fixed.parameters(), 1.0)
        opt_fixed.step()
        if step % (steps // 4) == 0 or step == steps:
            m = eval_by_hop_distance(fixed, eval_data, device)
            id_acc = sum(m[f"{d}-hop"] for d in (1, 2, 3, 4)) / 4
            ood_acc = sum(m[f"{d}-hop"] for d in (5, 6, 7)) / 3
            print(
                f"  step {step:4d} | loss={loss.item():.4f} | ID(1-4)={id_acc*100:5.1f}% "
                f"| OOD(5-7)={ood_acc*100:5.1f}% | Unreach={m['Unreach']*100:5.1f}% | {time.perf_counter()-t0:4.1f}s"
            )

    # 2. Train Looped Latent Transformer (random R in [4..6], TBPTT k=4)
    opt_looped = torch.optim.AdamW(looped.parameters(), lr=lr, weight_decay=0.01)
    t1 = time.perf_counter()
    r_lo, r_hi = train_loop_range
    print(f"\n--- Training Looped Latent Transformer (random R in [{r_lo}..{r_hi}], TBPTT k={tbptt_k}) ---")
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in opt_looped.param_groups:
            pg["lr"] = cur_lr
        xb, yb = sample_batch(batch_size, list(train_chains), device, rng=rng)
        r_loops = rng.randint(r_lo, r_hi)
        _, loss = looped(xb, yb, n_loops=r_loops)
        opt_looped.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(looped.parameters(), 1.0)
        opt_looped.step()
        if step % (steps // 4) == 0 or step == steps:
            m = eval_by_hop_distance(looped, eval_data, device, n_loops=8)
            id_acc = sum(m[f"{d}-hop"] for d in (1, 2, 3, 4)) / 4
            ood_acc = sum(m[f"{d}-hop"] for d in (5, 6, 7)) / 3
            print(
                f"  step {step:4d} | loss={loss.item():.4f} | R=8 ID(1-4)={id_acc*100:5.1f}% "
                f"| OOD(5-7)={ood_acc*100:5.1f}% | Unreach={m['Unreach']*100:5.1f}% | {time.perf_counter()-t1:4.1f}s"
            )

    # 3. Depth Extrapolation Table
    cols = ["1-hop", "2-hop", "3-hop", "4-hop", "5-hop", "6-hop", "7-hop", "Unreach"]
    print("\n=== Depth Extrapolation Table (Trained on 1-4 Hops Only!) ===")
    header = "Model / Loops      | " + " | ".join(f"{c:>7}" for c in cols)
    print(header)
    print("-" * len(header))

    mf = eval_by_hop_distance(fixed, eval_data, device)
    print("Fixed 3L Baseline  | " + " | ".join(f"{mf[c]*100:6.1f}%" for c in cols))

    for r_test in (1, 2, 3, 4, 6, 8, 12):
        ml = eval_by_hop_distance(looped, eval_data, device, n_loops=r_test)
        print(f"Looped (R={r_test:2d})      | " + " | ".join(f"{ml[c]*100:6.1f}%" for c in cols))

    # 4. Logit Lens Wavefront + Early Exit on an unseen 6-hop chain
    print("\n=== Logit Lens Wavefront on an Unseen 6-Hop Chain (Never Seen in Training!) ===")
    demo_rng = random.Random(2026)
    feats, _, dists = generate_graph_example(chain_len=6, rng=demo_rng)
    chain_nodes = [dists.index(d) for d in range(7)]
    unreach_node = dists.index(-1)
    shown = chain_nodes[1:] + [unreach_node]
    path_str = " -> ".join(NODE_NAMES[n] for n in chain_nodes)
    print(f"True 6-hop path: {path_str}   (unreachable sample: {NODE_NAMES[unreach_node]})\n")

    trace = looped.trace_loops(feats.unsqueeze(0).to(device), max_loops=12)
    col_hdr = "  Loop | " + " | ".join(
        f"h{i+1}({NODE_NAMES[n]})" for i, n in enumerate(chain_nodes[1:])
    ) + f" | X({NODE_NAMES[unreach_node]}) |  cos_sim"
    print(col_hdr)
    print("  " + "-" * (len(col_hdr) - 2))
    for row_t in trace:
        vals = " | ".join(f"{row_t['probs'][n]*100:4.0f}%" for n in shown)
        mark = " <-- EARLY EXIT" if row_t["early_exit"] else ""
        print(f"  R={row_t['loop']:2d} | {vals} | {row_t['cos_sim']:7.4f}{mark}")

    return fixed, looped


if __name__ == "__main__":
    train_and_compare()
