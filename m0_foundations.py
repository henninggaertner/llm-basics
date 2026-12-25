"""Milestone 0: Tensor Geometry, Autograd, and the 5-Line Training Loop."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def demo_tensor_geometry() -> None:
    print("=== 1. Tensor Geometry: ndim vs shape, Broadcasting, and Matmul ===")

    scalar = torch.tensor(3.14)
    vector = torch.tensor([1.0, 2.0, 3.0])
    matrix = torch.zeros(2, 3)
    batch_seq = torch.randn(2, 4, 8)  # (B=2 sequences, T=4 tokens, C=8 channels)

    for name, t in [
        ("scalar", scalar),
        ("vector", vector),
        ("matrix", matrix),
        ("batch_seq (B,T,C)", batch_seq),
    ]:
        print(f"  {name:18s} | ndim={t.ndim} | shape={tuple(t.shape)}")

    # Elementwise vs Broadcasting
    doubled = batch_seq * 2.0  # elementwise: same shape (2, 4, 8)
    bias = torch.ones(8)       # shape (C,) -> right-aligned to (1, 1, 8)
    shifted = batch_seq + bias

    pos_scale = torch.linspace(0.5, 2.0, steps=4).view(1, 4, 1)  # (1, T, 1)
    scaled = batch_seq * pos_scale

    print(f"\n  elementwise (2,4,8) * 2.0      -> {tuple(doubled.shape)}")
    print(f"  broadcast   (2,4,8) + (8,)     -> {tuple(shifted.shape)}")
    print(f"  broadcast   (2,4,8) * (1,4,1)  -> {tuple(scaled.shape)}")

    # Matmul projects only the last dimension independently for every (B, T) token
    W = torch.randn(8, 16)
    projected = batch_seq @ W  # (2, 4, 8) @ (8, 16) -> (2, 4, 16)
    print(f"  matmul      (2,4,8) @ (8,16)   -> {tuple(projected.shape)}")

    # Verify token (b=1, t=2) matches a standalone vector-matrix multiply
    single_token = batch_seq[1, 2] @ W
    assert torch.allclose(projected[1, 2], single_token, atol=1e-5)
    print("  verified: batched matmul equals applying @ W to each token vector.")


def demo_autograd() -> None:
    print("\n=== 2. Autograd: .backward() vs Chain Rule vs Finite Differences ===")

    x = torch.tensor(3.0)
    target = torch.tensor(10.0)
    w = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)

    # Forward pass builds a dynamic computational graph
    y = w * x + b
    loss = (y - target) ** 2
    loss.backward()

    # Hand-derived chain rule: dL/dy = 2*(y - target), dL/dw = dL/dy * x, dL/db = dL/dy * 1
    dL_dy = 2.0 * (y.item() - target.item())
    manual_dw = dL_dy * x.item()
    manual_db = dL_dy * 1.0

    # Numerical check: nudge w by +/- eps and measure slope of loss
    eps = 1e-4
    def f_loss(w_val: float, b_val: float) -> float:
        return ((w_val * x.item() + b_val) - target.item()) ** 2

    num_dw = (f_loss(w.item() + eps, b.item()) - f_loss(w.item() - eps, b.item())) / (2 * eps)
    num_db = (f_loss(w.item(), b.item() + eps) - f_loss(w.item(), b.item() - eps)) / (2 * eps)

    print(f"  y={y.item():.2f}, target={target.item():.2f}, loss={loss.item():.2f}")
    print(f"  w.grad: autograd={w.grad.item():7.3f} | chain_rule={manual_dw:7.3f} | numeric={num_dw:7.3f}")
    print(f"  b.grad: autograd={b.grad.item():7.3f} | chain_rule={manual_db:7.3f} | numeric={num_db:7.3f}")
    assert math.isclose(w.grad.item(), manual_dw, rel_tol=1e-5)
    assert math.isclose(w.grad.item(), num_dw, rel_tol=1e-3)

    # Why zero_grad() exists: PyTorch accumulates gradients across backward calls
    loss2 = ((w * x + b) - target) ** 2
    loss2.backward()
    print(f"  after 2nd backward() WITHOUT zero_grad: w.grad={w.grad.item():.3f} (doubled!)")


def make_spiral_dataset(n_per_class: int = 100, n_classes: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(42)
    xs, ys = [], []
    for c in range(n_classes):
        r = torch.linspace(0.15, 1.0, n_per_class)
        theta = torch.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + 0.25 * torch.randn(n_per_class, generator=g)
        xs.append(torch.stack([r * torch.sin(theta), r * torch.cos(theta)], dim=1))
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 32, n_classes: int = 3) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return self.fc2(h)  # raw unnormalized scores ("logits")


def demo_training_loop() -> None:
    print("\n=== 3. Cross-Entropy ('Surprise') & the 5-Line Training Loop ===")
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  running on device: {device}")

    X, y = make_spiral_dataset()
    X, y = X.to(device), y.to(device)
    model = TinyMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-2)

    # Inspect sample 0 before training: logits -> softmax -> -log(p_correct)
    with torch.no_grad():
        logits0 = model(X[:1])
        probs0 = F.softmax(logits0, dim=-1)
        target0 = y[0].item()
        manual_ce = -torch.log(probs0[0, target0]).item()
        torch_ce = F.cross_entropy(logits0, y[:1]).item()
        print(f"  sample 0 before training (true class={target0}):")
        print(f"    logits={logits0[0].tolist()}")
        print(f"    probs ={[round(p, 3) for p in probs0[0].tolist()]}")
        print(f"    -log(p_true)={manual_ce:.4f} | F.cross_entropy={torch_ce:.4f} (random 3-class ~= ln(3)={math.log(3):.4f})")

    # Canonical 5-step PyTorch training loop
    for step in range(301):
        logits = model(X)                            # 1. forward pass
        loss = F.cross_entropy(logits, y)            # 2. measure surprise
        optimizer.zero_grad(set_to_none=True)        # 3. clear old gradients
        loss.backward()                              # 4. backprop new gradients
        optimizer.step()                             # 5. nudge weights downhill

        if step % 60 == 0:
            acc = (logits.argmax(dim=-1) == y).float().mean().item()
            print(f"  step {step:3d} | loss={loss.item():.4f} | acc={acc * 100:5.1f}%")

    with torch.no_grad():
        probs_after = F.softmax(model(X[:1]), dim=-1)[0].tolist()
        print(f"  sample 0 probs after training (true class={y[0].item()}): {[round(p, 3) for p in probs_after]}")


if __name__ == "__main__":
    demo_tensor_geometry()
    demo_autograd()
    demo_training_loop()
