"""Tiny experiment logger that saves JSON and injects live runs into visuals/shakespeare_progress.html."""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RESULTS_JSON = Path("experiments/results.json")
PROGRESS_HTML = Path("visuals/shakespeare_progress.html")
DATA_BLOCK_RE = re.compile(
    r"(/\* SHAKESPEARE_DATA_START \*/).*?(/\* SHAKESPEARE_DATA_END \*/)",
    re.DOTALL,
)


def load_runs() -> list[dict[str, Any]]:
    if not RESULTS_JSON.exists():
        return []
    return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))


def save_runs(runs: list[dict[str, Any]]) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(runs, indent=2)
    RESULTS_JSON.write_text(payload + "\n", encoding="utf-8")

    if PROGRESS_HTML.exists():
        html = PROGRESS_HTML.read_text(encoding="utf-8")
        # Escape </script> defensively so generated text can never break the inline script tag
        safe_payload = payload.replace("</", "<\\/")
        updated, count = DATA_BLOCK_RE.subn(
            lambda m: f"{m.group(1)}\nconst RUNS = {safe_payload};\n{m.group(2)}",
            html,
            count=1,
        )
        if count == 1:
            PROGRESS_HTML.write_text(updated, encoding="utf-8")


def log_run(
    run_id: str,
    milestone: str,
    name: str,
    architecture: str,
    tokenizer: str,
    vocab_size: int,
    params: int,
    compression_ratio: float,
    train_loss: float,
    val_loss: float,
    steps: int,
    train_time_sec: float,
    device: str,
    sample_text: str,
    loss_curve: list[dict[str, float]],
    notes: str = "",
) -> dict[str, Any]:
    val_loss_per_byte = val_loss / compression_ratio
    entry = {
        "id": run_id,
        "milestone": milestone,
        "name": name,
        "architecture": architecture,
        "tokenizer": tokenizer,
        "vocab_size": vocab_size,
        "params": params,
        "compression_ratio": round(compression_ratio, 3),
        "train_loss": round(train_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_loss_per_byte": round(val_loss_per_byte, 4),
        "bpb": round(val_loss_per_byte / math.log(2), 4),
        "steps": steps,
        "train_time_sec": round(train_time_sec, 2),
        "device": device,
        "sample_text": sample_text.strip(),
        "loss_curve": loss_curve,
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    runs = [r for r in load_runs() if r["id"] != run_id]
    runs.append(entry)
    save_runs(runs)
    return entry
