"""Shared constants, seeding, paths and small I/O helpers."""
import os

# Must be set before CUDA is initialised so cuBLAS can run deterministically.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import random
from pathlib import Path

import numpy as np
import torch

SEED = 2026
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "results.json"

EOS = 0        # end-of-completion byte
PAD = 1        # padding byte (never appears in ASCII text, always masked)
VOCAB = 256
CTX = 128      # context length
MAX_NEW = 64   # generation cap: min(MAX_NEW, CTX - len(prompt))


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generator(device="cpu", seed: int = SEED) -> torch.Generator:
    """Dedicated generator, seeded immediately before a task that needs fixed sampling."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup(deterministic: bool = True) -> torch.device:
    set_seed(SEED)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for d in (DATA_DIR, CKPT_DIR, RESULTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return get_device()


def encode(s: str) -> list:
    return list(s.encode("latin-1"))


def decode(b) -> str:
    return bytes(int(x) for x in b).decode("latin-1")


def write_jsonl(path, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_results() -> dict:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text())
    return {}


def update_results(key: str, value) -> None:
    """Merge one section into results/results.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = load_results()
    res[key] = value
    RESULTS_JSON.write_text(json.dumps(res, indent=2))


def save_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())
