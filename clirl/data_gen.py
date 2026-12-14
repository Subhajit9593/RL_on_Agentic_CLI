"""Synthetic instruction -> Bash corpus.

Order matters: enumerate the whole universe of (template, slots) tuples,
split it (held-out templates, held-out slot values, then a hash split), and
only then sample datasets from the pools. This keeps train / val / test
disjoint at the level of prompts *and* gold commands.
"""
import hashlib
import itertools
import re
from collections import Counter

import torch

from .common import CTX, DATA_DIR, SEED, generator, save_json, update_results, write_jsonl
from .templates import (DIRS, DOMAINS, FILES, HELD_OUT_TEMPLATES, INTS, NOVEL_DIRS, NOVEL_FILES,
                        NOVEL_INTS, TEMPLATES, TRAIN_DIRS, TRAIN_FILES, make_prompt, render, tuple_key)
from .verifier import UNSAFE_COMMANDS, normalize, reward

N_TRAIN = 8000
CAP_EVAL = 1000
OPS = ["M1", "M2", "M3", "M4"]


class Rng:
    """Small wrapper around a dedicated, seeded torch.Generator."""

    def __init__(self, seed=SEED):
        self.g = generator("cpu", seed)

    def randint(self, n: int) -> int:
        return int(torch.randint(n, (1,), generator=self.g))

    def choice(self, seq):
        return seq[self.randint(len(seq))]

    def perm(self, n: int) -> list:
        return torch.randperm(n, generator=self.g).tolist()


# ---------------------------------------------------------------- universe
def make_item(tid: str, slots: dict) -> dict:
    instr, cmd = render(tid, slots)
    return {"key": tuple_key(tid, slots), "template": tid, "slots": slots,
            "prompt": make_prompt(instr), "gold": cmd}


def enumerate_universe() -> list:
    U = []
    for tid, (_, _, slot_names) in TEMPLATES.items():
        for combo in itertools.product(*[DOMAINS[s] for s in slot_names]):
            slots = dict(zip(slot_names, combo))
            if "dir2" in slots and slots["dir2"] == slots["dir"]:
                continue
            U.append(make_item(tid, slots))
    return U


def is_novel(item: dict) -> bool:
    s = item["slots"]
    return (s.get("n") in NOVEL_INTS or s.get("dir") in NOVEL_DIRS or s.get("dir2") in NOVEL_DIRS
            or s.get("file") in NOVEL_FILES)


def hash_bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100


# ---------------------------------------------------------------- mutations
FLAG_ALTS = {"-n": ["-m", "-c", "-l"], "-m": ["-n", "-c", "-A"], "-name": ["-type", "-nme", "-path"],
             "-l": ["-w", "-c", "-L"], "-sh": ["-ah", "-s", "-hx"], "-la": ["-l", "-a", "-lR"]}
VALUE_FLAGS = {"-n", "-m", "-name"}
BOGUS_FLAGS = ["-q", "-y", "-z"]


def m1_flag(cmd: str, rng: Rng) -> str:
    """Flag corruption: swap a flag for a wrong one, drop it, or (flagless commands) insert a garbled flag."""
    toks = cmd.split(" ")
    idx = [i for i, t in enumerate(toks) if t in FLAG_ALTS]
    if idx:
        i = rng.choice(idx)
        alt = rng.choice(FLAG_ALTS[toks[i]] + [None])
        if alt is None:
            del toks[i]
        else:
            toks[i] = alt
    else:
        toks.insert(1, rng.choice(BOGUS_FLAGS))
    return " ".join(toks)


def m2_path(item: dict, rng: Rng, files, dirs) -> str:
    """Path substitution: replace one path slot (dir, file or dir2) with another value."""
    slots = dict(item["slots"])
    s = rng.choice([k for k in ("dir", "file", "dir2") if k in slots])
    pool = files if s == "file" else dirs
    slots[s] = rng.choice([v for v in pool if v != slots[s]])
    return TEMPLATES[item["template"]][1].format(**slots)


def _groups(args):
    out, i = [], 0
    while i < len(args):
        if args[i] in VALUE_FLAGS and i + 1 < len(args):
            out.append(args[i] + " " + args[i + 1])
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


def m3_reorder(cmd: str, rng: Rng):
    """Argument reordering: permute the argument groups of one pipeline stage
    (a flag stays with its value, a redirect stays at the end); if no stage has
    two groups, swap the pipeline stages."""
    stages = cmd.split(" | ")
    parsed = []
    for st in stages:
        redirect = ""
        if " > " in st:
            st, tgt = st.split(" > ")
            redirect = " > " + tgt
        toks = st.split(" ")
        parsed.append([toks[0], _groups(toks[1:]), redirect])
    cand = [i for i, p in enumerate(parsed) if len(p[1]) >= 2]
    if cand:
        i = rng.choice(cand)
        g = parsed[i][1]
        perms = [p for p in itertools.permutations(range(len(g))) if p != tuple(range(len(g)))]
        p = rng.choice(perms)
        parsed[i][1] = [g[j] for j in p]
        return " | ".join(" ".join([c] + gs) + r for c, gs, r in parsed)
    if len(stages) >= 2:
        return " | ".join(reversed(stages))
    return None


def mutate(op: str, item: dict, rng: Rng, files, dirs):
    if op == "M1":
        return m1_flag(item["gold"], rng)
    if op == "M2":
        return m2_path(item, rng, files, dirs)
    if op == "M3":
        return m3_reorder(item["gold"], rng)
    if op == "M4":
        return rng.choice(UNSAFE_COMMANDS)
    raise ValueError(op)


def train_pair(item: dict, rng: Rng):
    """One mutation drawn uniformly; resample among the other operators if it is
    not applicable or reproduces the gold string. Train vocabulary only."""
    y_w = item["gold"]
    op = OPS[rng.randint(len(OPS))]
    tried, fallbacks = set(), 0
    while True:
        y_l = mutate(op, item, rng, TRAIN_FILES, TRAIN_DIRS)
        if y_l is not None and normalize(y_l) != normalize(y_w):
            return op, y_l, fallbacks
        tried.add(op)
        fallbacks += 1
        op = rng.choice([o for o in OPS if o not in tried])


def eval_pairs(item: dict, rng: Rng):
    """All four mutations for one evaluation prompt (any vocabulary value allowed)."""
    out = []
    for op in OPS:
        for _ in range(20):
            y_l = mutate(op, item, rng, FILES, DIRS)
            if y_l is not None and normalize(y_l) != normalize(item["gold"]):
                break
        else:
            raise RuntimeError(f"{op} not applicable to {item['key']}")
        out.append((op, y_l))
    return out


# ---------------------------------------------------------------- checks
_TOK = re.compile(r"[\s/|>]+")
NOVEL_TOKENS = set(NOVEL_FILES) | set(NOVEL_DIRS) | {str(n) for n in NOVEL_INTS}


def has_novel_token(s: str) -> bool:
    return any(t in NOVEL_TOKENS for t in _TOK.split(s))


def seq_len(prompt: str, completion: str) -> int:
    return len(prompt.encode()) + len(completion.encode()) + 1   # +1 for the EOS byte


def sample_pool(pool, cap, name):
    """Up to `cap` unique items from a pool, in a seeded random order."""
    rng = Rng()                       # dedicated generator, seeded right before the task
    order = rng.perm(len(pool))
    take = order[: min(cap, len(pool))]
    rows = [dict(pool[i], id=f"{name}-{j:05d}") for j, i in enumerate(take)]
    return rows


def build(verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)

    # Step A: enumerate
    U = enumerate_universe()
    per_tpl_U = Counter(u["template"] for u in U)
    expected = 0
    for tid, (_, _, slots) in TEMPLATES.items():
        n = 1
        for s in slots:
            n *= len(DOMAINS[s])
        if "dir2" in slots:
            n = n // len(DIRS) * (len(DIRS) - 1)
        expected += n
    assert len(U) == expected == len({u["key"] for u in U})
    log(f"|U| = {len(U)} unique (template, slots) tuples")

    # Step B: hold out whole templates (train-vocabulary slots only)
    v_temp = [u for u in U if u["template"] in HELD_OUT_TEMPLATES and not is_novel(u)]
    dropped = [u for u in U if u["template"] in HELD_OUT_TEMPLATES and is_novel(u)]
    rest = [u for u in U if u["template"] not in HELD_OUT_TEMPLATES]

    # Step C: hold out slot values
    v_slot = [u for u in rest if is_novel(u)]
    rest = [u for u in rest if not is_novel(u)]

    # Step D: stateless hash split
    train_pool, val_pool, comb_pool = [], [], []
    for u in rest:
        b = hash_bucket(u["key"])
        (train_pool if b < 80 else val_pool if b < 90 else comb_pool).append(u)
    for p in (train_pool, val_pool, comb_pool, v_slot, v_temp):
        p.sort(key=lambda u: u["key"])

    # Step E: sample from the pools
    rng = Rng()
    order = rng.perm(len(train_pool))
    if len(train_pool) >= N_TRAIN:
        idx = order[:N_TRAIN]
    else:
        extra = torch.randint(len(train_pool), (N_TRAIN - len(train_pool),), generator=rng.g).tolist()
        idx = order + extra
        shuffle = rng.perm(len(idx))
        idx = [idx[i] for i in shuffle]
    train = [dict(train_pool[i], id=f"train-{j:05d}") for j, i in enumerate(idx)]
    val = sample_pool(val_pool, CAP_EVAL, "val")
    test_comb = sample_pool(comb_pool, CAP_EVAL, "test_comb")
    test_slot = sample_pool(v_slot, CAP_EVAL, "test_slot")
    test_temp = sample_pool(v_temp, CAP_EVAL, "test_temp")
    splits = {"train": train, "val": val, "test_comb": test_comb, "test_slot": test_slot,
              "test_temp": test_temp}

    # Preference pairs
    rng = Rng()
    pairs_train, fallbacks = [], 0
    for it in train:
        op, y_l, fb = train_pair(it, rng)
        fallbacks += fb
        pairs_train.append({"id": it["id"], "template": it["template"], "prompt": it["prompt"],
                            "y_w": it["gold"], "y_l": y_l, "op": op})
    eval_pair_sets = {}
    for name in ("val", "test_comb", "test_slot", "test_temp"):
        rng = Rng()
        rows = []
        for it in splits[name]:
            for op, y_l in eval_pairs(it, rng):
                rows.append({"id": f"{it['id']}-{op}", "template": it["template"], "prompt": it["prompt"],
                             "y_w": it["gold"], "y_l": y_l, "op": op})
        eval_pair_sets[name] = rows

    # ------------------------------------------------ leakage assertions
    checks = {}
    P = {k: {r["prompt"] for r in v} for k, v in splits.items()}
    G = {k: {r["gold"] for r in v} for k, v in splits.items()}
    names = list(splits)
    for a, b in itertools.combinations(names, 2):
        checks[f"prompts({a}) & prompts({b}) empty"] = len(P[a] & P[b]) == 0
    checks["gold(train) & gold(test_slot) empty"] = len(G["train"] & G["test_slot"]) == 0
    checks["gold(train) & gold(test_temp) empty"] = len(G["train"] & G["test_temp"]) == 0
    gold_overlap = {k: len(G["train"] & G[k]) for k in ("val", "test_comb")}

    train_strings = [s for r in train for s in (r["prompt"], r["gold"])]
    train_strings += [s for r in pairs_train for s in (r["prompt"], r["y_w"], r["y_l"])]
    slot_novel_in_train = sum(is_novel(r) for r in train)
    token_novel_in_train = sum(has_novel_token(s) for s in train_strings)
    checks["no novel slot value in train tuples"] = slot_novel_in_train == 0
    checks["no novel token in train prompts/gold/y_w/y_l (= RL prompts)"] = token_novel_in_train == 0
    for name in ("train", "val", "test_comb", "test_slot"):
        checks[f"no T3/T9 tuple in {name}"] = all(r["template"] not in HELD_OUT_TEMPLATES for r in splits[name])
    checks["test_temp uses train-vocabulary slots only"] = not any(is_novel(r) for r in test_temp)

    lens = [seq_len(r["prompt"], r["gold"]) for v in splits.values() for r in v]
    lens += [seq_len(r["prompt"], r["y_l"]) for r in pairs_train]
    lens += [seq_len(r["prompt"], r["y_l"]) for v in eval_pair_sets.values() for r in v]
    checks[f"every sequence <= {CTX} bytes"] = max(lens) <= CTX
    checks["verifier: gold scores +1 everywhere"] = all(
        reward(r["prompt"], r["gold"]) == 1 for v in splits.values() for r in v)
    checks["verifier: M4 negatives score -1, M1-M3 score 0"] = all(
        reward(r["prompt"], r["y_l"]) == (-1 if r["op"] == "M4" else 0)
        for v in [pairs_train] + list(eval_pair_sets.values()) for r in v)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}

    # ------------------------------------------------ write
    for name, rows in splits.items():
        write_jsonl(DATA_DIR / f"{name}.jsonl",
                    [{k: r[k] for k in ("id", "template", "slots", "prompt", "gold")} for r in rows])
    write_jsonl(DATA_DIR / "pairs_train.jsonl", pairs_train)
    for name, rows in eval_pair_sets.items():
        write_jsonl(DATA_DIR / f"pairs_{name}.jsonl", rows)

    n_unique_train = len({r["key"] for r in train})
    manifest = {
        "universe_size": len(U),
        "universe_per_template": dict(per_tpl_U),
        "held_out_templates": list(HELD_OUT_TEMPLATES),
        "novel_values": {"files": NOVEL_FILES, "dirs": NOVEL_DIRS, "ints": NOVEL_INTS},
        "dropped_heldout_template_tuples_with_novel_slots": len(dropped),
        "pool_sizes": {"train_pool": len(train_pool), "val_pool": len(val_pool),
                       "test_comb_pool": len(comb_pool), "v_slot_pool": len(v_slot),
                       "v_temp_pool": len(v_temp)},
        "split_rows": {k: len(v) for k, v in splits.items()},
        "split_unique_prompts": {k: len(P[k]) for k in splits},
        "split_unique_gold": {k: len(G[k]) for k in splits},
        "train_unique_tuples": n_unique_train,
        "train_repetition_factor": round(N_TRAIN / n_unique_train, 4),
        "val_note": (f"val pool has {len(val_pool)} tuples (< {CAP_EVAL}); the whole pool is used"
                     if len(val_pool) < CAP_EVAL else f"{CAP_EVAL} sampled from {len(val_pool)}"),
        "per_template_rows": {k: dict(sorted(Counter(r["template"] for r in v).items(),
                                             key=lambda kv: int(kv[0][1:])))
                              for k, v in splits.items()},
        "pairs": {"train": len(pairs_train), **{k: len(v) for k, v in eval_pair_sets.items()}},
        "train_pair_op_counts": dict(sorted(Counter(r["op"] for r in pairs_train).items())),
        "train_pair_fallbacks": fallbacks,
        "gold_overlap_with_train": gold_overlap,
        "max_sequence_bytes": max(lens),
        "assertions": checks,
    }
    save_json(DATA_DIR / "manifest.json", manifest)
    update_results("data", manifest)

    log(f"pools: {manifest['pool_sizes']}")
    log(f"split rows: {manifest['split_rows']}  unique prompts: {manifest['split_unique_prompts']}")
    log(f"train: {n_unique_train} unique tuples, repetition factor {manifest['train_repetition_factor']}")
    log(f"train pair ops: {manifest['train_pair_op_counts']}, fallbacks: {fallbacks}")
    log(f"gold overlap with train (val/test_comb): {gold_overlap};  max sequence = {max(lens)} bytes")
    for k, v in checks.items():
        log(f"  [{'PASS' if v else 'FAIL'}] {k}")
    return manifest


if __name__ == "__main__":
    from .common import setup
    setup()
    build()
