"""Slot vocabularies and the 12 instruction -> command templates."""
import re

FILE_STEMS = ["notes", "report", "data", "app", "error"]
FILE_EXTS = ["txt", "log", "csv", "md"]
FILES = [f"{s}.{e}" for s in FILE_STEMS for e in FILE_EXTS]          # 20
DIRS = ["logs", "src", "tmp", "docs", "bin", "etc", "home", "backup"]  # 8
INTS = [3, 5, 10, 20, 50, 100]                                        # 6

# Held-out ("novel") slot values. One file per stem for four stems and one
# per extension, so every stem and every extension still occurs in training.
NOVEL_FILES = ["notes.md", "report.csv", "data.log", "app.txt"]
NOVEL_DIRS = ["docs", "backup"]
NOVEL_INTS = [50]   # digits 5 and 0 still occur in training integers (5, 10, 20, 100)

TRAIN_FILES = [f for f in FILES if f not in NOVEL_FILES]
TRAIN_DIRS = [d for d in DIRS if d not in NOVEL_DIRS]
TRAIN_INTS = [n for n in INTS if n not in NOVEL_INTS]

HELD_OUT_TEMPLATES = ("T3", "T9")

SLOT_ORDER = ("n", "dir", "file", "dir2")   # canonical order inside tuple keys

# id: (instruction, gold command, slots in canonical order)
TEMPLATES = {
    "T1": ("show the last {n} lines of {dir}/{file}", "tail -n {n} {dir}/{file}", ("n", "dir", "file")),
    "T2": ("show the first {n} lines of {dir}/{file}", "head -n {n} {dir}/{file}", ("n", "dir", "file")),
    "T3": ("sort {dir}/{file} and show the first {n} lines", "sort {dir}/{file} | head -n {n}", ("n", "dir", "file")),
    "T4": ("show the first {n} lines of {dir}/{file} that contain error", "grep -m {n} error {dir}/{file}", ("n", "dir", "file")),
    "T5": ("copy {dir}/{file} into {dir2}", "cp {dir}/{file} {dir2}/", ("dir", "file", "dir2")),
    "T6": ("move {dir}/{file} into {dir2}", "mv {dir}/{file} {dir2}/", ("dir", "file", "dir2")),
    "T7": ("copy the first {n} lines of {dir}/{file} to {dir2}", "head -n {n} {dir}/{file} > {dir2}/{file}", ("n", "dir", "file", "dir2")),
    "T8": ("copy the last {n} lines of {dir}/{file} to {dir2}", "tail -n {n} {dir}/{file} > {dir2}/{file}", ("n", "dir", "file", "dir2")),
    "T9": ("find {file} under {dir}", "find {dir} -name {file}", ("dir", "file")),
    "T10": ("count the lines in {dir}/{file}", "wc -l {dir}/{file}", ("dir", "file")),
    "T11": ("show the disk usage of {dir}", "du -sh {dir}", ("dir",)),
    "T12": ("list everything in {dir} with details", "ls -la {dir}", ("dir",)),
}

DOMAINS = {"n": INTS, "dir": DIRS, "file": FILES, "dir2": DIRS}


def make_prompt(instruction: str) -> str:
    return "Q: " + instruction + "\n" + "A: "


def render(tid: str, slots: dict):
    instr, cmd, _ = TEMPLATES[tid]
    return instr.format(**slots), cmd.format(**slots)


def tuple_key(tid: str, slots: dict) -> str:
    parts = [tid] + [f"{s}={slots[s]}" for s in SLOT_ORDER if s in slots]
    return "|".join(parts)


# ---- prompt parsing (lets the verifier recover gold(x) from the prompt string alone)
_SLOT_RE = {"n": r"(?P<n>\d+)", "dir": r"(?P<dir>[^\s/]+)", "file": r"(?P<file>[^\s/]+)",
            "dir2": r"(?P<dir2>[^\s/]+)"}


def _compile(instr: str):
    pat = re.escape(instr)
    for s, rx in _SLOT_RE.items():
        pat = pat.replace(re.escape("{" + s + "}"), rx)
    return re.compile(pat)


_PARSERS = {tid: _compile(t[0]) for tid, t in TEMPLATES.items()}
_PROMPT_RE = re.compile(r"Q: (.*)\nA: ", re.S)


def parse_prompt(prompt: str):
    """Return (template id, slots) for a prompt, or raise ValueError."""
    m = _PROMPT_RE.fullmatch(prompt)
    if not m:
        raise ValueError(f"not a prompt: {prompt!r}")
    instr = m.group(1)
    hits = []
    for tid, rx in _PARSERS.items():
        mm = rx.fullmatch(instr)
        if mm:
            hits.append((tid, mm.groupdict()))
    if len(hits) != 1:
        raise ValueError(f"ambiguous or unknown instruction: {instr!r} -> {hits}")
    return hits[0]
