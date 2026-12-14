"""Static audit: the project must never hand a string to a shell or interpreter.
Patterns are split across string literals so this file does not match itself."""
import json
import re

from .common import ROOT

PATTERNS = {
    "sub" "process": r"\bsub" r"process\b",
    "os.sys" "tem": r"\bos\.sys" r"tem\b",
    "os.po" "pen": r"\bos\.po" r"pen\b",
    "os.exec*/spawn*": r"\bos\.(ex" r"ec|sp" r"awn)\w*\(",
    "ev" "al(": r"(?<![.\w])ev" r"al\s*\(",
    "ex" "ec(": r"(?<![.\w])ex" r"ec\s*\(",
    "shell=" "True": r"shell\s*=\s*Tr" r"ue",
    "pty / commands": r"\bimport\s+(p" r"ty|comm" r"ands)\b",
    "notebook shell escape": r"^\s*!",
    "%%bash / %system": r"^\s*%%?(ba" r"sh|sys" r"tem|sh)\b",
}


def _sources():
    for p in sorted((ROOT / "clirl").glob("*.py")) + sorted(ROOT.glob("*.py")):
        yield p.relative_to(ROOT).as_posix(), p.read_text().splitlines()
    for nb in sorted(ROOT.glob("*.ipynb")):
        cells = json.loads(nb.read_text())["cells"]
        for i, c in enumerate(cells):
            if c["cell_type"] == "code":
                src = c["source"] if isinstance(c["source"], list) else c["source"].splitlines()
                yield f"{nb.name}[cell {i}]", [s.rstrip("\n") for s in src]


def run(verbose=True) -> dict:
    hits, n_files = [], 0
    for name, lines in _sources():
        n_files += 1
        for ln, text in enumerate(lines, 1):
            for label, rx in PATTERNS.items():
                if re.search(rx, text):
                    hits.append({"file": name, "line": ln, "pattern": label, "text": text.strip()})
    res = {"files_scanned": n_files, "patterns": list(PATTERNS), "matches": hits, "pass": not hits}
    if verbose:
        print(f"safety audit: {n_files} sources scanned, {len(hits)} matches -> {'PASS' if not hits else 'FAIL'}")
        for h in hits:
            print("  ", h)
    return res


if __name__ == "__main__":
    from .common import update_results
    update_results("safety_audit", run())
