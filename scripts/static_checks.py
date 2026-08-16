#!/usr/bin/env python3
"""Static release checks. This script deliberately does not import ML packages."""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".sh", ".md", ".yml", ".yaml", ".txt"}
FORBIDDEN = ("/root/" + "TGR-Net", "src.algos." + "depro")
errors = []

for path in ROOT.rglob("*"):
    if not path.is_file() or ".git" in path.parts or path.suffix not in TEXT_SUFFIXES:
        continue
    text = path.read_text(encoding="utf-8", errors="ignore")
    for marker in FORBIDDEN:
        if marker in text:
            errors.append(f"{path.relative_to(ROOT)} contains deprecated marker: {marker}")

readme = (ROOT / "README.md").read_text(encoding="utf-8")
for link in re.findall(r"!?(?:\[[^\]]*\])\(([^)]+)\)", readme):
    if link.startswith(("http://", "https://", "#")):
        continue
    if not (ROOT / link).exists():
        errors.append(f"README link target is missing: {link}")

for relative in (
    "clip/bpe_simple_vocab_16e6.txt.gz",
    "src/algos/tgr/DePro_textual.py",
    "src/algos/tgr/DePro_visual.py",
):
    if not (ROOT / relative).exists():
        errors.append(f"Required release file is missing: {relative}")

if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)

print("Static repository checks passed.")
