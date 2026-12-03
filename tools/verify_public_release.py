#!/usr/bin/env python3
"""Verify the structure and basic integrity of a public MVEL source release."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "README.md", "LICENSE", "CITATION.cff", "THIRD_PARTY.md",
    "environment.yml", "requirements.txt", "requirements-analysis.txt",
    "requirements-internvl3.txt", "docs/RESULTS.md",
    "docs/REPRODUCIBILITY.md", "configs/training_config.json",
    "configs/evaluation_config.json", "configs/statistics.json",
    "figures/choice_generation_mismatch.png", "figures/mvel_framework.png",
    "figures/cross_model_diagnosis.png", "figures/calibration_data_efficiency.png",
]
REQUIRED_DIRS = ["analysis", "configs", "data", "docs", "evaluate", "figures", "model", "train", "tools"]
FORBIDDEN_TEXT = ["/home/"]

errors: list[str] = []
for item in REQUIRED_FILES:
    if not (ROOT / item).is_file():
        errors.append(f"missing required file: {item}")
for item in REQUIRED_DIRS:
    if not (ROOT / item).is_dir():
        errors.append(f"missing required directory: {item}")

py_files = sorted(ROOT.rglob("*.py"))
for path in py_files:
    try:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except Exception as exc:
        errors.append(f"Python syntax error in {path.relative_to(ROOT)}: {exc}")

for path in ROOT.rglob("*"):
    if not path.is_file() or path == Path(__file__).resolve() or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".pdf"}:
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for marker in FORBIDDEN_TEXT:
        if marker.lower() in text.lower():
            errors.append(f"forbidden/private marker {marker!r} in {path.relative_to(ROOT)}")
    if path.suffix == ".py" and re.search(r"(?:^|/)\d{2,}[a-z]?_[a-z0-9_]+\.py", path.name):
        errors.append(f"numeric experiment-style script name: {path.relative_to(ROOT)}")

# Check relative Markdown links and embedded images.
link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
for md in ROOT.rglob("*.md"):
    text = md.read_text(encoding="utf-8")
    for target in link_re.findall(text):
        target = target.strip().split("#", 1)[0]
        if not target or re.match(r"^[a-z]+://", target, re.I) or target.startswith("mailto:"):
            continue
        resolved = (md.parent / target).resolve()
        if not resolved.exists():
            errors.append(f"broken Markdown link in {md.relative_to(ROOT)}: {target}")

if errors:
    print("PUBLIC RELEASE CHECK: FAIL")
    for error in errors:
        print(f"- {error}")
    sys.exit(1)

print("PUBLIC RELEASE CHECK: PASS")
print(f"Python files syntax-checked: {len(py_files)}")
print(f"Required files: {len(REQUIRED_FILES)}; required directories: {len(REQUIRED_DIRS)}")
print("No author workstation paths or numeric experiment-style Python filenames found.")
