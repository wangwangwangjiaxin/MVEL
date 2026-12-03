#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected", type=int, default=3642)
    args = parser.parse_args()

    paths = []
    for pattern in args.inputs:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else [pattern])

    rows_by_id = {}
    for name in paths:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_jsonl(path):
            judge_id = str(row["judge_id"])
            if judge_id in rows_by_id:
                raise RuntimeError(f"Duplicate judge_id across shards: {judge_id}")
            rows_by_id[judge_id] = row

    rows = sorted(rows_by_id.values(), key=lambda row: int(row["index"]))
    if len(rows) != args.expected:
        raise RuntimeError(f"Expected {args.expected} judgments, found {len(rows)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    status_counts = {}
    retries = 0
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
        retries += int(bool(row.get("retried")))

    print("[MERGED]", len(rows))
    print("[STATUS]", status_counts)
    print("[RETRIED]", retries)
    print("[WRITE]", output)

if __name__ == "__main__":
    main()
