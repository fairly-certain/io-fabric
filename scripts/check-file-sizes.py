#!/usr/bin/env python3
"""Shrinking Rust file-size ratchet for crates/**/*.rs (stdlib only)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

FILE_SIZE_CAP = 750
OWED_REL = "scripts/file-size-owed.json"


def _load_owed(owed_path: Path) -> dict[str, int]:
    def reject_dups(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key {k!r}")
            obj[k] = v
        return obj

    data = json.loads(owed_path.read_text(encoding="utf-8"), object_pairs_hook=reject_dups)
    if not isinstance(data, dict):
        raise ValueError(f"{OWED_REL} root must be a JSON object")
    owed: dict[str, int] = {}
    for key, val in data.items():
        if not isinstance(val, int) or isinstance(val, bool) or val <= FILE_SIZE_CAP:
            raise ValueError(f"{OWED_REL}: ceiling for {key!r} must be an integer > {FILE_SIZE_CAP}, got {val!r}")
        owed[key] = val
    return owed


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    owed_path = root / OWED_REL
    owed: dict[str, int] = {}
    if owed_path.is_file():
        try:
            owed = _load_owed(owed_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[check-file-sizes] FAIL: {exc}", file=sys.stderr)
            return 1

    failures: list[str] = []
    for p in sorted((root / "crates").rglob("*.rs")):
        rel = p.relative_to(root).as_posix()
        lines = p.read_bytes().count(b"\n")
        cap = owed.get(rel, FILE_SIZE_CAP)
        if lines > cap:
            if rel in owed:
                failures.append(f"{rel}: {lines} lines (owed ceiling {cap}; oversized files may only shrink)")
            else:
                failures.append(f"{rel}: {lines} lines (new file cap {FILE_SIZE_CAP})")

    if failures:
        for msg in failures:
            print(f"[check-file-sizes] FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"[check-file-sizes] OK (cap={FILE_SIZE_CAP}, baselined={len(owed)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
