#!/usr/bin/env python3
"""Write a schema_version 1 component receipt atomically."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import pathlib
import stat
import sys
import tempfile


def ensure_managed_receipt_dir(home: pathlib.Path) -> pathlib.Path:
    cur = home
    for part in (".local", "state", "somewhere", "components"):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            try:
                os.mkdir(cur, 0o755)
            except FileExistsError:
                pass
            st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode):
            raise SystemExit(f"error: refusing symlink receipt directory {cur}")
        if not stat.S_ISDIR(st.st_mode):
            raise SystemExit(f"error: refusing non-directory receipt path {cur}")
    os.chmod(cur, 0o755)
    return cur


def main(argv: list[str]) -> int:
    if len(argv) not in (7, 8):
        raise SystemExit(
            "usage: write-component-receipt.py <component> <version> <commit> <channel> "
            "<dev_override:true|false> <installed_path> [service_unit]"
        )
    component, version, commit, channel, dev_override_raw, installed_path = argv[1:7]
    service_unit = argv[7] if len(argv) == 8 else ""
    if not component or "/" in component or "\\" in component or component in (".", ".."):
        raise SystemExit(f"error: invalid component name {component!r}")
    if dev_override_raw not in ("true", "false"):
        raise SystemExit(f"error: invalid dev_override value {dev_override_raw!r}")
    home = os.environ.get("HOME", "")
    if not home:
        raise SystemExit("error: HOME is not set")
    receipt_dir = ensure_managed_receipt_dir(pathlib.Path(home))

    abs_path = os.path.abspath(installed_path)
    digest_hash = hashlib.sha256()
    with open(abs_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest_hash.update(chunk)

    payload = {
        "schema_version": 1,
        "component": component,
        "version": version,
        "commit": commit,
        "channel": channel,
        "dev_override": dev_override_raw == "true",
        "installed_path": abs_path,
        "binary_sha256": f"sha256:{digest_hash.hexdigest()}",
        "service_unit": service_unit or None,
        "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }

    dest = receipt_dir / f"{component}.json"
    try:
        dest_st = os.lstat(dest)
    except FileNotFoundError:
        dest_st = None
    if dest_st is not None:
        if stat.S_ISLNK(dest_st.st_mode):
            raise SystemExit(f"error: refusing symlink receipt file {dest}")
        if not stat.S_ISREG(dest_st.st_mode):
            raise SystemExit(f"error: refusing non-regular receipt path {dest}")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{component}.json.tmp-", dir=str(receipt_dir)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(json.dumps(payload, indent=2) + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
