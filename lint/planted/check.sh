#!/usr/bin/env bash
# Planted proof that every path in clippy.toml's disallowed-methods genuinely fires.
# A typo or missing dependency in clippy.toml fails silently, so a temporary crate
# outside the workspace calls each banned path once and verifies clippy reports it,
# while an #[expect(clippy::disallowed_methods, reason = "...")] site stays clean.
#
# Reuses target/planted (or $CARGO_TARGET_DIR/planted) for the build cache and removes
# the scratch dir on exit.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT

crate="$scratch/planted"
mkdir -p "$crate/src"

python3 - "$root/Cargo.toml" > "$crate/Cargo.toml" <<'PY'
import sys, tomllib
from pathlib import Path

data = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
deps = data["workspace"]["dependencies"]
tokio = deps["tokio"]
ver = tokio if isinstance(tokio, str) else tokio["version"]

print(f'''[package]
name = "planted"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
tokio = {{ version = "{ver}", default-features = false, features = ["process"] }}
''')
PY
cp "$root/Cargo.lock" "$crate/Cargo.lock"

cat > "$crate/src/lib.rs" <<'RS'
//! Each function calls one banned path from clippy.toml.
use std::time::Duration;

pub fn process_std() { let _ = std::process::Command::new("true"); }
pub fn process_tokio() { let _ = tokio::process::Command::new("true"); }
pub fn spawn_std_thread() { drop(std::thread::spawn(|| {})); }
pub fn time_std_thread_sleep() { std::thread::sleep(Duration::ZERO); }

/// A marked site: the expectation is fulfilled, so nothing is reported here.
pub fn marked() {
    #[expect(clippy::disallowed_methods, reason = "home(planted): proof that expect suppresses the lint")]
    std::thread::sleep(Duration::ZERO);
}
RS

target_dir="${CARGO_TARGET_DIR:-$root/target}/planted"
CLIPPY_CONF_DIR="$root" cargo clippy --quiet --offline --manifest-path "$crate/Cargo.toml" \
  --target-dir "$target_dir" --message-format=json \
  2>"$scratch/clippy.err" >"$scratch/clippy.json" || true

python3 - "$root/clippy.toml" "$scratch/clippy.json" "$crate/src/lib.rs" "$scratch/clippy.err" <<'PY'
import json, re, sys, tomllib
from pathlib import Path

banned = [e["path"] for e in tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["disallowed-methods"]]
seen: set[str] = set()
other: list[str] = []
lines: set[int] = set()

for row in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
    try:
        m = json.loads(row)
    except ValueError:
        continue
    if m.get("reason") != "compiler-message":
        continue
    d = m["message"]
    code = (d.get("code") or {}).get("code")
    if code == "clippy::disallowed_methods":
        match = re.search(r"`([^`]+)`", d["message"])
        if match:
            seen.add(match.group(1))
        if d.get("spans"):
            lines.add(d["spans"][0]["line_start"])
    elif code == "unfulfilled_lint_expectations" or (
        d["level"] == "error" and not d["message"].startswith("aborting")
    ):
        other.append(d["rendered"])

if other:
    sys.exit("planted crate failed to build or left a mark unfulfilled:\n" + "\n".join(other[:5]))
if not seen:
    err = Path(sys.argv[4]).read_text(encoding="utf-8").strip()
    sys.exit(f"planted crate produced no clippy::disallowed_methods diagnostics\n{err}")

missing = [p for p in banned if p not in seen]
if missing:
    sys.exit("clippy.toml paths that did not fire on their planted call: " + ", ".join(missing))

src = Path(sys.argv[3]).read_text(encoding="utf-8").splitlines()
marked = next(i for i, line in enumerate(src, 1) if "proof that expect suppresses" in line) + 1
if marked in lines:
    sys.exit("the #[expect] mark did not cover its site")

print(f"planted: all {len(banned)} clippy.toml disallowed-methods paths fire; marked site stays clean")
PY
