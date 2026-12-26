#!/usr/bin/env bash
# Runs structural ast-grep rule tests and scans tracked/untracked Rust files with
# --error=unused-suppression after verifying ast-grep >= 0.51.1.
set -euo pipefail

want="${AST_GREP_VERSION:-0.51.1}"
tool="${AST_GREP:-ast-grep}"
repo_root="$(cd "$(dirname "$0")/.." && pwd -P)"
install_hint="cargo install --locked ast-grep --version $want, or npm install -g @ast-grep/cli@$want"

if ! command -v "$tool" >/dev/null 2>&1; then
  echo "ast-grep: $tool is not on PATH; install ast-grep >= $want with: $install_hint" >&2
  exit 1
fi

have_line="$("$tool" --version 2>/dev/null || true)"
have="$(awk '{print $2}' <<<"$have_line")"

# Returns 0 if version A is strictly older than B (dot-separated numeric compare).
older() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    n = split(a, x, "."); m = split(b, y, "."); if (m > n) n = m
    for (i = 1; i <= n; i++) {
      if (x[i] + 0 < y[i] + 0) exit 0
      if (x[i] + 0 > y[i] + 0) exit 1
    }
    exit 1
  }'
}

if [[ -z "$have" ]] || older "$have" "$want"; then
  echo "ast-grep: $tool is version ${have:-unknown}, older than required $want; install with: $install_hint" >&2
  exit 1
fi

cd "$repo_root"

# 1. Verify all rule fixtures pass before scanning the repository.
"$tool" test --skip-snapshot-tests

# 2. Scan tracked and untracked (non-ignored) Rust source files explicitly when
#    inside a git work tree so .gitignore cannot hide tracked code; fall back to
#    scanning the directory directly in exported snapshots/cuts without .git.
if git -c core.fsmonitor=false rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  files_list="$(mktemp)"
  existing_list="$(mktemp)"
  trap 'rm -f "$files_list" "$existing_list"' EXIT

  git -c core.fsmonitor=false ls-files -z --cached --others --exclude-standard --deduplicate -- '*.rs' >"$files_list"

  if [[ -s "$files_list" ]]; then
    # Filter to files that currently exist on disk (e.g. skip unstaged deletions).
    while IFS= read -r -d '' f; do
      if [[ -f "$f" ]]; then
        printf '%s\0' "$f" >>"$existing_list"
      fi
    done <"$files_list"
    if [[ -s "$existing_list" ]]; then
      xargs -0 "$tool" scan --error=unused-suppression <"$existing_list"
    fi
  fi
else
  # Exported snapshot/cut without .git: scan all non-target Rust files.
  non_git_list="$(mktemp)"
  trap 'rm -f "$non_git_list"' EXIT
  find . -path './target' -prune -o -name '*.rs' -type f -print0 >"$non_git_list"
  if [[ -s "$non_git_list" ]]; then
    xargs -0 "$tool" scan --error=unused-suppression <"$non_git_list"
  fi
fi
