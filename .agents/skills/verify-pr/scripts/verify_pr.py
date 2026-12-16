"""Deterministic pre-PR verification gate.

Exits 0 only if all checks pass:
1. Current branch is not `main`.
2. Zero tracked or staged files match forbidden patterns (data_local/, *.pdf, *.sqlite, *.db, .env).
3. `ruff check .` exits 0.
4. `pytest -q` exits 0.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATTERNS = [
    re.compile(r"^data_local/"),
    re.compile(r"\.pdf$", re.IGNORECASE),
    re.compile(r"\.(sqlite|sqlite3|db)$", re.IGNORECASE),
    re.compile(r"(^|/)\.env($|\.(?!example$))", re.IGNORECASE),
]


def run_cmd(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def find_repo_root() -> Path:
    res = run_cmd(["git", "rev-parse", "--show-toplevel"], Path.cwd())
    if res.returncode != 0:
        print("ERROR: Not inside a git repository.", file=sys.stderr)
        sys.exit(2)
    return Path(res.stdout.strip())


def check_branch(root: Path) -> tuple[bool, str]:
    res = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], root)
    branch = res.stdout.strip()
    if res.returncode != 0 or not branch:
        return False, "Could not determine current git branch."
    if branch == "main":
        return False, "Current branch is 'main'. Create a feature branch before opening a PR."
    return True, f"On non-main branch: {branch}"


def check_forbidden_files(root: Path) -> tuple[bool, list[str]]:
    tracked = run_cmd(["git", "ls-files"], root).stdout.splitlines()
    staged = run_cmd(["git", "diff", "--cached", "--name-only"], root).stdout.splitlines()
    candidates = sorted(set(tracked + staged))
    violations: list[str] = []
    for rel in candidates:
        norm = rel.replace("\\", "/")
        if any(pat.search(norm) for pat in FORBIDDEN_PATTERNS):
            violations.append(norm)
    return len(violations) == 0, violations


def resolve_tool(name: str) -> list[str]:
    exe = shutil.which(name)
    if exe:
        return [exe]
    return [sys.executable, "-m", name]


def check_ruff(root: Path) -> tuple[bool, str]:
    cmd = [*resolve_tool("ruff"), "check", "."]
    res = run_cmd(cmd, root)
    output = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, output or "All checks passed."


def check_pytest(root: Path) -> tuple[bool, str]:
    cmd = [*resolve_tool("pytest"), "-q"]
    res = run_cmd(cmd, root)
    output = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, output


def diff_stat(root: Path) -> str:
    res = run_cmd(["git", "diff", "--stat", "main...HEAD"], root)
    if res.returncode != 0:
        return "(main ref unavailable for diff --stat)"
    return res.stdout.strip() or "(no committed diff vs main yet)"


def main() -> int:
    root = find_repo_root()
    branch_ok, branch_msg = check_branch(root)
    leaks_ok, leak_files = check_forbidden_files(root)
    ruff_ok, ruff_out = check_ruff(root)
    pytest_ok, pytest_out = check_pytest(root)

    all_ok = branch_ok and leaks_ok and ruff_ok and pytest_ok
    summary = {
        "verdict": "PASS" if all_ok else "FAIL",
        "checks": {
            "non_main_branch": {"pass": branch_ok, "detail": branch_msg},
            "no_forbidden_files": {"pass": leaks_ok, "violations": leak_files},
            "ruff_check": {"pass": ruff_ok, "output": ruff_out},
            "pytest": {"pass": pytest_ok, "output": pytest_out},
        },
        "diff_stat": diff_stat(root),
    }

    print(json.dumps(summary, indent=2))
    print(f"\nVERDICT: {summary['verdict']}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
