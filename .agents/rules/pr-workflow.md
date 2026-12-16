---
trigger: always_on
description: Enforce strict branch, verification, and PR-only workflow; forbid direct pushes or merges to main.
---

# Strict PR-Only Workflow

1. **Never work or commit directly on `main`.** Before editing code, create a branch (`feat/<slug>`, `fix/<slug>`, or `chore/<slug>`) from `main`.
2. **Never push directly to `main` and never run `gh pr merge`.** All merges to `main` are performed manually by the human owner in GitHub after reviewing CI and audit output.
3. **Before opening or updating any PR**, run the `verify-pr` skill:
   - Execute `uv run python .agents/skills/verify-pr/scripts/verify_pr.py` and confirm `PASS`.
   - Invoke the independent read-only `pr-auditor` subagent against `git diff main...HEAD` and resolve any `BLOCK` findings.
4. **Open PRs via `gh pr create`** with the deterministic `verify-pr` summary and the `pr-auditor` review table attached.
