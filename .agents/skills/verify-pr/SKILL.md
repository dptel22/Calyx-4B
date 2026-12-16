---
name: verify-pr
description: >-
  Run the deterministic pre-PR verification gate (branch check, leak check, ruff, pytest)
  and invoke the independent read-only pr-auditor subagent before opening or updating any PR.
---

# Verify PR Skill

Use this skill before opening or updating any pull request against `main`.

## Step 1: Deterministic Gate (Must Exit 0)

Run the black-box verification script:

```bash
uv run python .agents/skills/verify-pr/scripts/verify_pr.py
```

The script checks:
1. Current git branch is NOT `main`.
2. Zero tracked or staged files match `data_local/`, `*.pdf`, `*.sqlite`, `*.sqlite3`, `*.db`, or `.env` (excluding `.env.example`).
3. `ruff check .` passes with zero errors.
4. `pytest -q` passes with zero failures.
5. Prints a machine-readable `VERDICT: PASS|FAIL` summary and `git diff --stat main...HEAD`.

If `verify_pr.py` exits non-zero, **stop and fix every failure** before proceeding to Step 2.

## Step 2: Independent Adversarial Audit (`subagent: true`)

Invoke a fresh, **read-only** `pr-auditor` custom subagent (`EnableWriteTools: false`, `EnableMCPTools: false`, `EnableSubagentTools: false`) with ONLY:
- The output of `git diff main...HEAD`,
- The deterministic output of [verify_pr.py](./scripts/verify_pr.py),
- The milestone's binary Exit Gate criteria.

The `pr-auditor` subagent must inspect the diff for:
1. Silent shortcuts, mocked/faked domain math (e.g., fake STCR constants), or skipped error handling.
2. Missing edge-case unit tests or weak assertions.
3. Scope drift, accidental `data_local/` leaks, or non-flat Pydantic tool schemas.
4. Output a structured Markdown review table ending in `VERDICT: PASS` or `VERDICT: BLOCK`.

If `pr-auditor` returns `VERDICT: BLOCK`, fix every blocking issue, re-run Step 1 and Step 2, and attach the final `PASS` output + audit table to the PR description via `gh pr create`.
