---
name: verify-skill-health
description: >-
  Validate all workspace rules (AGENTS.md, .agents/rules/*.md) and skills
  (.agents/skills/*/SKILL.md) against Antigravity loader requirements and script syntax.
---

# Verify Skill Health

Use this skill after adding or editing any workspace rule (`AGENTS.md`, `.agents/rules/*.md`) or skill (`.agents/skills/*/SKILL.md`).

## Steps

1. Run the health check script:

```bash
uv run python .agents/skills/verify-skill-health/scripts/check_skills.py
```

2. Confirm `VERDICT: PASS` with zero errors. The script checks:
   - `AGENTS.md` exists and is `< 24,000` bytes.
   - `.agents/rules/` is strictly flat (no subdirectories).
   - Every `.agents/rules/*.md` has valid YAML frontmatter with snake_case `trigger:` in `{always_on, model_decision, glob, manual}`, non-empty `description:`, and size `< 24,000` bytes.
   - Every `.agents/skills/<name>/SKILL.md` has valid YAML frontmatter with lowercase hyphenated `name:` matching `<name>`, non-empty `description:`, and size `< 24,000` bytes.
   - Every referenced `scripts/*.py` exists and compiles cleanly via `py_compile`.
