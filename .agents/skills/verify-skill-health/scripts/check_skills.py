"""Validate workspace rules and skills against Antigravity loader requirements."""

from __future__ import annotations

import json
import py_compile
import re
from pathlib import Path

MAX_BYTES = 24_000
VALID_TRIGGERS = {"always_on", "model_decision", "glob", "manual"}
SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SCRIPT_REF_RE = re.compile(r"(?:\./)?scripts/([A-Za-z0-9_.-]+\.py)")


def parse_frontmatter(text: str) -> tuple[dict[str, str] | None, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, "Missing opening '---' YAML frontmatter delimiter."
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None, "Missing closing '---' YAML frontmatter delimiter."

    data: dict[str, str] = {}
    current_key: str | None = None
    for raw_line in lines[1:end_idx]:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line[0].isspace() and current_key is not None:
            data[current_key] = (data[current_key] + " " + raw_line.strip()).strip()
            continue
        if ":" not in raw_line:
            return None, f"Invalid YAML frontmatter line: {raw_line!r}"
        key, val = raw_line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val in {">-", "|", ">", "|-"}:
            val = ""
        data[key] = val.strip('"').strip("'")
        current_key = key

    return data, ""


def validate_repo(root: Path) -> list[str]:
    errors: list[str] = []

    agents_md = root / "AGENTS.md"
    if not agents_md.is_file():
        errors.append("Missing root AGENTS.md.")
    else:
        size = agents_md.stat().st_size
        if size == 0 or size >= MAX_BYTES:
            errors.append(f"AGENTS.md size {size} bytes must be > 0 and < {MAX_BYTES}.")

    rules_dir = root / ".agents" / "rules"
    if not rules_dir.is_dir():
        errors.append("Missing .agents/rules/ directory.")
    else:
        for entry in sorted(rules_dir.iterdir()):
            if entry.is_dir():
                errors.append(f".agents/rules/ must be flat; found subdirectory {entry.name}/")
                continue
            if entry.suffix != ".md":
                continue
            size = entry.stat().st_size
            if size >= MAX_BYTES:
                errors.append(f"{entry}: size {size} >= {MAX_BYTES} bytes.")
            fm, err = parse_frontmatter(entry.read_text(encoding="utf-8"))
            if err or fm is None:
                errors.append(f"{entry}: {err}")
                continue
            trigger = fm.get("trigger", "")
            if trigger not in VALID_TRIGGERS:
                allowed = sorted(VALID_TRIGGERS)
                errors.append(
                    f"{entry}: invalid trigger {trigger!r} (expected one of {allowed})."
                )
            if not fm.get("description", "").strip():
                errors.append(f"{entry}: missing required 'description' frontmatter field.")

    skills_dir = root / ".agents" / "skills"
    if not skills_dir.is_dir():
        errors.append("Missing .agents/skills/ directory.")
    else:
        for skill_folder in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            skill_md = skill_folder / "SKILL.md"
            if not skill_md.is_file():
                errors.append(f"Skill folder {skill_folder.name}/ is missing SKILL.md.")
                continue
            size = skill_md.stat().st_size
            if size >= MAX_BYTES:
                errors.append(f"{skill_md}: size {size} >= {MAX_BYTES} bytes.")
            content = skill_md.read_text(encoding="utf-8")
            fm, err = parse_frontmatter(content)
            if err or fm is None:
                errors.append(f"{skill_md}: {err}")
                continue
            name = fm.get("name", "")
            if not SKILL_NAME_RE.match(name):
                errors.append(
                    f"{skill_md}: invalid skill name {name!r} (must be lowercase hyphenated)."
                )
            elif name != skill_folder.name:
                errors.append(
                    f"{skill_md}: frontmatter name {name!r} "
                    f"does not match folder {skill_folder.name!r}."
                )
            if not fm.get("description", "").strip():
                errors.append(f"{skill_md}: missing required 'description' frontmatter field.")

            for script_name in sorted(set(SCRIPT_REF_RE.findall(content))):
                script_path = skill_folder / "scripts" / script_name
                if not script_path.is_file():
                    errors.append(f"{skill_md}: referenced script missing: {script_path}")
                    continue
                try:
                    py_compile.compile(str(script_path), doraise=True)
                except py_compile.PyCompileError as exc:
                    errors.append(f"{script_path}: syntax error: {exc}")

    return errors


def main() -> int:
    root = Path.cwd()
    errors = validate_repo(root)
    result = {"verdict": "PASS" if not errors else "FAIL", "errors": errors}
    print(json.dumps(result, indent=2))
    print(f"\nVERDICT: {result['verdict']}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
