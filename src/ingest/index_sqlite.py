"""Build the offline SQLite FTS5 index with trilingual (EN / HI+Hinglish / TA) alias expansion."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from src.config import ALIASES_PATH, PARSED_DIR, SQLITE_DB_PATH
from src.ingest.qa_gates import load_cibrc_rules, scan_cibrc_violations


def load_aliases(path: Path = ALIASES_PATH) -> dict[str, dict[str, list[str]]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _term_regex(term: str) -> str:
    t = term.lower()
    if len(t) >= 3 and t.endswith("y"):
        return rf"\b{re.escape(t[:-1])}(?:y|ies)\b"
    return rf"\b{re.escape(t)}(?:s|es)?\b"


def build_alias_string(
    crop_csv: str,
    content: str,
    aliases_data: dict[str, dict[str, list[str]]],
    title: str = "",
) -> str:
    """Attach matching EN/HI/Hinglish/TA aliases for crops, pests, terms, and brands."""
    tokens: set[str] = set()
    lower = f"{title}\n{content}".lower()
    crops = [c.strip().lower() for c in crop_csv.split(",") if c.strip()]

    for crop in crops:
        tokens.update(aliases_data.get("crops", {}).get(crop, []))

    for category in ("pests_and_diseases", "agronomic_terms", "brands"):
        for canonical, variants in aliases_data.get(category, {}).items():
            matched = bool(re.search(_term_regex(canonical), lower))
            if not matched:
                for v in variants:
                    if v.isascii() and len(v) >= 3:
                        if re.search(_term_regex(v), lower):
                            matched = True
                            break
            if matched:
                tokens.add(canonical)
                tokens.update(variants)

    return " ".join(sorted(tokens))


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS documents_fts;
        DROP TABLE IF EXISTS documents;

        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            crop TEXT NOT NULL,
            state TEXT NOT NULL,
            page_no INTEGER NOT NULL,
            chunk_type TEXT NOT NULL,
            quarantined INTEGER NOT NULL DEFAULT 0,
            quarantine_reason TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            aliases TEXT NOT NULL DEFAULT ''
        );

        CREATE VIRTUAL TABLE documents_fts USING fts5(
            doc_id UNINDEXED,
            crop,
            state,
            title,
            content,
            aliases,
            tokenize='porter unicode61'
        );
        """
    )


def build_sqlite_index(
    parsed_dir: Path = PARSED_DIR,
    db_path: Path = SQLITE_DB_PATH,
    aliases_path: Path = ALIASES_PATH,
) -> dict[str, int]:
    """Read `data_local/parsed/*.json` and populate `data_local/pop.sqlite`.

    Every chunk is checked against the current ban list here as well as at parse time, so a ban
    list update only needs a re-index, not a slow re-parse of the PDFs.
    """
    aliases_data = load_aliases(aliases_path)
    rules = load_cibrc_rules()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    try:
        init_schema(conn)
        total = 0
        quarantined_count = 0

        for json_file in sorted(parsed_dir.glob("*.json")):
            chunks: list[dict[str, Any]] = json.loads(json_file.read_text(encoding="utf-8"))
            for chunk in chunks:
                alias_str = build_alias_string(
                    chunk.get("crop", ""),
                    chunk.get("content", ""),
                    aliases_data,
                    title=chunk.get("title", ""),
                )
                is_q = 1 if chunk.get("quarantined", False) else 0
                reason = chunk.get("quarantine_reason", "")
                if not is_q:
                    crops = tuple(c.strip() for c in chunk["crop"].split(",") if c.strip())
                    hits = scan_cibrc_violations(chunk["content"], crops=crops, rules=rules)
                    if hits:
                        is_q = 1
                        reason = "CIBRC ban: " + "; ".join(
                            f"{h['chemical']} ({h['scope']})" for h in hits
                        )
                if is_q:
                    quarantined_count += 1
                conn.execute(
                    """
                    INSERT OR REPLACE INTO documents (
                        doc_id, source_id, crop, state, page_no, chunk_type,
                        quarantined, quarantine_reason, title, content, aliases
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk["doc_id"],
                        chunk["source_id"],
                        chunk["crop"],
                        chunk["state"],
                        int(chunk["page_no"]),
                        chunk["chunk_type"],
                        is_q,
                        reason,
                        chunk["title"],
                        chunk["content"],
                        alias_str,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO documents_fts (doc_id, crop, state, title, content, aliases)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk["doc_id"],
                        chunk["crop"],
                        chunk["state"],
                        chunk["title"],
                        chunk["content"],
                        alias_str,
                    ),
                )
                total += 1

        conn.commit()
    finally:
        conn.close()

    return {"indexed_total": total, "quarantined_chunks": quarantined_count}


if __name__ == "__main__":
    stats = build_sqlite_index()
    print(json.dumps(stats, indent=2))
