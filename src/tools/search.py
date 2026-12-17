"""Offline SQLite FTS5 search over indexed PoP chunks with quarantine enforcement."""

from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config import ALIASES_PATH, SQLITE_DB_PATH
from src.tools.schemas import PopSearchInput

FTS_SANITIZE_RE = re.compile(r"[^\w\u0900-\u097F\u0B80-\u0BFF]+", re.UNICODE)
DEFAULT_MAX_EXCERPT_CHARS = 2000


@lru_cache(maxsize=4)
def _load_crop_alias_tokens(aliases_path: str = str(ALIASES_PATH)) -> frozenset[str]:
    path = Path(aliases_path)
    if not path.is_file():
        return frozenset()
    data = json.loads(path.read_text(encoding="utf-8"))
    tokens: set[str] = set()
    for variants in data.get("crops", {}).values():
        for v in variants:
            for tok in FTS_SANITIZE_RE.split(v.lower()):
                if tok:
                    tokens.add(tok)
    return frozenset(tokens)


def _tokenize_query(raw_query: str) -> list[str]:
    return [t for t in FTS_SANITIZE_RE.split(raw_query.strip()) if t]


def _build_fts_query(raw_query: str, *, strip_crop_aliases: bool = True) -> tuple[str, list[str]]:
    """Build an FTS5 MATCH expression and return (fts_expr, highlight_tokens).

    Because SQL `WHERE lower(d.crop) LIKE ...` already filters by crop, stripping redundant
    crop-name tokens when non-crop terms exist prevents `OR` queries like "कपास सफेद मक्खी"
    from matching every cotton chunk via the crop alias alone.
    """
    tokens = _tokenize_query(raw_query)
    if not tokens:
        return "", []

    if strip_crop_aliases:
        crop_tokens = _load_crop_alias_tokens()
        non_crop = [t for t in tokens if t.lower() not in crop_tokens]
        active = non_crop if non_crop else tokens
    else:
        active = tokens

    fts_expr = " OR ".join(f'"{tok}"' for tok in active)
    return fts_expr, active


def _extract_centered_excerpt(
    content: str,
    query_tokens: list[str],
    max_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
    *,
    is_table: bool = False,
) -> str:
    """Return a query-centered excerpt up to `max_chars` so lower-page dosages are preserved.

    For `table` chunks, always prepends the table header row so sliced dosage rows never lose
    their column/unit headers.
    """
    if len(content) <= max_chars:
        return content

    header_prefix = ""
    body = content
    if is_table:
        first_nl = content.find("\n")
        if first_nl != -1 and first_nl < max_chars // 4:
            header_prefix = content[: first_nl + 1]
            body = content[first_nl + 1 :]

    budget = max(200, max_chars - len(header_prefix))
    lower = body.lower()
    hit_pos = -1
    for tok in query_tokens:
        pos = lower.find(tok.lower())
        if pos != -1 and (hit_pos == -1 or pos < hit_pos):
            hit_pos = pos

    if hit_pos == -1 or hit_pos < budget // 2:
        return f"{header_prefix}{body[:budget]}"

    start = max(0, hit_pos - budget // 3)
    end = min(len(body), start + budget)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(body) else ""
    return f"{header_prefix}{prefix}{body[start:end]}{suffix}"


def pop_search(
    crop: str,
    query: str,
    state: str = "Pan-India",
    top_k: int = 5,
    include_quarantined: bool = False,
    *,
    db_path: Path = SQLITE_DB_PATH,
    max_excerpt_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
) -> dict[str, Any]:
    """Query the local SQLite FTS5 PoP index across EN, HI/Hinglish, and Tamil aliases."""
    inp = PopSearchInput(
        crop=crop,  # type: ignore[arg-type]
        query=query,
        state=state,
        top_k=top_k,
        include_quarantined=include_quarantined,
    )
    if not db_path.is_file():
        return {
            "crop": inp.crop,
            "state": inp.state,
            "results": [],
            "error": f"SQLite PoP index not found at {db_path}. Run stage0 ingestion first.",
        }

    crop_filter = "jowar" if inp.crop == "sorghum" else inp.crop
    fts_expr, active_tokens = _build_fts_query(
        inp.query,
        strip_crop_aliases=(crop_filter != "other"),
    )
    if not fts_expr:
        return {"crop": inp.crop, "state": inp.state, "results": []}

    # Rank strictly by exact chapter crop -> state preference -> BM25 relevance -> table tiebreaker
    # (stops multi-crop front-matter / ToC pages outranking dedicated crop chapters).
    sql = """
        SELECT
            d.doc_id,
            d.source_id,
            d.crop,
            d.state,
            d.page_no,
            d.chunk_type,
            d.quarantined,
            d.quarantine_reason,
            d.title,
            d.content,
            bm25(documents_fts) AS rank
        FROM documents_fts
        JOIN documents d ON d.doc_id = documents_fts.doc_id
        WHERE documents_fts MATCH ?
          AND (? = 'other' OR lower(d.crop) LIKE '%' || lower(?) || '%')
          AND (? = 1 OR d.quarantined = 0)
        ORDER BY
            CASE WHEN ? != 'other' AND lower(d.crop) = lower(?) THEN 0 ELSE 1 END,
            CASE WHEN lower(d.state) = lower(?) THEN 0 ELSE 1 END,
            rank ASC,
            CASE WHEN d.chunk_type = 'table' THEN 0 ELSE 1 END
        LIMIT ?
    """

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            sql,
            (
                fts_expr,
                crop_filter,
                crop_filter,
                1 if inp.include_quarantined else 0,
                crop_filter,
                crop_filter,
                inp.state,
                inp.top_k,
            ),
        ).fetchall()
    finally:
        conn.close()

    results = [
        {
            "doc_id": r["doc_id"],
            "source_id": r["source_id"],
            "crop": r["crop"],
            "state": r["state"],
            "page_no": r["page_no"],
            "chunk_type": r["chunk_type"],
            "quarantined": bool(r["quarantined"]),
            "quarantine_reason": r["quarantine_reason"],
            "title": r["title"],
            "excerpt": _extract_centered_excerpt(
                r["content"],
                active_tokens,
                max_chars=max_excerpt_chars,
                is_table=(r["chunk_type"] == "table"),
            ),
        }
        for r in rows
    ]
    return {
        "crop": inp.crop,
        "state": inp.state,
        "include_quarantined": inp.include_quarantined,
        "count": len(results),
        "results": results,
    }
