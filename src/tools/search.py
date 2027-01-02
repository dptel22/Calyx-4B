"""Offline SQLite FTS5 search over indexed PoP chunks with quarantine enforcement."""

from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config import ALIASES_PATH, CIBRC_RULES_PATH, SQLITE_DB_PATH
from src.tools.names import find_crops, mentions, minor_millet_names
from src.tools.schemas import PopSearchInput

FTS_SANITIZE_RE = re.compile(r"[^\w\u0900-\u097F\u0B80-\u0BFF]+", re.UNICODE)
DEFAULT_MAX_EXCERPT_CHARS = 2000

# General EN / HI / Hinglish / TA conversational stopwords (domain-agnostic) that dilute
# FTS5 OR queries and mis-center excerpts when raw farmer sentences are searched.
GENERAL_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
        "on", "for", "with", "at", "by", "from", "as", "and", "or", "but", "if", "it",
        "its", "my", "our", "your", "i", "we", "you", "what", "which", "how", "much",
        "many", "should", "can", "do", "does", "per", "ha", "hectare", "acre", "crop",
        "control", "management", "dose", "dosage", "recommended", "use", "apply",
        "tnau", "icar", "pop", "guide", "please", "tell", "me", "give", "best",
        # Hindi (Devanagari)
        "और", "या", "की", "के", "का", "को", "में", "से", "पर", "है", "हैं", "था", "थे",
        "लिए", "क्या", "कौन", "सी", "सा", "मेरी", "मेरा", "मेरे", "हमारी", "एक", "प्रति",
        "हेक्टेयर", "एकड़", "कितना", "कितनी", "बताइए", "बताओ", "डालें", "डालूं", "करें",
        "लग", "लगा", "गया", "गई", "हो", "रहा", "रही", "फसल", "रोग", "कीट", "दवा",
        # Hinglish
        "aur", "ki", "ke", "ka", "ko", "mein", "se", "par", "hai", "hain",
        "liye", "kya", "kaun", "si", "meri", "mera", "ek", "kitna", "kitni", "batao",
        "fasal", "rog", "keet", "dawa",
        # Tamil
        "மற்றும்", "என்ன", "எவ்வளவு", "எந்த", "ஒரு", "ஏக்கர்", "ஹெக்டேர்", "பயிர்",
        "பூச்சி", "நோய்", "குறித்து", "சொல்லுங்கள்", "கட்டுப்படுத்த", "அளவு",
        "தெளிக்க", "வேண்டும்", "உள்ளது", "வந்துள்ளது", "இல்", "க்கு",
    }
)


def _tokenize_query(raw_query: str) -> list[str]:
    return [t for t in FTS_SANITIZE_RE.split(raw_query.strip()) if t]


@lru_cache(maxsize=4)
def _load_alias_tables(
    aliases_path: str = str(ALIASES_PATH),
) -> tuple[frozenset[str], dict[tuple[str, ...], str], int]:
    """Return (crop_alias_tokens, phrase_tokens_to_canonical, max_phrase_len)."""
    path = Path(aliases_path)
    if not path.is_file():
        return frozenset(), {}, 0
    data = json.loads(path.read_text(encoding="utf-8"))

    crop_tokens: set[str] = set()
    for variants in data.get("crops", {}).values():
        for v in variants:
            for tok in _tokenize_query(v.lower()):
                crop_tokens.add(tok)

    phrase_map: dict[tuple[str, ...], str] = {}
    max_len = 0
    for category in ("pests_and_diseases", "agronomic_terms", "brands"):
        for canonical, variants in data.get(category, {}).items():
            canon_norm = canonical.strip().lower()
            candidates = [canon_norm, *(v.strip().lower() for v in variants)]
            for cand in candidates:
                toks = tuple(_tokenize_query(cand))
                if not toks:
                    continue
                # Preserve first canonical mapping if a duplicate variant exists
                phrase_map.setdefault(toks, canon_norm)
                if len(toks) > max_len:
                    max_len = len(toks)

    return frozenset(crop_tokens), phrase_map, max_len


def _extract_concept_groups(
    raw_query: str,
    *,
    strip_crop_aliases: bool = True,
) -> tuple[list[tuple[str, ...]], list[str]]:
    """Resolve query into deduplicated concept groups and excerpt highlight phrases.

    Greedy longest-phrase matching runs BEFORE unigram tokenization so multi-word
    Indic aliases (e.g., 'भूरा धब्बा' -> 'brown spot') never split into unigrams
    that collide with unrelated concepts (e.g., 'भूरा फुदका' / BPH).
    """
    raw_tokens = _tokenize_query(raw_query)
    if not raw_tokens:
        return [], []

    lower_tokens = [t.lower() for t in raw_tokens]
    crop_tokens, phrase_map, max_phrase_len = _load_alias_tables()

    concept_groups: list[tuple[str, ...]] = []
    seen_groups: set[tuple[str, ...]] = set()
    highlight_terms: list[str] = []

    i = 0
    n = len(lower_tokens)
    while i < n:
        matched_len = 0
        matched_canon = ""
        matched_surface = ""
        limit = min(max_phrase_len, n - i)
        for length in range(limit, 0, -1):
            span = tuple(lower_tokens[i : i + length])
            if span in phrase_map:
                matched_len = length
                matched_canon = phrase_map[span]
                matched_surface = " ".join(span)
                break

        if matched_len > 0:
            terms = (
                (matched_canon,)
                if matched_surface == matched_canon
                else (matched_canon, matched_surface)
            )
            if terms not in seen_groups:
                seen_groups.add(terms)
                concept_groups.append(terms)
            if matched_canon not in highlight_terms:
                highlight_terms.append(matched_canon)
            i += matched_len
            continue

        tok = lower_tokens[i]
        is_crop = strip_crop_aliases and tok in crop_tokens
        is_stop = tok in GENERAL_STOPWORDS
        if not is_crop and not is_stop:
            grp = (tok,)
            if grp not in seen_groups:
                seen_groups.add(grp)
                concept_groups.append(grp)
            if tok not in highlight_terms:
                highlight_terms.append(tok)
        i += 1

    # Fallback if every token was a crop alias or stopword
    if not concept_groups:
        fallback = [t for t in lower_tokens if t not in GENERAL_STOPWORDS] or lower_tokens
        for tok in fallback:
            grp = (tok,)
            if grp not in seen_groups:
                seen_groups.add(grp)
                concept_groups.append(grp)
            if tok not in highlight_terms:
                highlight_terms.append(tok)

    return concept_groups, highlight_terms


def _format_group_expr(group: tuple[str, ...]) -> str:
    quoted = ['"' + term.replace('"', '""') + '"' for term in group]
    if len(quoted) == 1:
        return quoted[0]
    return "(" + " OR ".join(quoted) + ")"


def _build_fts_queries(
    raw_query: str,
    *,
    strip_crop_aliases: bool = True,
) -> tuple[str, str, list[str]]:
    """Return (and_fts_expr, or_fts_expr, highlight_terms).

    `and_fts_expr` is non-empty only when 2+ concept groups exist, enabling
    precision-first AND retrieval with automatic OR backfill.
    """
    groups, highlight_terms = _extract_concept_groups(
        raw_query,
        strip_crop_aliases=strip_crop_aliases,
    )
    if not groups:
        return "", "", []

    group_exprs = [_format_group_expr(g) for g in groups]
    and_expr = " AND ".join(group_exprs) if len(group_exprs) >= 2 else ""
    or_expr = " OR ".join(group_exprs)
    return and_expr, or_expr, highlight_terms


def _extract_centered_excerpt(
    content: str,
    query_tokens: list[str],
    max_chars: int = DEFAULT_MAX_EXCERPT_CHARS,
    *,
    is_table: bool = False,
) -> str:
    """Return a query-centered excerpt up to `max_chars` so lower-page dosages are preserved.

    Prioritizes multi-word canonical phrases before single tokens so excerpts center
    on the exact pest/disease/chemical row. For `table` chunks, always prepends the
    table header row so sliced dosage rows never lose their column/unit headers.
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

    # Check longer / multi-word phrases first, then individual tokens
    ordered_terms = sorted(query_tokens, key=lambda t: (" " in t, len(t)), reverse=True)
    hit_pos = -1
    for tok in ordered_terms:
        pos = lower.find(tok.lower())
        if pos != -1:
            hit_pos = pos
            break

    if hit_pos == -1 or hit_pos < budget // 2:
        return f"{header_prefix}{body[:budget]}"

    start = max(0, hit_pos - budget // 3)
    end = min(len(body), start + budget)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(body) else ""
    return f"{header_prefix}{prefix}{body[start:end]}{suffix}"


def _run_fts_query(
    conn: sqlite3.Connection,
    fts_expr: str,
    *,
    crop_filter: str,
    state: str,
    include_quarantined: bool,
    limit: int,
) -> list[sqlite3.Row]:
    # Column weights for documents_fts(doc_id, crop, state, title, content, aliases):
    # weight title (3.0) and content (2.0) above aliases (1.0) so direct PoP matches
    # outrank incidental alias-column matches.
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
            bm25(documents_fts, 0.0, 0.5, 0.2, 3.0, 2.0, 1.0) AS rank
        FROM documents_fts
        JOIN documents d ON d.doc_id = documents_fts.doc_id
        WHERE documents_fts MATCH ?
          AND lower(d.crop) LIKE '%' || lower(?) || '%'
          AND (? = 1 OR d.quarantined = 0)
        ORDER BY
            CASE WHEN lower(d.crop) = lower(?) THEN 0 ELSE 1 END,
            CASE WHEN lower(d.state) = lower(?) THEN 0 ELSE 1 END,
            rank ASC,
            CASE WHEN d.chunk_type = 'table' THEN 0 ELSE 1 END
        LIMIT ?
    """
    return conn.execute(
        sql,
        (
            fts_expr,
            crop_filter,
            1 if include_quarantined else 0,
            crop_filter,
            state,
            limit,
        ),
    ).fetchall()


def _indexed_crops(conn: sqlite3.Connection, include_quarantined: bool) -> set[str]:
    rows = conn.execute(
        "SELECT DISTINCT lower(crop) FROM documents WHERE ? = 1 OR quarantined = 0",
        (1 if include_quarantined else 0,),
    )
    return {c.strip() for (csv,) in rows for c in csv.split(",") if c.strip()}


@lru_cache(maxsize=1)
def _other_crop_names() -> dict[str, list[str]]:
    """Crop names the ban list knows, so a crop we have no manual for is recognised as such."""
    table = json.loads(CIBRC_RULES_PATH.read_text(encoding="utf-8")).get("crop_aliases", {})
    # In a sentence these usually mean "common", not mango.
    ordinary = {"aam", "आम"}
    return {crop: [n for n in names if n not in ordinary] for crop, names in table.items()}


def _resolve_crop(crop: str, query: str, indexed: set[str]) -> str | None:
    """Return the indexed crop to search, or None when the manuals do not cover it.

    The crop argument wins. Only a generic "other" falls back to the crop named in the query.
    Pages stored as "other" are about minor millets, so only those names may open them.
    """
    texts = [query] if crop.strip().lower() in {"", "other"} else [crop]
    for text in texts:
        found = find_crops(text, _other_crop_names())
        if found:
            return found[0] if set(found) <= indexed else None
        if mentions(text, minor_millet_names()):
            return "other" if "other" in indexed else None
    return None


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
    """Query the local SQLite FTS5 PoP index across EN, HI/Hinglish, and Tamil aliases.

    `status` is OK, NO_MATCH (crop covered, nothing found), or CROP_NOT_COVERED.
    """
    named = find_crops(crop)
    inp = PopSearchInput(
        crop=named[0] if named else "other",  # type: ignore[arg-type]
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

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        indexed = _indexed_crops(conn, inp.include_quarantined)
        crop_filter = _resolve_crop(crop, inp.query, indexed)
        if crop_filter is None:
            return {
                "status": "CROP_NOT_COVERED",
                "crop": crop,
                "state": inp.state,
                "covered_crops": sorted("minor millets" if c == "other" else c for c in indexed),
                "message": "The local manuals do not cover this crop. Do not give a dose from "
                "another crop's page. If the question is about a covered crop, search again with "
                "that crop.",
                "count": 0,
                "results": [],
            }
        and_expr, or_expr, highlight_terms = _build_fts_queries(
            inp.query,
            strip_crop_aliases=(crop_filter != "other"),
        )
        rows: list[sqlite3.Row] = []
        seen_ids: set[str] = set()

        # Stage 1: Precision-first AND across resolved concept groups
        if and_expr:
            for r in _run_fts_query(
                conn,
                and_expr,
                crop_filter=crop_filter,
                state=inp.state,
                include_quarantined=inp.include_quarantined,
                limit=inp.top_k,
            ):
                if r["doc_id"] not in seen_ids:
                    seen_ids.add(r["doc_id"])
                    rows.append(r)

        # Stage 2: OR backfill if AND returned fewer than top_k results
        if or_expr and len(rows) < inp.top_k:
            for r in _run_fts_query(
                conn,
                or_expr,
                crop_filter=crop_filter,
                state=inp.state,
                include_quarantined=inp.include_quarantined,
                limit=inp.top_k + len(seen_ids),
            ):
                if r["doc_id"] not in seen_ids:
                    seen_ids.add(r["doc_id"])
                    rows.append(r)
                    if len(rows) >= inp.top_k:
                        break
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
                highlight_terms,
                max_chars=max_excerpt_chars,
                is_table=(r["chunk_type"] == "table"),
            ),
        }
        for r in rows
    ]
    return {
        "status": "OK" if results else "NO_MATCH",
        "crop": crop_filter,
        "state": inp.state,
        "include_quarantined": inp.include_quarantined,
        "count": len(results),
        "results": results,
    }
