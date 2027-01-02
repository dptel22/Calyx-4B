"""Resolve crop and chemical names written in English, Hindi/Hinglish, or Tamil."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config import ALIASES_PATH

_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?|[\u0900-\u097F]+|[\u0B80-\u0BFF]+")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
INDIC_RE = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF]")

# Tamil words that merely start like a crop name (nellikai = gooseberry, not nel = paddy).
_TAMIL_NOT_CROPS = ("நெல்லி",)


def fold(text: str) -> str:
    """Lowercase and give equivalent Unicode spellings (e.g. Hindi nukta letters) one form."""
    cleaned = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    return unicodedata.normalize("NFC", cleaned).lower()


def tokens(text: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(fold(text)))


def _word_matches(alias: str, word: str) -> bool:
    if alias == word:
        return True
    # Tamil adds case endings to the noun: nellukku ("for paddy"), cholathil ("in sorghum").
    if not _TAMIL_RE.search(alias) or word.startswith(_TAMIL_NOT_CROPS):
        return False
    stem = alias.removesuffix("ம்")
    return len(stem) >= 3 and word.startswith(stem)


def _find(alias: tuple[str, ...], words: tuple[str, ...]) -> int:
    n = len(alias)
    for i in range(len(words) - n + 1):
        if words[i : i + n - 1] == alias[:-1] and _word_matches(alias[-1], words[i + n - 1]):
            return i
    return -1


@lru_cache(maxsize=4)
def _base_crops(path: str = str(ALIASES_PATH)) -> dict[str, tuple[str, ...]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {crop: tuple(names) for crop, names in data["crops"].items()}


def minor_millet_names() -> tuple[str, ...]:
    data = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
    return tuple(data.get("minor_millets", []))


def mentions(text: str, names: tuple[str, ...]) -> bool:
    words = tokens(text)
    return any(_find(tokens(n), words) >= 0 for n in names)


def find_crops(text: str, extra: dict[str, list[str]] | None = None) -> list[str]:
    """Return every known crop named in `text`, in order of appearance."""
    words = tokens(text)
    found: dict[str, int] = {}
    for table in (_base_crops(), extra or {}):
        for crop, names in table.items():
            hits = [p for n in (crop, *names) if (p := _find(tokens(n), words)) >= 0]
            if hits:
                found[crop] = min(hits)
    return sorted(found, key=lambda c: found[c])


def chemical_index(rules: dict[str, Any]) -> dict[tuple[str, ...], str]:
    """Map every listed name, brand, and Indic spelling (as tokens) to its active ingredient."""
    index: dict[tuple[str, ...], str] = {}
    sections = [
        rules.get("nationwide_bans", {}),
        rules.get("discontinued_or_restricted_formulations", {}),
        rules.get("restricted_use", {}),
        *rules.get("crop_specific_bans", {}).values(),
    ]
    for section in sections:
        for active, info in section.items():
            for name in (active, *info.get("aliases", [])):
                index.setdefault(tokens(name), active)
    for brand, active in rules.get("brand_to_active", {}).items():
        index.setdefault(tokens(brand), active)
        index.setdefault(tokens(active), active)
    for active, names in rules.get("indic_names", {}).items():
        for name in (active, *names):
            index.setdefault(tokens(name), active)
    index.pop((), None)
    return index


def find_chemicals(text: str, index: dict[tuple[str, ...], str]) -> list[tuple[str, str]]:
    """Return (active, matched text) for each listed chemical, longest name first at each word."""
    words = tokens(text)
    longest = max((len(k) for k in index), default=0)
    found: list[tuple[str, str]] = []
    i = 0
    while i < len(words):
        for n in range(min(longest, len(words) - i), 0, -1):
            span = words[i : i + n]
            if span in index:
                found.append((index[span], " ".join(span)))
                i += n
                break
        else:
            i += 1
    return found


def _sound(word: str) -> str:
    """Collapse common English-spelling variants: ph/f, qu/kw, y/i, doubled letters, final e."""
    w = word.replace("ph", "f").replace("qu", "kw").replace("y", "i")
    return re.sub(r"(.)\1", r"\1", w).removesuffix("e")


def _within_one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    for i, ch in enumerate(a):
        if ch != b[i]:
            return a[i:] == b[i + 1 :] or (len(a) == len(b) and a[i + 1 :] == b[i + 1 :])
    return True


def near_matches(text: str, index: dict[tuple[str, ...], str]) -> list[str]:
    """Return actives whose single-word Latin name is a likely misspelling of a word in `text`."""
    out: list[str] = []
    for word in tokens(text):
        if len(word) < 6 or not word.isascii() or (word,) in index:
            continue
        for names, active in index.items():
            if len(names) == 1 and len(names[0]) >= 6 and names[0].isascii():
                if _within_one_edit(_sound(word), _sound(names[0])) and active not in out:
                    out.append(active)
    return out
