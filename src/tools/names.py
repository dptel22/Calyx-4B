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
_DOTTED_RE = re.compile(r"(?<![a-z])(?:[a-z]\.){2,}[a-z]?")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
INDIC_RE = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF]")

# Tamil words that merely start like a crop name (nellikai = gooseberry, not nel = paddy).
_TAMIL_NOT_CROPS = ("நெல்லி",)


def fold(text: str) -> str:
    """Lowercase and give equivalent Unicode spellings (e.g. Hindi nukta letters) one form."""
    cleaned = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    return unicodedata.normalize("NFC", cleaned).lower()


def tokens(text: str) -> tuple[str, ...]:
    # Read dotted abbreviations such as "D.D.T." as one word.
    undotted = _DOTTED_RE.sub(lambda m: m[0].replace(".", ""), fold(text))
    return tuple(_TOKEN_RE.findall(undotted))


def _word_matches(alias: str, word: str) -> bool:
    if alias == word:
        return True
    # Tamil adds case endings to the noun: nellukku ("for paddy"), cholathil ("in sorghum").
    if not _TAMIL_RE.search(alias) or word.startswith(_TAMIL_NOT_CROPS):
        return False
    stem = alias.removesuffix("ம்")
    return len(stem) >= 3 and word.startswith(stem)


def _find_all(alias: tuple[str, ...], words: tuple[str, ...]) -> list[int]:
    n = len(alias)
    return [
        i
        for i in range(len(words) - n + 1)
        if words[i : i + n - 1] == alias[:-1] and _word_matches(alias[-1], words[i + n - 1])
    ]


@lru_cache(maxsize=4)
def _base_crops(path: str = str(ALIASES_PATH)) -> dict[str, tuple[str, ...]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {crop: tuple(names) for crop, names in data["crops"].items()}


def minor_millet_names() -> tuple[str, ...]:
    data = json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
    return tuple(data.get("minor_millets", []))


def mentions(text: str, names: tuple[str, ...]) -> bool:
    words = tokens(text)
    return any(_find_all(tokens(n), words) for n in names)


def find_crops(text: str, extra: dict[str, list[str]] | None = None) -> list[str]:
    """Return every known crop named in `text`, in order of appearance.

    A longer name wins over a shorter one inside it, so "pigeon pea" is not read as "pea".
    """
    words = tokens(text)
    spans: set[tuple[int, int, str]] = set()
    for table in (_base_crops(), extra or {}):
        for crop, names in table.items():
            for name in {tokens(n) for n in (crop, *names)}:
                spans.update((i, i + len(name), crop) for i in _find_all(name, words))
    kept = [
        (start, crop)
        for start, end, crop in spans
        if not any(s <= start and end <= e and e - s > end - start for s, e, _ in spans)
    ]
    return list(dict.fromkeys(crop for _, crop in sorted(kept)))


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


def _joined_index(index: dict[tuple[str, ...], str]) -> dict[str, str]:
    """Names with spaces and hyphens removed, so "Methylparathion" finds "methyl parathion"."""
    joined: dict[str, str] = {}
    for name, active in index.items():
        key = "".join(name)
        if len(key) >= 6:
            joined.setdefault(key, active)
    return joined


def _scan(
    words: tuple[str, ...], index: dict[tuple[str, ...], str]
) -> tuple[list[tuple[str, str]], list[str]]:
    """Split `words` into listed chemicals (longest name first) and leftover words."""
    joined = _joined_index(index)
    # One extra word allows for a name split by a space, such as "mono crotophos".
    longest = max((len(k) for k in index), default=0) + 1
    found: list[tuple[str, str]] = []
    leftover: list[str] = []
    i = 0
    while i < len(words):
        for n in range(min(longest, len(words) - i), 0, -1):
            span = words[i : i + n]
            active = index.get(span) or joined.get("".join(span))
            if active:
                found.append((active, " ".join(span)))
                i += n
                break
        else:
            leftover.append(words[i])
            i += 1
    return found, leftover


def find_chemicals(text: str, index: dict[tuple[str, ...], str]) -> list[tuple[str, str]]:
    """Return (active, matched text) for each listed chemical in `text`."""
    return _scan(tokens(text), index)[0]


# Joining words, formulation letters, and words for "medicine" that are not part of a name.
_INDIC_FILLER = frozenset(
    fold(w)
    for w in (
        "और", "व", "एवं", "या", "प्रतिशत", "ईसी", "एससी", "एसएल", "डब्ल्यूपी", "एसपी", "दवा",
        "दवाई", "कीटनाशक", "மற்றும்", "அல்லது", "சதவீதம்", "இசி", "எஸ்சி", "எஸ்எல்", "மருந்து",
    )
)


def has_unknown_indic_part(text: str, index: dict[tuple[str, ...], str]) -> bool:
    """True when a Hindi/Tamil word in `text` is neither a listed name nor a filler word."""
    leftover = _scan(tokens(text), index)[1]
    return any(INDIC_RE.search(w) and w not in _INDIC_FILLER for w in leftover)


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


# Farm words that happen to be one letter away from a banned chemical (nitrofen).
_NOT_MISSPELT = frozenset({"nitrogen"})


def near_matches(text: str, index: dict[tuple[str, ...], str]) -> list[str]:
    """Return actives whose Latin name is a likely misspelling of a word or word pair in `text`."""
    joined = {k: a for k, a in _joined_index(index).items() if k.isascii() and k.isalpha()}
    words = [w for w in tokens(text) if w.isascii() and w.isalpha()]
    pairs = [a + b for a, b in zip(words, words[1:], strict=False) if min(len(a), len(b)) >= 3]
    out: list[str] = []
    for word in (*words, *pairs):
        if len(word) < 6 or word in joined or word in _NOT_MISSPELT:
            continue
        for name, active in joined.items():
            if _within_one_edit(_sound(word), _sound(name)) and active not in out:
                out.append(active)
    return out
