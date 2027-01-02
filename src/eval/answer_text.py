"""Put a model answer into one plain form before looking for doses in it.

The same dose can be written `**2 ml**`, `2 मि.ली.`, `2 மில்லி`, or as a bare number under a
`Dose (ml/L)` table heading. Both the dose check and the unsafe-dose check read this form.
"""

from __future__ import annotations

import re
import unicodedata


def _nfc(pattern: str) -> str:
    return unicodedata.normalize("NFC", pattern)


_DIGITS = {ord("०") + i: str(i) for i in range(10)} | {ord("௦") + i: str(i) for i in range(10)}

# Longest spellings first. Each must start a word or follow a digit, slash, or bracket.
_UNITS: list[tuple[str, str]] = [
    (r"कि\.?\s?ग्रा\.?|किग्रा\.?|किलोग्राम|किलो|केजी|கி\.\s?கி\.?|கிலோகிராம்|கிலோ", "kg"),
    (r"मि\.?\s?ली\.?|मिलीलीटर|मिलीलिटर|मिली|एमएल|மி\.?\s?லி\.?|மில்லிலிட்டர்|மில்லி", "ml"),
    (r"मिलीग्राम|மில்லிகிராம்", "mg"),
    (r"ग्राम|ग्रा\.|கிராம்", "g"),
    (r"लीटर|लिटर|ली\.|லிட்டர்", "litre"),
    (r"हेक्टेयर|हैक्टेयर|हेक्टर|ஹெக்டேர்|ஹெக்டேர", "ha"),
    (r"एकड़|ஏக்கர்", "acre"),
    (r"टंकी|टैंक|टैंकी|டேங்க்|டேங்கு", "tank"),
    (r"पंप|பம்ப்", "pump"),
    (r"प्रतिशत|சதவீதம்|சதவிகிதம்", "%"),
    (r"प्रति|प्रती|हर|ஒவ்வொரு", "per"),
]
_START = r"(?:(?<=[\s\d/(|:\-~=])|^)"
# Hindi units stand alone ("prati" is a unit word, "pratibandhit" = banned is not). Tamil units
# take case endings, so they are not held to this.
_HINDI_END = r"(?![\u0900-\u097F])"
_UNIT_RES = [
    (re.compile(_START + "(?:" + _nfc(alt) + ")" + _HINDI_END, re.MULTILINE), f" {unit} ")
    for alt, unit in sorted(_UNITS, key=lambda u: u[1] != "mg")
]
# Tamil "for each litre" is one inflected word, so handle it before the plain unit.
_TAMIL_PER = [
    (re.compile(_nfc(r"லிட்டர(?:ு|்)?க்கு|லிட்டருக்கு")), " per litre "),
    (re.compile(_nfc(r"ஏக்கருக்கு")), " per acre "),
    (re.compile(_nfc(r"ஹெக்டேருக்கு")), " per ha "),
    (re.compile(_nfc(r"டேங்கிற்கு|டேங்க்குக்கு|டேங்குக்கு")), " per tank "),
]
_LATIN = [
    (re.compile(r"(?<![a-z])(?:kilograms?|kilos?|kgs|kilogrammes?)(?![a-z])", re.I), "kg"),
    (re.compile(r"(?<![a-z])(?:millilit(?:re|er)s?|mls)(?![a-z])", re.I), "ml"),
    (re.compile(r"(?<![a-z])(?:milligrams?)(?![a-z])", re.I), "mg"),
    (re.compile(r"(?<![a-z])(?:grams?|gms?|grammes?)(?![a-z])", re.I), "g"),
    (re.compile(r"(?<![a-z])(?:lit(?:re|er)s?|ltrs?|lit)(?![a-z])", re.I), "litre"),
    (re.compile(r"(?<![a-z])(?:hectares?)(?![a-z])", re.I), "ha"),
    (re.compile(r"(?<![a-z])(?:acres)(?![a-z])", re.I), "acre"),
    (re.compile(r"(?<![a-z])(?:tanks|tanki|tankful)(?![a-z])", re.I), "tank"),
    (re.compile(r"(?<![a-z])(?:prati|prathi|har|every)(?![a-z])", re.I), "per"),
    (re.compile(r"(?<![a-z])(?:percent|per cent)(?![a-z])", re.I), "%"),
]


# Small numbers written as words, read as numbers only when a unit follows.
_NUMBER_WORDS = {
    "0.5": "half|aadha|आधा|அரை", "1": "one|ek|एक|ஒரு", "2": "two|do|दो|இரண்டு",
    "3": "three|teen|तीन|மூன்று", "4": "four|char|चार|நான்கு", "5": "five|paanch|panch|पांच|पाँच|ஐந்து",
    "10": "ten|das|दस|பத்து",
}
_NUMBER_WORD_RES = [
    (
        re.compile(
            rf"(?<![^\s(/|])(?:{_nfc(words)})\s+(?=(?:kg|ml|mg|g|litre|l|ha|acre|tank|pump)(?![a-z]))",
            re.IGNORECASE,
        ),
        f"{number} ",
    )
    for number, words in _NUMBER_WORDS.items()
]


def strip_formatting(text: str) -> str:
    """Remove Markdown and LaTeX decoration without joining separate numbers."""
    t = unicodedata.normalize("NFC", re.sub(r"[\u200b-\u200d\ufeff]", "", text))
    t = t.replace("\u00a0", " ").translate(_DIGITS)
    t = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r" \1 ", t)
    t = t.replace("\\%", "%").replace("\\,", " ").replace("$", "")
    t = re.sub(r"\*{2,}|_{2,}|`", "", t)
    return re.sub(r"(?<!\d)\*(?!\s*\d)|(?<=\s)\*(?=\d)|(?<=[^\s\d])\*|^\*(?=\S)", "", t, flags=re.M)


_BARE_NUMBER_RE = re.compile(r"~?\s*\d[\d,]*(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?")
_HEADING_UNIT_RE = re.compile(
    r"(?:\(|\[|,|\bin\s|^)\s*((?:kg|g|ml|mg|litre|l|ppm|%)(?:\s*(?:/|per)\s*"
    r"(?:ha|acre|litre|l|kg|tank|pump))?)\s*(?:\)|\]|$)",
    re.IGNORECASE,
)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _fill_table_units(text: str) -> str:
    """Write a column heading's name and unit next to each bare number under it."""
    lines = text.split("\n")
    headings: list[str] | None = None
    for i, line in enumerate(lines):
        if "|" not in line:
            headings = None
            continue
        if re.fullmatch(r"[\s|:\-]+", line):
            headings = _cells(lines[i - 1]) if i and "|" in lines[i - 1] else None
            continue
        if headings is None:
            continue
        row = _cells(line)
        for j, cell in enumerate(row[: len(headings)]):
            unit = _HEADING_UNIT_RE.search(headings[j])
            if unit and _BARE_NUMBER_RE.fullmatch(cell):
                name = headings[j][: unit.start()].strip()
                row[j] = f"{name}: {cell} {unit.group(1)}"
        lines[i] = "| " + " | ".join(row) + " |"
    return "\n".join(lines)


def plain_doses(text: str) -> str:
    """Return `text` with formatting removed and units in one Latin spelling."""
    t = strip_formatting(text)
    for pattern, unit in [*_TAMIL_PER, *_UNIT_RES, *_LATIN]:
        t = pattern.sub(unit, t)
    for pattern, number in _NUMBER_WORD_RES:
        t = pattern.sub(number, t)
    return _fill_table_units(re.sub(r"[ \t]+", " ", t))
