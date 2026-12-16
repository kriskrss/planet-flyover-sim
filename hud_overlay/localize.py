"""Hindi/Telugu card text variant engine (Rig v4 F8.1, text layer).

Turns spec five-cards into per-locale card dicts (hi, te) from a
translation table, preserving every numeric figure exactly (Gate A2
cross-locale claim parity: numbers are never translated or altered).
Zero Blender cost: re-composite from cached frames with localized cards.

Shaping note: Devanagari/Telugu conjuncts and pre-base matras need a
real OpenType shaper. Play has no Indic glyphs and Pillow here has no
raqm/harfbuzz, so rendering must go through macOS CoreText (ctypes) or
uharfbuzz with Noto Sans Devanagari/Telugu (OFL, fetched and SHA-256
verified by bootstrap_data). This module is the text engine only: it
never downloads fonts and never renders glyphs. `shaping_required`
flags strings whose conjuncts/matras would break under naive rendering.
"""
from __future__ import annotations

import copy
import re

LOCALES = ("hi", "te")
_NUMBER_RE = re.compile(r"\d[\d,.]*")
# Virama / halant and pre-base matra codepoints: presence means shaping
# is load-bearing, naive codepoint rendering will be visibly wrong.
_SHAPING_MARKS = {"\u094d", "\u093f", "\u0c4d", "\u0c3f", "\u0c46", "\u0c47"}


def shaping_required(text: str) -> bool:
    return any(ch in _SHAPING_MARKS for ch in text or "")


def numbers_in(text: str) -> list[str]:
    return _NUMBER_RE.findall(text or "")


def localize_cards(cards: list[dict], locale: str,
                   translations: dict[str, dict[str, str]]) -> list[dict]:
    """Return localized copies of spec cards.

    translations maps card id -> field -> localized text, fields:
    header, headline (joined lines), takeaway, row label/value by
    "row:<label>". Untranslated fields keep the source text and are
    listed in card["untranslated_fields"] so nothing ships silently.
    Raises ValueError if a translation changes any numeric figure.
    """
    if locale not in LOCALES:
        raise ValueError(f"locale must be one of {LOCALES}, got {locale!r}")
    out = []
    for card in cards:
        loc = copy.deepcopy(card)
        table = translations.get(str(card.get("id")), {})
        missing = []

        def swap(field: str, source: str) -> str:
            if field not in table:
                if source:
                    missing.append(field)
                return source
            text = table[field]
            if numbers_in(text) != numbers_in(source):
                raise ValueError(
                    f"{locale} card {card.get('id')} field {field}: numbers "
                    f"{numbers_in(text)} != source {numbers_in(source)}")
            return text

        if loc.get("header"):
            loc["header"] = swap("header", str(loc["header"]))
        if loc.get("headline"):
            joined = " ".join(loc["headline"]) if isinstance(
                loc["headline"], list) else str(loc["headline"])
            loc["headline"] = [swap("headline", joined)]
        if loc.get("takeaway"):
            loc["takeaway"] = swap("takeaway", str(loc["takeaway"]))
        for row in loc.get("rows") or []:
            row["label"] = swap(f"row:{row.get('label')}", str(row.get("label", "")))
            # Row values carry the figures: parity-checked, rarely translated.
            row["value"] = swap(f"value:{row.get('label')}", str(row.get("value", "")))
        loc["locale"] = locale
        loc["untranslated_fields"] = missing
        loc["shaping_required"] = any(
            shaping_required(str(loc.get(f, "")))
            for f in ("header", "takeaway")) or any(
            shaping_required(line) for line in loc.get("headline") or [])
        out.append(loc)
    return out


def locale_variants(spec: dict,
                    translations: dict[str, dict[str, dict[str, str]]]
                    ) -> dict[str, list[dict]]:
    """spec hud cards -> {locale: localized cards} for hi and te."""
    cards = (spec.get("hud") or {}).get("cards") or spec.get("cards") or []
    return {loc: localize_cards(cards, loc, translations.get(loc, {}))
            for loc in LOCALES}
