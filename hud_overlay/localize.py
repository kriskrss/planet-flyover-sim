"""Hindi/Telugu card text variant engine (Rig v4 F8.1, text layer).

Turns spec five-cards into per-locale card dicts (hi, te) from a
translation table, preserving every numeric figure exactly (Gate A2
cross-locale claim parity: numbers are never translated or altered).
Zero Blender cost: re-composite from cached frames with localized cards.

Rig v6 Phase 5: the flagship Voyager hi/te variant configs under
films/voyager-light-day-v3/variants/ load through load_variant_config,
counter_label / row unit / notes localize like every other visible
field, and assert_numeric_parity checks the whole card at once, not
field by field only. A wordless awe A/B arm is a variant config with
wordless: true and no translations; composite and build_variant both
honour it.

Shaping note: Devanagari/Telugu conjuncts and pre-base matras need a
real OpenType shaper. Play has no Indic glyphs and Pillow here has no
raqm/harfbuzz, so rendering must go through hud_overlay.indic_render
(uharfbuzz with Noto Sans Devanagari/Telugu, OFL, fetched and SHA-256
verified by bootstrap_data). This module is the text engine only: it
never downloads fonts and never renders glyphs. `shaping_required`
flags strings whose conjuncts/matras would break under naive rendering,
and `card_locale` lets composite route an already-localized card to
the Indic renderer instead of the Play five-card renderer.
"""
from __future__ import annotations

import copy
import re
import unicodedata
from pathlib import Path

LOCALES = ("hi", "te")
# A figure is digits with optional thousands commas and one decimal
# part. A trailing sentence period is punctuation, not part of the
# figure, so "24." and "24" carry the same number. Indic digits are
# deliberately not matched: converting 24 to Devanagari/Telugu digits
# changes the figure string and parity must reject it, because the
# counter and row truth values render Latin digits in every locale.
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SCRIPT_RANGES = {"hi": ("\u0900", "\u097f"), "te": ("\u0c00", "\u0c7f")}


def shaping_required(text: str) -> bool:
    """True when naive codepoint rendering would break the string.

    Any combining mark inside the Devanagari/Telugu blocks (virama,
    pre-base and dependent matras, nukta, vowel signs) or a joiner
    control means the OpenType shaper is load-bearing.
    """
    for ch in text or "":
        if ch in ("\u200c", "\u200d"):
            return True
        if any(lo <= ch <= hi for lo, hi in _SCRIPT_RANGES.values()):
            if unicodedata.category(ch).startswith("M"):
                return True
    return False


def text_locale(text: str) -> str | None:
    """'hi' / 'te' when the text carries that script, else None."""
    found = None
    for ch in text or "":
        for locale, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= ch <= hi:
                if found is not None and found != locale:
                    raise ValueError(
                        f"mixed Indic scripts in one string: {text!r}")
                found = locale
    return found


def card_texts(card: dict) -> list[str]:
    """Every visible text field of a card, in render order."""
    texts: list[str] = []
    headline = card.get("headline")
    if isinstance(headline, (list, tuple)):
        texts.extend(str(line) for line in headline)
    elif headline:
        texts.append(str(headline))
    for key in ("header", "title", "counter_label", "counter_unit"):
        if card.get(key):
            texts.append(str(card[key]))
    for note in card.get("notes") or []:
        texts.append(str(note))
    for row in card.get("rows") or []:
        if not isinstance(row, dict):
            continue
        for key in ("label", "value", "unit"):
            if row.get(key):
                texts.append(str(row[key]))
    if card.get("takeaway"):
        texts.append(str(card["takeaway"]))
    return texts


def card_locale(card: dict) -> str | None:
    """Locale of an already-localized card, from its visible text."""
    found = None
    for text in card_texts(card):
        locale = text_locale(text)
        if locale is not None:
            if found is not None and found != locale:
                raise ValueError(
                    f"card {card.get('id')}: mixed Indic scripts "
                    f"({found} and {locale})")
            found = locale
    return found


def numbers_in(text: str) -> list[str]:
    return _NUMBER_RE.findall(text or "")


def card_numbers(card: dict) -> list[str]:
    """Every numeric figure on a card, in visible-field order."""
    out: list[str] = []
    for text in card_texts(card):
        out.extend(numbers_in(text))
    return out


def assert_numeric_parity(source_cards: list[dict],
                          localized_cards: list[dict]) -> None:
    """Whole-card numeric parity, source against localized.

    Field-level parity in localize_cards can miss a figure moved
    between fields; this compares the ordered figure list of each
    card pair and raises naming the card.
    """
    if len(source_cards) != len(localized_cards):
        raise ValueError(
            f"card count changed in localization: {len(source_cards)} "
            f"-> {len(localized_cards)}")
    for source, localized in zip(source_cards, localized_cards):
        before, after = card_numbers(source), card_numbers(localized)
        if before != after:
            raise ValueError(
                f"card {source.get('id')}: numeric parity broken, "
                f"{before} != {after}")


def localize_cards(cards: list[dict], locale: str,
                   translations: dict[str, dict[str, str]]) -> list[dict]:
    """Return localized copies of spec cards.

    translations maps card id -> field -> localized text, fields:
    header, headline (string, or list of lines), takeaway,
    counter_label, counter_unit, note:<source note>, and per row
    "row:<label>", "value:<label>", "unit:<label>" keyed by the
    SOURCE row label. Untranslated fields keep the source text and
    are listed in card["untranslated_fields"] so nothing ships
    silently. Raises ValueError if a translation changes any
    numeric figure.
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
            raw = table.get("headline")
            if isinstance(raw, (list, tuple)):
                joined = " ".join(str(x) for x in loc["headline"]) \
                    if isinstance(loc["headline"], list) \
                    else str(loc["headline"])
                lines = [str(x) for x in raw]
                if numbers_in(" ".join(lines)) != numbers_in(joined):
                    raise ValueError(
                        f"{locale} card {card.get('id')} field headline: "
                        f"numbers {numbers_in(' '.join(lines))} != "
                        f"source {numbers_in(joined)}")
                loc["headline"] = lines
            else:
                joined = " ".join(loc["headline"]) if isinstance(
                    loc["headline"], list) else str(loc["headline"])
                loc["headline"] = [swap("headline", joined)]
        if loc.get("takeaway"):
            loc["takeaway"] = swap("takeaway", str(loc["takeaway"]))
        if loc.get("counter_label"):
            loc["counter_label"] = swap(
                "counter_label", str(loc["counter_label"]))
        if loc.get("counter_unit"):
            loc["counter_unit"] = swap(
                "counter_unit", str(loc["counter_unit"]))
        if loc.get("notes"):
            loc["notes"] = [swap(f"note:{note}", str(note))
                            for note in loc["notes"]]
        for row in loc.get("rows") or []:
            # Keys use the source label. Capture it before swapping:
            # keying value/unit off the already-localized label was
            # the bug that left every row value in English.
            source_label = str(row.get("label", ""))
            row["label"] = swap(f"row:{source_label}", source_label)
            # Row values carry the figures: parity-checked, rarely
            # translated. A truth_key row has no static value; the
            # live figure renders Latin digits in every locale.
            if row.get("value"):
                row["value"] = swap(f"value:{source_label}",
                                    str(row["value"]))
            if row.get("unit"):
                row["unit"] = swap(f"unit:{source_label}",
                                   str(row["unit"]))
        loc["locale"] = locale
        loc["untranslated_fields"] = missing
        loc["shaping_required"] = any(
            shaping_required(text) for text in card_texts(loc))
        out.append(loc)
    assert_numeric_parity(cards, out)
    return out


def locale_variants(spec: dict,
                    translations: dict[str, dict[str, dict[str, str]]]
                    ) -> dict[str, list[dict]]:
    """spec hud cards -> {locale: localized cards} for hi and te."""
    cards = (spec.get("hud") or {}).get("cards") or spec.get("cards") or []
    return {loc: localize_cards(cards, loc, translations.get(loc, {}))
            for loc in LOCALES}


def load_variant_config(path: str | Path) -> dict:
    """Load and validate a films/<slug>/variants/<name>.yaml config.

    Shape: {variant, locale: hi|te|null, duration_sec, wordless,
    awe_ab: carded|wordless|null, home_pin_label, translations}.
    Wordless is the awe A/B export arm: no cards, no labels, no pin.
    It cannot combine with a locale, because there is no text left
    to localize. Returns a normalized dict with every key present.
    """
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"variant config {path} is not a mapping")
    locale = cfg.get("locale")
    if locale is not None and locale not in LOCALES:
        raise ValueError(
            f"variant config {path}: locale must be one of {LOCALES} "
            f"or null, got {locale!r}")
    wordless = bool(cfg.get("wordless", False))
    awe_ab = cfg.get("awe_ab")
    if awe_ab is not None and awe_ab not in ("carded", "wordless"):
        raise ValueError(
            f"variant config {path}: awe_ab must be carded or "
            f"wordless, got {awe_ab!r}")
    if awe_ab == "wordless":
        wordless = True
    if awe_ab == "carded" and wordless:
        raise ValueError(
            f"variant config {path}: awe_ab carded contradicts "
            "wordless: true")
    if wordless and locale:
        raise ValueError(
            f"variant config {path}: wordless export has no text to "
            f"localize; drop locale {locale!r} or wordless")
    translations = cfg.get("translations") or {}
    if locale and not translations:
        raise ValueError(
            f"variant config {path}: locale {locale} with no "
            "translations would ship English cards")
    if translations and not locale:
        raise ValueError(
            f"variant config {path}: translations without a locale")
    duration = cfg.get("duration_sec")
    return {
        "variant": str(cfg.get("variant") or Path(path).stem),
        "locale": locale,
        "duration_sec": float(duration) if duration else None,
        "wordless": wordless,
        "awe_ab": awe_ab or ("wordless" if wordless else None),
        "home_pin_label": cfg.get("home_pin_label"),
        "translations": translations,
        "path": str(path),
    }
