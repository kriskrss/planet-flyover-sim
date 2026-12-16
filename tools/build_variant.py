"""Retime / localize / strip a film spec to one variant (Rig v3, v6 P5).

Writes a standalone spec YAML with duration_sec set to the variant,
camera keyframe and timeline clock times scaled by the same ratio,
and card u windows unchanged. Makefile build VARIANT=<sec> builds
from this spec into out/<sec>s/, so each variant renders its own
master instead of rebuilding the base cut three times.

Rig v6 Phase 5 adds the text variants on the same bake:
  --variant-config films/<slug>/variants/hi.yaml   Hindi cards
  --variant-config films/<slug>/variants/te.yaml   Telugu cards
  --wordless / --awe-ab wordless                   wordless awe B arm
Localized cards keep every numeric figure exactly (parity checked in
hud_overlay.localize, whole card and per field) and composite routes
Indic card text to the uharfbuzz renderer by script detection, so a
variant spec builds through the normal pipeline. A wordless variant
spec is hud.mode none with no cards: it cannot ship text by
accident. The pixel-fair awe A/B pair is one spec composited twice
with --awe-ab carded and --awe-ab wordless, where only text differs.
Every variant build writes <out>.variant.json beside the spec:
locale, wordless, awe arm, untranslated fields, numeric parity.

Usage:
    python tools/build_variant.py films/<slug>/spec.yaml 30 \
        --out films/<slug>/out/30s/spec.yaml
    python tools/build_variant.py films/voyager-light-day-v3/spec.yaml \
        --variant-config films/voyager-light-day-v3/variants/hi.yaml \
        --out films/voyager-light-day-v3/out/hi/spec.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim_core.spec_schema import load_spec  # noqa: E402


def retime_spec(spec_dict: dict, duration_sec: float) -> dict:
    """Return a copy of spec_dict retimed to duration_sec."""
    if float(duration_sec) <= 0:
        raise ValueError("duration_sec must be positive")
    spec = copy.deepcopy(spec_dict)
    base = float(spec.get("duration_sec") or 0.0)
    if base <= 0:
        raise ValueError("spec duration_sec must be positive")
    ratio = float(duration_sec) / base
    spec["duration_sec"] = float(duration_sec)
    spec["variants"] = [float(duration_sec)]

    # Every absolute t_sec in the spec (camera keyframes, timeline
    # and epoch clock schedules, events) scales with the cut.
    def _scale_t(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "dwell_sec" and isinstance(value, (int, float)):
                    # Dwell scales with the cut but never under
                    # the schema floor of 1.5 s.
                    node[key] = round(max(1.5, float(value) * ratio), 6)
                elif key in ("t_sec", "hold_until_sec",
                       "ramp_end_sec", "lissajous_fade_start_sec",
                       "lissajous_fade_end_sec") \
                    and isinstance(value, (int, float)):
                    node[key] = round(float(value) * ratio, 6)
                else:
                    _scale_t(value)
        elif isinstance(node, list):
            for item in node:
                _scale_t(item)

    _scale_t(spec)

    hud = spec.get("hud") or {}
    if hud.get("format") == "five_cards_v1" and hud.get("cards"):
        # u windows scale with duration, but minimum hold/gap in
        # seconds does not. Retime through the variant compiler and
        # write back u windows that satisfy both at this duration.
        from sim_core.variants import retime_cards

        timed = retime_cards(
            hud["cards"], float(duration_sec),
            min_gap_sec=float(hud.get("min_card_gap_sec", 1.5)),
        )
        for card, tcard in zip(hud["cards"], timed):
            card["u_start"] = round(tcard["t_start"] / float(duration_sec), 6)
            card["u_end"] = round(tcard["t_end"] / float(duration_sec), 6)
    for card in hud.get("cards") or []:
        if not isinstance(card, dict):
            continue
        # u windows are duration-relative and stay as authored.
        for key in ("t_start_sec", "t_end_sec"):
            if card.get(key) is not None:
                card[key] = round(float(card[key]) * ratio, 6)
    return spec


def apply_variant(spec_dict: dict, *, locale: str | None = None,
                  translations: dict | None = None,
                  wordless: bool = False,
                  awe_ab: str | None = None,
                  home_pin_label: str | None = None,
                  allow_untranslated: bool = False) -> tuple[dict, dict]:
    """Apply a Phase 5 text variant. Returns (spec_dict, manifest).

    Locale: hud cards are replaced by their localized copies with
    numeric parity asserted; any untranslated visible field fails
    the build unless allow_untranslated, so English never ships
    silently inside a Hindi/Telugu cut. The slug gains -hi / -te.
    Tracked labels and the home pin turn off: their text renders in
    Play, which has no Indic glyphs, and a localized pin label
    cannot ride the five-card label path.

    Wordless: hud.mode none, no cards, no labels, no pin, no
    sparkline. The slug gains -wordless. This is the awe A/B B arm
    as a standalone spec; composite --awe-ab is the same-spec pair.
    """
    if awe_ab is not None and awe_ab not in ("carded", "wordless"):
        raise ValueError(f"awe_ab must be carded or wordless, got {awe_ab!r}")
    if awe_ab == "wordless":
        wordless = True
    if awe_ab == "carded" and wordless:
        raise ValueError("awe_ab carded contradicts wordless")
    if wordless and locale:
        raise ValueError(
            "wordless export has no text to localize; drop the locale")
    spec = copy.deepcopy(spec_dict)
    hud = spec.setdefault("hud", {})
    manifest: dict = {
        "locale": locale,
        "wordless": bool(wordless),
        "awe_ab": awe_ab or ("wordless" if wordless else None),
        "untranslated_fields": {},
        "numeric_parity": {},
    }
    if wordless:
        hud["format"] = "legacy"
        hud["mode"] = "none"
        hud["cards"] = []
        hud["show_labels"] = False
        hud["home_pin"] = {"enabled": False}
        hud["sparkline"] = None
        spec["slug"] = f"{spec.get('slug', 'film')}-wordless"
        return spec, manifest
    if locale:
        from hud_overlay.localize import (
            assert_numeric_parity, card_numbers, localize_cards)

        cards = hud.get("cards") or []
        if not cards:
            raise ValueError(
                f"locale {locale} variant needs hud cards to localize")
        localized = localize_cards(cards, locale, translations or {})
        assert_numeric_parity(cards, localized)
        for source, loc in zip(cards, localized):
            manifest["numeric_parity"][str(source.get("id"))] = {
                "source": card_numbers(source),
                "localized": card_numbers(loc),
            }
            if loc["untranslated_fields"]:
                manifest["untranslated_fields"][str(source.get("id"))] = \
                    list(loc["untranslated_fields"])
            for helper in ("locale", "untranslated_fields",
                           "shaping_required"):
                loc.pop(helper, None)
        if manifest["untranslated_fields"] and not allow_untranslated:
            raise ValueError(
                f"{locale} variant has untranslated fields "
                f"{manifest['untranslated_fields']}; translate them or "
                "pass --allow-untranslated")
        hud["cards"] = localized
        hud["show_labels"] = False
        pin = dict(hud.get("home_pin") or {})
        pin["enabled"] = False
        if home_pin_label:
            pin["label"] = home_pin_label
        hud["home_pin"] = pin
        spec["slug"] = f"{spec.get('slug', 'film')}-{locale}"
    return spec, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retime / localize / strip a spec to one variant")
    parser.add_argument("spec", help="source spec.yaml")
    parser.add_argument("duration_sec", type=float, nargs="?", default=None,
                        help="variant duration (default: variant config "
                             "duration, else the spec duration)")
    parser.add_argument("--out", required=True, help="variant spec.yaml to write")
    parser.add_argument("--variant-config", type=Path, default=None,
                        help="films/<slug>/variants/<name>.yaml "
                             "(locale, translations, wordless, awe arm)")
    parser.add_argument("--locale", choices=("hi", "te"), default=None,
                        help="localize cards; needs --variant-config "
                             "translations for the same locale")
    parser.add_argument("--wordless", action="store_true",
                        help="wordless export: no cards, labels, or pin "
                             "(awe A/B B arm)")
    parser.add_argument("--awe-ab", choices=("carded", "wordless"),
                        default=None,
                        help="awe A/B arm: carded (A) or wordless (B)")
    parser.add_argument("--allow-untranslated", action="store_true",
                        help="ship a locale variant with untranslated "
                             "fields listed in the manifest")
    args = parser.parse_args(argv)

    cfg = None
    if args.variant_config is not None:
        from hud_overlay.localize import load_variant_config

        cfg = load_variant_config(args.variant_config)
    locale = args.locale or (cfg or {}).get("locale")
    if cfg and args.locale and cfg.get("locale") not in (None, args.locale):
        parser.error(
            f"--locale {args.locale} contradicts variant config "
            f"locale {cfg.get('locale')}")
    wordless = bool(args.wordless or (cfg or {}).get("wordless"))
    awe_ab = args.awe_ab or (cfg or {}).get("awe_ab")
    if locale and not (cfg and cfg.get("translations")):
        parser.error(
            f"--locale {locale} needs --variant-config with translations")

    spec = load_spec(args.spec)
    duration = args.duration_sec
    if duration is None:
        duration = (cfg or {}).get("duration_sec") or float(spec.duration_sec)
    retimed = retime_spec(spec.model_dump(), float(duration))
    variant, manifest = apply_variant(
        retimed, locale=locale,
        translations=(cfg or {}).get("translations"),
        wordless=wordless, awe_ab=awe_ab,
        home_pin_label=(cfg or {}).get("home_pin_label"),
        allow_untranslated=args.allow_untranslated)
    manifest.update({
        "source_slug": spec.slug,
        "slug": variant.get("slug"),
        "duration_sec": float(duration),
        "variant_config": str(args.variant_config)
        if args.variant_config else None,
    })
    # Validate the variant spec before writing it.
    from sim_core.spec_schema import FilmSpec

    FilmSpec.model_validate(variant)

    import yaml

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(variant, sort_keys=False,
                                  allow_unicode=True), encoding="utf-8")
    manifest_path = out.with_suffix(out.suffix + ".variant.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    kind = "wordless" if wordless else (locale or f"{float(duration):g}s")
    print(f"Wrote {out} ({kind} variant of {spec.slug}); "
          f"manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
