"""Gate A2: packaging claims and script contract (Rig v6 Phase 1).

Title rules from D10: hard fail over 55 chars or with a colon subtitle.
Warn when the title sits outside the 31 to 45 char band. Every numeric
claim must match truth_summary within its tolerance. A range truth value
needs range wording, about or to, in the claim text.

Script contract (script brainstorm + synthesis Phase 1): Card 1
states the end result, names the object, carries one number, stays
under 8 words, no question, no "Did you know". One hero number per
film (two for comparison films). Time-compression factor declared
in the spec and disclosed in SCRIPT.md.

Migration rule, so existing films do not all fail at once: the
contract hard-fails when the spec opts in with
packaging.script_contract: v6, and also for any schema_version>=3
five-card film that carries camera.shot (a v6 re-shot film), even
without the opt-in; opting out is no escape for new shot films.
Legacy raw schema-v3 five-card specs without camera.shot and
without the opt-in get the same findings as warnings, which is
the migration debt list; a film opts in when its cards are re-cut
to the contract. Legacy non-five-card specs skip the contract.
Opt-in declaration shape (raw spec keys; the pydantic schema
ignores them today and formalizes them in a later schema pass):

    packaging:
      script_contract: v6
      hero_object: Voyager 1
      hero_number: 24            # or [100000, 1000000] if comparison
      comparison: false
      time_compression:
        factor: 1577880          # sim seconds per real second, or 1
        disclosure: "Time runs 1,577,880 times faster than real time."
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

TITLE_MAX_CHARS = 55
TITLE_BAND = (31, 45)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _lookup(truth: dict, key: str | None) -> Any:
    if not key:
        return None
    node: Any = truth
    for part in str(key).split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _range_bounds(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, dict):
        return None
    low = value.get("min", value.get("low"))
    high = value.get("max", value.get("high"))
    if _is_number(low) and _is_number(high):
        return float(low), float(high)
    return None


def check_packaging(packaging: dict, truth_summary: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors fail the gate."""
    errors: list[str] = []
    warnings: list[str] = []
    packaging = packaging or {}
    truth_summary = truth_summary or {}

    title = packaging.get("title")
    if not title or not str(title).strip():
        errors.append("packaging.title is missing")
    else:
        title = str(title).strip()
        if ":" in title:
            errors.append(f"title has a colon subtitle, not allowed: {title!r}")
        if len(title) > TITLE_MAX_CHARS:
            errors.append(f"title is {len(title)} chars, hard limit is {TITLE_MAX_CHARS}: {title!r}")
        elif not (TITLE_BAND[0] <= len(title) <= TITLE_BAND[1]):
            warnings.append(
                f"title is {len(title)} chars, outside the {TITLE_BAND[0]} to {TITLE_BAND[1]} char band: {title!r}"
            )

    claims = packaging.get("claims") or []
    if not isinstance(claims, list):
        errors.append("packaging.claims must be a list")
        return errors, warnings

    for index, claim in enumerate(claims):
        if not isinstance(claim, dict):
            errors.append(f"claim {index + 1} must be a mapping")
            continue
        label = str(claim.get("label") or claim.get("truth_key") or f"claim {index + 1}")
        truth_key = claim.get("truth_key")
        if not truth_key:
            errors.append(f"{label}: claim has no truth_key")
            continue
        actual = _lookup(truth_summary, truth_key)
        if actual is None:
            errors.append(f"{label}: truth_key {truth_key!r} is missing from truth_summary")
            continue
        expected = claim.get("expected")
        if not _is_number(expected):
            errors.append(f"{label}: claim expected value must be a number, got {expected!r}")
            continue
        expected = float(expected)
        tol = claim.get("tol")
        tol = float(tol) if _is_number(tol) else max(1e-9, abs(expected) * 1e-9)

        bounds = _range_bounds(actual)
        if bounds is not None:
            low, high = bounds
            text = " ".join(
                str(claim.get(key) or "") for key in ("label", "text", "display", "value_text")
            )
            if not re.search(r"\b(about|to)\b", text, flags=re.IGNORECASE):
                errors.append(
                    f"{label}: truth is a range {low:g} to {high:g}, claim text needs range wording (about or to)"
                )
            # Hard fail (Rig v5, JARVIS D7): the exact midpoint of a
            # range asserted as the value, without naming it as the
            # midpoint, claims a precision the range does not support.
            midpoint = (low + high) / 2.0
            if abs(expected - midpoint) <= max(1e-9, abs(midpoint) * 1e-9) \
                    and "midpoint" not in text.lower():
                errors.append(
                    f"{label}: expected {expected:g} is the exact midpoint "
                    f"of range {low:g} to {high:g}; state the range or "
                    "label the value as the midpoint")
            if expected < low - tol or expected > high + tol:
                errors.append(
                    f"{label}: expected {expected:g} is outside the truth range {low:g} to {high:g} (tol {tol:g})"
                )
            continue

        if not _is_number(actual):
            errors.append(f"{label}: truth value for {truth_key!r} is not numeric: {actual!r}")
            continue
        if abs(float(actual) - expected) > tol:
            errors.append(
                f"{label}: claim says {expected:g}, truth_summary says {float(actual):g} (tol {tol:g})"
            )
    return errors, warnings



# --- Rig v6 script contract -------------------------------------------------
#
# Form checks only. Whether Card 1 truly states the end result (and
# not a setup dressed as one) stays a human review call; the gate
# checks the measurable shape: named object present, one number,
# under 8 words, no question, no "Did you know", hero number
# declared and on Card 1 or 5, time-compression factor declared in
# spec and disclosed in SCRIPT.md.

_NUMBER_RE = re.compile(r"\d[\d,]*\.?\d*")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'.,-]*")
_SETUP_OPENERS = ("did you know", "this is", "meet ", "welcome",
                  "in this video", "have you ever")


def _card_text(card: dict) -> str:
    parts = []
    headline = card.get("headline")
    if isinstance(headline, (list, tuple)):
        parts.extend(str(x) for x in headline)
    elif headline:
        parts.append(str(headline))
    for key in ("header", "title", "takeaway"):
        if card.get(key):
            parts.append(str(card[key]))
    for row in card.get("rows") or []:
        if isinstance(row, dict):
            parts.extend(str(row[k]) for k in ("label", "value", "unit")
                         if row.get(k) is not None)
    return " ".join(parts)


def _numbers_in(text: str) -> list[float]:
    out = []
    for token in _NUMBER_RE.findall(text or ""):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return out


def _actor_object_names(spec: dict) -> list[str]:
    names = []
    for actor in spec.get("actors") or []:
        if not isinstance(actor, dict):
            continue
        for body in actor.get("bodies") or []:
            if isinstance(body, dict) and body.get("name"):
                names.append(str(body["name"]))
            elif isinstance(body, str):
                names.append(body)
        for rung in actor.get("rungs") or []:
            names.append(str(rung))
        if actor.get("home_reference"):
            names.append(str(actor["home_reference"]))
    return names


def _suggested_time_factor(spec: dict) -> float | None:
    """Sim-seconds-per-real-second from the clock schedule, if any."""
    rates = []
    for block_name in ("timeline", "epoch"):
        block = spec.get(block_name) or {}
        for knot in block.get("clock_schedule") or []:
            if isinstance(knot, dict) and _is_number(knot.get("rate_yr_per_sec")):
                rates.append(abs(float(knot["rate_yr_per_sec"])))
    if not rates or max(rates) == 0:
        return None
    return max(rates) * 365.25 * 24 * 3600


def _factor_in_script(factor: float, script_text: str) -> bool:
    text = (script_text or "").lower()
    if not text:
        return False
    forms = {f"{factor:g}", f"{factor:,.0f}", f"{factor:,.2f}",
             f"{factor:.2e}", f"{factor:.1e}"}
    if any(form.lower() in text for form in forms):
        return True
    for match in re.finditer(
            r"([\d][\d,]*\.?\d*)\s*(?:x|times)\s+faster", text):
        try:
            got = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        if factor and abs(got - factor) / factor < 0.05:
            return True
    return False


def check_script_contract(spec: dict,
                          script_text: str | None = None
                          ) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for the v6 script contract.

    Hard errors when packaging.script_contract == "v6", and also
    for schema_version>=3 five-card films carrying camera.shot
    (v6 re-shot films) even without the opt-in. Legacy raw v3
    five-card specs without camera.shot get warnings (migration
    debt). Legacy specs without five cards skip clean.
    """
    spec = spec or {}
    packaging = spec.get("packaging") or {}
    hud = spec.get("hud") or {}
    cards = hud.get("cards") or []
    if hud.get("format") != "five_cards_v1" or len(cards) != 5:
        return [], []
    opted_in = str(packaging.get("script_contract") or "").lower() == "v6"
    try:
        schema_version = int(spec.get("schema_version", 1) or 1)
    except (TypeError, ValueError):
        schema_version = 1
    camera = spec.get("camera") or {}
    has_shot = isinstance(camera, dict) and bool(camera.get("shot"))
    # A re-shot (camera.shot) v3+ film is new v6 work: the contract
    # is mandatory there, opt-in or not. Only legacy raw five-card
    # films stay warn-only.
    hard = opted_in or (schema_version >= 3 and has_shot)
    findings: list[str] = []

    card1 = cards[0]
    headline = card1.get("headline") or card1.get("header") or ""
    headline_text = " ".join(str(x) for x in headline) \
        if isinstance(headline, (list, tuple)) else str(headline)
    words = _WORD_RE.findall(headline_text)
    if len(words) >= 8:
        findings.append(
            f"Card 1 headline has {len(words)} words, contract is "
            f"under 8: {headline_text!r}")
    if "?" in headline_text:
        findings.append(
            f"Card 1 is a question, contract is a concrete claim: "
            f"{headline_text!r}")
    low = headline_text.strip().lower()
    for opener in _SETUP_OPENERS:
        if low.startswith(opener):
            findings.append(
                f"Card 1 opens with setup wording {opener!r}, "
                "contract states the end result first")
            break
    if "did you know" in low:
        findings.append("Card 1 says 'Did you know', banned by the contract")

    hero_object = str(packaging.get("hero_object") or "").strip()
    # The object name may itself carry a number (Voyager 1); that is
    # the name, not a second hero number.
    countable = headline_text
    for name in [hero_object] + _actor_object_names(spec):
        if name and name.lower() in countable.lower():
            countable = re.sub(re.escape(name), " ", countable,
                               flags=re.IGNORECASE)
            break
    numbers = _numbers_in(countable)
    if len(numbers) != 1:
        findings.append(
            f"Card 1 headline carries {len(numbers)} numbers, "
            "contract is exactly one (counter readout does not count)")

    if hero_object:
        if hero_object.lower() not in headline_text.lower():
            findings.append(
                f"Card 1 does not name the declared hero object "
                f"{hero_object!r}: {headline_text!r}")
    else:
        names = _actor_object_names(spec)
        named = any(
            name.lower() in headline_text.lower()
            or any(len(tok) > 2 and tok.lower() in headline_text.lower()
                   for tok in re.split(r"[^A-Za-z0-9]+", name))
            for name in names)
        if hard:
            findings.append(
                "packaging.hero_object is not declared; the contract "
                "needs the named object stated so Card 1 can be "
                "checked against it")
        elif names and not named:
            findings.append(
                "Card 1 names no actor object "
                f"({', '.join(names[:4])}); contract names the object")

    # One hero number per film, two for comparison films.
    hero = packaging.get("hero_number")
    comparison = bool(packaging.get("comparison"))
    hero_values: list[float] = []
    if isinstance(hero, (list, tuple)):
        hero_values = [float(v) for v in hero if _is_number(v)]
    elif _is_number(hero):
        hero_values = [float(hero)]
    want = 2 if comparison else 1
    if not hero_values:
        findings.append(
            "packaging.hero_number is not declared; contract is one "
            "hero number per film (two for comparison films)")
    elif len(hero_values) != want:
        findings.append(
            f"packaging.hero_number declares {len(hero_values)} "
            f"values, contract is {want} "
            f"({'comparison' if comparison else 'single-hero'} film)")
    else:
        on_card = _numbers_in(_card_text(cards[0])) \
            + _numbers_in(_card_text(cards[4]))
        for value in hero_values:
            if not any(abs(got - value) <= max(1e-9, abs(value) * 0.01)
                       for got in on_card):
                findings.append(
                    f"hero number {value:g} appears on neither "
                    "Card 1 nor Card 5")

    # Time-compression disclosure: factor in spec, disclosed in SCRIPT.
    compression = packaging.get("time_compression") or {}
    factor = compression.get("factor") if isinstance(compression, dict) else None
    if not _is_number(factor) or float(factor) <= 0:
        suggested = _suggested_time_factor(spec)
        hint = (f" (clock schedule implies about {suggested:,.0f}x)"
                if suggested else "")
        findings.append(
            "packaging.time_compression.factor is not declared; "
            f"contract requires the factor in spec and SCRIPT.md{hint}")
    elif float(factor) != 1.0:
        if script_text is None:
            findings.append(
                "SCRIPT.md not available to check the "
                f"time-compression disclosure (factor {float(factor):g})")
        elif not _factor_in_script(float(factor), script_text):
            findings.append(
                f"SCRIPT.md does not disclose the declared "
                f"time-compression factor {float(factor):g} "
                "(state it as a number, e.g. 'N times faster')")

    if hard:
        return findings, []
    return [], [f"script contract v6 (warn-only legacy migration "
                f"until packaging.script_contract: v6): {f}"
                for f in findings]


# --- Rig v6 Phase 2 look guards ---------------------------------------------
#
# Raw-spec mirror of the LookSpec/FilmSpec guards, so Gate A2 catches
# a spec that bypassed schema load. All three features are opt-in, so
# these are hard errors with no legacy warn-only path: Milky Way band
# peak luma capped, star glare awe only, jets/dust torus only on the
# pinned active black holes with a citation (D2/D6).

MILKY_WAY_BAND_PEAK_LUMA_MAX = 0.045
ACTIVE_JET_BLACK_HOLES = ("M87*", "TON 618")
_JET_NAME_ALIASES = {
    "m87*": "M87*", "m87": "M87*", "messier 87*": "M87*",
    "ton 618": "TON 618", "ton618": "TON 618",
}


def check_phase2_look_guards(spec: dict) -> list[str]:
    """Errors for Phase 2 look declarations. Empty means clean."""
    errors: list[str] = []
    spec = spec or {}
    look = spec.get("look") or {}
    if not isinstance(look, dict):
        return ["look must be a mapping"]
    packaging = spec.get("packaging") or {}

    peak = look.get("milky_way_band_peak_luma")
    if peak is not None:
        if not _is_number(peak) or float(peak) <= 0:
            errors.append(
                f"look.milky_way_band_peak_luma must be positive, got {peak!r}")
        elif float(peak) > MILKY_WAY_BAND_PEAK_LUMA_MAX:
            errors.append(
                f"look.milky_way_band_peak_luma {float(peak):g} exceeds "
                f"the {MILKY_WAY_BAND_PEAK_LUMA_MAX:g} cap (Rig v6 D2)")

    if look.get("star_glare") and not (
            isinstance(packaging, dict) and packaging.get("awe_film")):
        errors.append(
            "look.star_glare is awe films only: declare "
            "packaging.awe_film: true or turn star_glare off")

    for field in ("black_hole_jets", "black_hole_dust_torus"):
        names = look.get(field) or []
        if not isinstance(names, list):
            errors.append(f"look.{field} must be a list of black hole names")
            continue
        for name in names:
            canon = _JET_NAME_ALIASES.get(
                " ".join(str(name).strip().split()).lower(),
                " ".join(str(name).strip().split()))
            if canon not in ACTIVE_JET_BLACK_HOLES:
                errors.append(
                    f"look.{field} names {name!r}: jets and dust torus "
                    f"are only allowed on the pinned active black holes "
                    f"{list(ACTIVE_JET_BLACK_HOLES)} (Rig v6 D6); "
                    "dormant black holes and Sgr A* get no jets")
    if look.get("black_hole_jets") and not str(
            look.get("black_hole_jets_citation") or "").strip():
        errors.append(
            "look.black_hole_jets needs look.black_hole_jets_citation: "
            "jets are cited active-AGN physics, not decoration (D6)")
    return errors


# --- Rig v6 Phase 3 hero-world guards ---------------------------------------
#
# Raw-spec mirror of the Phase 3 schema guards: opt-in features need
# the actor kind that draws them, slope gain is capped, and a slope
# gain other than 1.0 must be disclosed in SCRIPT.md with its value
# (display exaggeration is declared, never silent).

DEM_SLOPE_GAIN_MAX = 4.0
PHASE3_BOOL_FEATURES = (
    "hero_world_texture",
    "solid_cutaway_walls",
    "aurora_ovals",
    "dipole_loops",
    "magnetopause_bow_edge",
    "solar_wind_streaks",
    "eclipse_umbra_track",
)
PHASE3_FEATURE_ACTOR_KINDS = {
    "solid_cutaway_walls": "interior",
    "aurora_ovals": "magnetosphere",
    "dipole_loops": "magnetosphere",
    "magnetopause_bow_edge": "magnetosphere",
    "solar_wind_streaks": "magnetosphere",
    "eclipse_umbra_track": "eclipse",
}
_PHASE3_ACTOR_FEATURES = {
    "interior": {"solid_cutaway_walls", "hero_world_texture"},
    "eclipse": {"eclipse_umbra_track", "hero_world_texture"},
    "magnetosphere": {"aurora_ovals", "dipole_loops",
                      "magnetopause_bow_edge", "solar_wind_streaks",
                      "hero_world_texture"},
}


def _slope_gain_in_script(gain: float, script_text: str) -> bool:
    text = (script_text or "").lower()
    if "slope gain" not in text:
        return False
    forms = {f"{gain:g}", f"{gain:.1f}", f"{gain:.2f}"}
    return any(re.search(
        r"slope gain[^0-9]{0,24}" + re.escape(form) + r"\b", text)
        for form in forms)


def check_phase3_look_guards(spec: dict,
                             script_text: str | None = None) -> list[str]:
    """Errors for Phase 3 declarations. Empty means clean."""
    errors: list[str] = []
    spec = spec or {}
    look = spec.get("look") or {}
    if not isinstance(look, dict):
        return ["look must be a mapping"]
    actors = [a for a in (spec.get("actors") or []) if isinstance(a, dict)]
    kinds = {str(a.get("kind") or "") for a in actors}

    declared: set[str] = set()
    gains: list[float] = []

    def _check_gain(value: Any, where: str) -> None:
        if value is None:
            return
        if not _is_number(value) or not (0.0 < float(value) <= DEM_SLOPE_GAIN_MAX):
            errors.append(
                f"{where}.dem_slope_gain must be in "
                f"(0, {DEM_SLOPE_GAIN_MAX:g}], got {value!r}")
        elif float(value) != 1.0:
            gains.append(float(value))

    for feature in PHASE3_BOOL_FEATURES:
        value = look.get(feature)
        if value is not None and not isinstance(value, bool):
            errors.append(f"look.{feature} must be true or false, got {value!r}")
        elif value:
            declared.add(feature)
    _check_gain(look.get("dem_slope_gain"), "look")

    for actor in actors:
        kind = str(actor.get("kind") or "")
        allowed = _PHASE3_ACTOR_FEATURES.get(kind, set())
        for feature in PHASE3_BOOL_FEATURES:
            if feature not in actor:
                continue
            if feature not in allowed:
                errors.append(
                    f"actor {actor.get('id', kind)} ({kind}) declares "
                    f"{feature}, which a {kind} actor does not draw")
            elif not isinstance(actor[feature], bool):
                errors.append(
                    f"actor {actor.get('id', kind)}.{feature} must be "
                    f"true or false, got {actor[feature]!r}")
            elif actor[feature]:
                declared.add(feature)
        if "dem_slope_gain" in actor:
            if kind not in _PHASE3_ACTOR_FEATURES:
                errors.append(
                    f"actor {actor.get('id', kind)} ({kind}) declares "
                    "dem_slope_gain, which only interior, eclipse and "
                    "magnetosphere actors carry")
            _check_gain(actor.get("dem_slope_gain"),
                        f"actor {actor.get('id', kind)}")

    for feature in sorted(declared):
        kind = PHASE3_FEATURE_ACTOR_KINDS.get(feature)
        if kind and kind not in kinds:
            errors.append(
                f"{feature} needs a {kind} actor to draw it; this "
                f"film has actor kinds {sorted(kinds)}")

    if len(set(gains)) > 1:
        errors.append(
            f"dem_slope_gain declared with conflicting values "
            f"{sorted(set(gains))}; declare one value")
    elif gains:
        gain = gains[0]
        if script_text is None:
            errors.append(
                f"SCRIPT.md not available to check the slope gain "
                f"{gain:g} disclosure")
        elif not _slope_gain_in_script(gain, script_text):
            errors.append(
                f"SCRIPT.md does not disclose slope gain {gain:g} "
                "(state 'slope gain N' with the declared value; "
                "relief exaggeration is declared, never silent)")
    return errors


# --- Rig v6 Phase 4 hypothetical Card 1 guard -------------------------------
#
# A staged encounter (the pulsar flyby) is hypothetical and says so
# on Card 1, in the packaging declaration, and in SCRIPT.md. The
# declaration chain is hard, with no legacy warn-only path: these
# are new opt-in declarations, so a film that carries one and
# breaks the chain fails Gate A2 instead of shipping a flyby that
# reads as a real approaching pulsar. The schema mirrors the chain
# at load (FilmSpec.check_phase4_declarations and the part A
# PulsarPerturberSpec card1_text check); this guard reads the raw
# spec so a hand-edited or schema-bypassing spec still fails.

HYPOTHETICAL_CARD1_WORD = "hypothetical"
_HYPOTHETICAL_RE = re.compile(r"\bhypothetical\b", re.IGNORECASE)


def _perturber_blocks(spec: dict) -> list[dict]:
    blocks = []
    for actor in spec.get("actors") or []:
        if isinstance(actor, dict) and isinstance(
                actor.get("perturber"), dict):
            blocks.append(actor["perturber"])
    return blocks


def check_hypothetical_card1_guard(
        spec: dict, script_text: str | None = None) -> list[str]:
    """Errors for the hypothetical declaration chain. Empty is clean.

    Clean cases: no hypothetical declaration anywhere (ordinary
    film), or a fully declared hypothetical film whose Card 1
    headline carries the word, whose perturber card1_text matches
    that headline, with a stated basis and a SCRIPT.md disclosure.
    """
    errors: list[str] = []
    spec = spec or {}
    packaging = spec.get("packaging") or {}
    if not isinstance(packaging, dict):
        return ["packaging must be a mapping"]
    perturbers = _perturber_blocks(spec)
    perturber_hypothetical = any(
        bool(p.get("hypothetical")) for p in perturbers)
    declared = bool(packaging.get("hypothetical"))

    hud = spec.get("hud") or {}
    cards = hud.get("cards") or [] if isinstance(hud, dict) else []
    card1_headline = ""
    if cards and isinstance(cards[0], dict):
        headline = cards[0].get("headline") or cards[0].get("header") or ""
        card1_headline = " ".join(str(x) for x in headline) \
            if isinstance(headline, (list, tuple)) else str(headline)
    card1_says_it = bool(_HYPOTHETICAL_RE.search(card1_headline))

    if not declared and not perturber_hypothetical:
        if card1_says_it:
            errors.append(
                "Card 1 says 'Hypothetical' but "
                "packaging.hypothetical is not declared; declare "
                "the hypothetical film and its basis, or reword "
                "Card 1")
        return errors

    if perturber_hypothetical and not declared:
        errors.append(
            "perturber is hypothetical but packaging.hypothetical "
            "is not declared; a hypothetical encounter is declared "
            "in packaging and stated on Card 1")
    if declared and not str(
            packaging.get("hypothetical_basis") or "").strip():
        errors.append(
            "packaging.hypothetical needs "
            "packaging.hypothetical_basis stating what is invented "
            "and what is typical or measured")

    if hud.get("format") != "five_cards_v1" or len(cards) != 5:
        errors.append(
            "hypothetical film has no five-card Card 1 to state "
            "'Hypothetical' on; the word belongs on Card 1, not "
            "only in the description")
    elif not card1_says_it:
        errors.append(
            f"Card 1 headline {card1_headline!r} does not contain "
            "the word 'Hypothetical'; a hypothetical encounter is "
            "stated on Card 1 (Rig v6 Phase 4)")

    for perturber in perturbers:
        card1_text = str(perturber.get("card1_text") or "").strip()
        if not card1_text:
            errors.append(
                "perturber.card1_text is missing; it records the "
                "exact Card 1 wording that states the hypothetical")
        elif not _HYPOTHETICAL_RE.search(card1_text):
            errors.append(
                f"perturber.card1_text {card1_text!r} does not "
                "contain the word 'Hypothetical'")
        elif card1_headline and " ".join(card1_text.split()).lower() != \
                " ".join(card1_headline.split()).lower():
            errors.append(
                f"perturber.card1_text {card1_text!r} does not match "
                f"the Card 1 headline {card1_headline!r}; the "
                "declaration records the exact on-screen wording")

    if script_text is None:
        errors.append(
            "SCRIPT.md not available to check the hypothetical "
            "disclosure")
    elif not _HYPOTHETICAL_RE.search(script_text):
        errors.append(
            "SCRIPT.md does not state that the encounter is "
            "hypothetical (what is invented, what is typical)")
    return errors


def _load_spec(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    data = yaml.safe_load(text)
    return data if isinstance(data, dict) else {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate A2 claim check")
    parser.add_argument("spec_yaml", help="film spec YAML with a packaging block")
    parser.add_argument("truth_summary_json", help="truth_summary.json from the bake")
    args = parser.parse_args(argv)

    spec = _load_spec(Path(args.spec_yaml))
    packaging = spec.get("packaging") if isinstance(spec.get("packaging"), dict) else spec
    truth = json.loads(Path(args.truth_summary_json).read_text(encoding="utf-8"))
    if isinstance(truth.get("truth_summary"), dict):
        truth = truth["truth_summary"]

    errors, warnings = check_packaging(packaging, truth)
    script_path = Path(args.spec_yaml).parent / "SCRIPT.md"
    script_text = script_path.read_text(encoding="utf-8") \
        if script_path.exists() else None
    contract_errors, contract_warnings = check_script_contract(
        spec, script_text=script_text)
    errors.extend(contract_errors)
    warnings.extend(contract_warnings)
    errors.extend(check_phase2_look_guards(spec))
    errors.extend(check_phase3_look_guards(spec, script_text=script_text))
    errors.extend(check_hypothetical_card1_guard(
        spec, script_text=script_text))
    if int(spec.get("schema_version", 1) or 1) >= 3 and not (packaging.get("claims") or []):
        errors.append("schema v3 film declares no packaging claims; Gate A2 has nothing to check")
    for warning in warnings:
        print(f"WARN {warning}")
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"Gate A2 FAIL: {len(errors)} error(s), {len(warnings)} warning(s)")
        return 1
    print(f"Gate A2 PASS: 0 errors, {len(warnings)} warning(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
