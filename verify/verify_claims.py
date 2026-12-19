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

Log-time films (Rig v7 Phase 3) have no single factor: the rate
ramps over orders of magnitude. They declare the ramp instead,
and SCRIPT.md discloses both ends:

      time_compression:
        kind: log_ramp
        start_factor: 31557600            # first rate, sim s per real s
        end_factor: 1577880000000000      # peak rate
        disclosure: "Time compression ramps on a log scale from
          31,557,600 to 1,577,880,000,000,000 times faster..."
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
        if actor.get("primary_name"):
            names.append(str(actor["primary_name"]))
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


def _clock_schedule_rates(spec: dict) -> list[float]:
    rates = []
    for block_name in ("timeline", "epoch"):
        block = spec.get(block_name) or {}
        for knot in block.get("clock_schedule") or []:
            if isinstance(knot, dict) and _is_number(
                    knot.get("rate_yr_per_sec")):
                rates.append(abs(float(knot["rate_yr_per_sec"])))
    return rates


def check_time_compression(spec: dict,
                           script_text: str | None = None) -> list[str]:
    """Time-compression declaration findings for one spec.

    Constant-factor films declare ``factor``. Log-ramp films
    (``kind: log_ramp``) declare ``start_factor`` and
    ``end_factor``; both must appear in SCRIPT.md, the disclosure
    must say the rate ramps, and the declared ends must match the
    clock schedule's first and peak rates within 5 percent, so a
    ramp cannot hide behind one flattering number. Returns
    finding strings; the script contract decides hard vs warn.
    """
    packaging = (spec or {}).get("packaging") or {}
    compression = packaging.get("time_compression") or {}
    if not isinstance(compression, dict):
        return ["packaging.time_compression must be a mapping"]
    kind = str(compression.get("kind") or "constant").strip().lower()
    if kind == "log_ramp":
        findings: list[str] = []
        start = compression.get("start_factor")
        end = compression.get("end_factor")
        for name, value in (("start_factor", start), ("end_factor", end)):
            if not _is_number(value) or float(value) <= 0:
                findings.append(
                    f"packaging.time_compression.{name} is not declared; "
                    "a log_ramp film declares both ends of the ramp")
        if findings:
            return findings
        start_f, end_f = float(start), float(end)
        if end_f <= start_f:
            findings.append(
                f"log_ramp end_factor {end_f:g} does not exceed "
                f"start_factor {start_f:g}; that is not a ramp")
        disclosure = str(compression.get("disclosure") or "")
        if not re.search(r"\b(ramp|log)\b", disclosure, re.IGNORECASE):
            findings.append(
                "log_ramp disclosure must say the compression ramps "
                "(log scale), not state one factor")
        rates = _clock_schedule_rates(spec)
        if rates:
            sec_per_yr = 365.25 * 24 * 3600
            implied_start = rates[0] * sec_per_yr
            implied_peak = max(rates) * sec_per_yr
            if abs(start_f - implied_start) / implied_start > 0.05:
                findings.append(
                    f"log_ramp start_factor {start_f:g} disagrees with "
                    f"the clock schedule first rate (implies "
                    f"{implied_start:,.0f}x)")
            if abs(end_f - implied_peak) / implied_peak > 0.05:
                findings.append(
                    f"log_ramp end_factor {end_f:g} disagrees with "
                    f"the clock schedule peak rate (implies "
                    f"{implied_peak:,.0f}x)")
        if script_text is None:
            findings.append(
                "SCRIPT.md not available to check the log_ramp "
                "time-compression disclosure")
        else:
            for name, value in (("start", start_f), ("end", end_f)):
                if not _factor_in_script(value, script_text):
                    findings.append(
                        f"SCRIPT.md does not disclose the log_ramp "
                        f"{name} factor {value:g} (state both ends "
                        "as numbers)")
            if not re.search(r"\b(ramp|log)\b", script_text,
                             re.IGNORECASE):
                findings.append(
                    "SCRIPT.md log_ramp disclosure must say the "
                    "compression ramps on a log scale")
        return findings
    if kind != "constant":
        return [f"packaging.time_compression.kind {kind!r} is not "
                "constant or log_ramp"]
    factor = compression.get("factor")
    if not _is_number(factor) or float(factor) <= 0:
        suggested = _suggested_time_factor(spec)
        hint = (f" (clock schedule implies about {suggested:,.0f}x)"
                if suggested else "")
        return ["packaging.time_compression.factor is not declared; "
                f"contract requires the factor in spec and SCRIPT.md{hint}"]
    if float(factor) == 1.0:
        return []
    if script_text is None:
        return ["SCRIPT.md not available to check the "
                f"time-compression disclosure (factor {float(factor):g})"]
    if not _factor_in_script(float(factor), script_text):
        return [f"SCRIPT.md does not disclose the declared "
                f"time-compression factor {float(factor):g} "
                "(state it as a number, e.g. 'N times faster')"]
    return []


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
    # A range pair ("24 to 39") is one quantity for the word cap,
    # same as the number count below (Rig v7 P4 range truth).
    words = _WORD_RE.findall(re.sub(
        r"[\d,]+(?:\.\d+)?\s+to\s+[\d,]+(?:\.\d+)?", "1",
        headline_text, flags=re.IGNORECASE))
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
    # A range headline ("24 to 39 light-days") states one quantity
    # with range truth (Rig v7 P4); collapse the pair before the
    # exactly-one-number count. hero_number then declares both ends
    # as a two-value comparison list.
    countable = re.sub(
        r"[\d,]+(?:\.\d+)?\s+to\s+[\d,]+(?:\.\d+)?", "1", countable,
        flags=re.IGNORECASE)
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

    # Time-compression disclosure: constant factor, or both ends
    # of a log ramp, declared in spec and disclosed in SCRIPT.
    findings.extend(check_time_compression(spec, script_text=script_text))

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

    # House ambient cap: night-side fill above 0.01 lifts dark
    # discs over the occupancy luma floor and buys scene occupancy
    # the geometry did not earn. Occupancy shortfalls take a named
    # occupancy_waiver_reason instead.
    ambient = look.get("ambient_emission")
    if ambient is not None:
        if not _is_number(ambient) or float(ambient) < 0:
            errors.append(
                f"look.ambient_emission must be a non-negative "
                f"number, got {ambient!r}")
        elif float(ambient) > 0.01:
            errors.append(
                f"look.ambient_emission {float(ambient):g} exceeds "
                "the house cap 0.01; occupancy is not bought with "
                "night-side fill (declare "
                "look.occupancy_waiver_reason instead)")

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

    # Render polish grade occupancy guard, raw mirror of the
    # LookSpec validator: shadow lift caps at 0.01 and the
    # combined grade may not lift the background over the
    # 10/255 occupancy floor. Volumetric glow has no consumer,
    # so a nonzero declaration is a phantom field.
    from sim_core.grade_guard import grade_occupancy_error

    grade_vals: dict[str, float] = {}
    for field, default in (("grade_shadow_lift", 0.0),
                           ("grade_gamma", 1.0),
                           ("grade_gain", 1.0),
                           ("grade_saturation", 1.0)):
        value = look.get(field, default)
        if not _is_number(value):
            errors.append(
                f"look.{field} must be a number, got {value!r}")
            value = default
        grade_vals[field] = float(value)
    grade_err = grade_occupancy_error(
        look.get("background") or look.get("bg_hex") or "#05070B",
        grade_vals["grade_shadow_lift"], grade_vals["grade_gamma"],
        grade_vals["grade_gain"], grade_vals["grade_saturation"])
    if grade_err:
        errors.append(grade_err)
    glow = look.get("volumetric_glow_strength", 0.0)
    if not _is_number(glow):
        errors.append(
            f"look.volumetric_glow_strength must be a number, "
            f"got {glow!r}")
    elif float(glow) > 0.0:
        errors.append(
            "look.volumetric_glow_strength has no composite or "
            "scene consumer; remove the declaration "
            "(render_polish glow helpers are library-only until "
            "a consumer wires centre/radius/colour)")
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

# --- Rig v6 Phase 6 truth guards T6.1 to T6.8 ------------------------------
#
# Raw-spec mirror of the Phase 6 schema guards, so a hand-edited or
# schema-bypassing spec still fails Gate A2. Owning-module validators
# are imported lazily when sim_core is importable (the normal repo
# run); the raw checks below cover the same rules when it is not.
# Only declared Phase 6 blocks are checked, so legacy and
# extends-based specs without them stay clean.

PHASE6_FOREGROUND_CONTEXTS = (
    "planetary_ring", "asteroid_belt", "kuiper_belt",
    "meteor_stream", "tidal_stream", "debris_stream",
)
PHASE6_PULSAR_CLOSED_LOOPS = 12
PHASE6_PULSAR_OPEN_LINES = 16
PHASE6_PN_ORDERS = ("Newtonian", "1PN", "1PN + 2.5PN")


def _phase6_blocks(spec: dict) -> dict[str, Any]:
    scale_map = spec.get("scale_map") or {}
    phase6 = scale_map.get("phase6") or {} if isinstance(
        scale_map, dict) else {}
    packaging = spec.get("packaging") or {}
    actors = [a for a in (spec.get("actors") or [])
              if isinstance(a, dict)]
    blocks: dict[str, Any] = {
        "phase6": phase6 if isinstance(phase6, dict) else {},
        "packaging": packaging if isinstance(packaging, dict) else {},
        "actors": actors,
        "look": spec.get("look") or {},
    }
    for key in ("limb_foreground", "horizon_landmark",
                "foreground_parallax"):
        decl = blocks["phase6"].get(key)
        if not isinstance(decl, dict):
            decl = next((a for a in actors
                         if a.get("kind") == key), None)
        blocks[key] = decl if isinstance(decl, dict) else None
    shape = blocks["phase6"].get("script_shape")
    if not isinstance(shape, dict):
        shape = blocks["packaging"].get("script_shape")
    blocks["script_shape"] = shape if isinstance(shape, dict) else None
    essay = blocks["packaging"].get("caption_essay")
    if not isinstance(essay, dict) and blocks["script_shape"]:
        essay = blocks["script_shape"].get("caption_essay")
    blocks["caption_essay"] = essay if isinstance(essay, dict) else None
    peg = blocks["packaging"].get("calendar_peg")
    blocks["calendar_peg"] = peg if isinstance(peg, dict) else None
    return blocks


def check_phase6_guards(spec: dict,
                        script_text: str | None = None) -> list[str]:
    """Errors for Phase 6 declarations (T6.1 to T6.8). Empty is clean."""
    errors: list[str] = []
    spec = spec or {}
    blocks = _phase6_blocks(spec)
    look = blocks["look"] if isinstance(blocks["look"], dict) else {}
    packaging = blocks["packaging"]
    hud = spec.get("hud") or {}
    cards = hud.get("cards") or [] if isinstance(hud, dict) else []
    card_texts = [_card_text(c) for c in cards if isinstance(c, dict)]
    joined = (" ".join(card_texts) + " " + (script_text or "")).lower()

    def _validators():
        try:
            from sim_core import horizon_landmark, limb_foreground
            from sim_core import script_shapes
        except Exception as exc:
            raise ValueError(
                "phase6 validators failed to load: "
                f"{exc}") from exc
        return horizon_landmark, limb_foreground, script_shapes

    mods = _validators()

    # T6.1 horizon engulfment and T6.8 limb honesty.
    horizon = blocks["horizon_landmark"]
    if horizon is not None:
        if mods is not None:
            errors.extend(mods[0].validate_horizon_declaration(horizon))
            errors.extend(mods[2].validate_source_note(
                horizon.get("source_note"),
                horizon.get("source_note_card_index", 4)))
        else:
            bodies = [str(b) for b in (horizon.get("bodies") or [])]
            if "Sun" in bodies and not horizon.get(
                    "sun_engulfment_reveal"):
                errors.append(
                    "horizon_landmark draws the Sun at lunar distance "
                    "without sun_engulfment_reveal; the disc engulfs "
                    "the observer (T6.1)")
    limb = blocks["limb_foreground"]
    if limb is not None:
        if mods is not None:
            errors.extend(mods[1].validate_limb_declaration(limb))
        elif limb.get("claim_real_topography"):
            errors.append(
                "limb_foreground claims real topography from an "
                "unpinned DEM (T6.8)")
        exaggeration = limb.get("vertical_exaggeration")
        if _is_number(exaggeration) and float(exaggeration) != 1.0 \
                and "exaggerat" not in joined:
            errors.append(
                "limb_foreground vertical_exaggeration is not 1.0 "
                "and no card or script line discloses it (T6.8)")
    parallax = blocks["foreground_parallax"]
    if parallax is not None:
        if mods is not None:
            errors.extend(mods[1].validate_foreground_parallax(parallax))
        elif str(parallax.get("context") or "") not in \
                PHASE6_FOREGROUND_CONTEXTS:
            errors.append(
                "foreground_parallax context must be a ring, belt or "
                f"stream, got {parallax.get('context')!r} (T6.8)")

    # T6.7 script shape, caption essay, source note, calendar peg.
    shape = blocks["script_shape"]
    if shape is not None:
        if mods is not None:
            errors.extend(mods[2].validate_script_shape(
                shape, card_texts=card_texts))
            errors.extend(mods[2].validate_source_note(
                shape.get("source_note"),
                shape.get("source_note_card_index", 4)))
        elif str(shape.get("script_shape") or shape.get("shape") or "") \
                == "simultaneous_spin_race" and \
                shape.get("layout_mode") != "comparative_lineup":
            errors.append(
                "simultaneous_spin_race layout_mode must be "
                "comparative_lineup (T6.7)")
    essay = blocks["caption_essay"]
    if essay is not None:
        if mods is not None:
            errors.extend(mods[2].validate_caption_essay(
                essay, card_texts=card_texts))
        else:
            if not str(essay.get("established_physics") or "").strip():
                errors.append("caption_essay.established_physics is empty")
            interp = str(
                essay.get("theoretical_interpretation") or "").strip()
            if not interp:
                errors.append(
                    "caption_essay.theoretical_interpretation is empty")
            elif not re.search(r"\b(open|unresolved)\b", interp,
                               re.IGNORECASE):
                errors.append(
                    "caption_essay.theoretical_interpretation must "
                    "say the question is open or unresolved (T6.7)")
    if blocks["calendar_peg"] is not None and mods is not None:
        errors.extend(mods[2].validate_calendar_peg(
            blocks["calendar_peg"]))

    # T6.2 black-hole spin and speedup, T6.3 subring baseline.
    bh_declared = any(look.get(k) for k in (
        "phase6_disc_strands", "phase6_geodesic_orders",
        "phase6_subring_orders_declared", "phase6_lensing_halo"))
    spin = look.get("phase6_spin_a_star")
    spin_status = look.get("phase6_spin_status")
    if bh_declared or spin is not None or spin_status is not None:
        if spin is None or not spin_status:
            errors.append(
                "Phase 6 black-hole look needs phase6_spin_a_star "
                "and phase6_spin_status declared together (T6.2)")
        if spin_status == "assumed_model" and "assumed" not in joined:
            errors.append(
                "assumed black-hole spin is not labelled assumed on "
                "a card or in SCRIPT.md (T6.2)")
        orders = look.get("phase6_geodesic_orders") or []
        if orders and (len(set(orders)) != len(orders)
                       or any(o not in (0, 1, 2, 3) for o in orders)):
            errors.append(
                "phase6_geodesic_orders must be unique values in "
                f"0 to 3, got {orders!r}")
        start_w = look.get("phase6_field_width_start_rs")
        end_w = look.get("phase6_field_width_end_rs")
        if (start_w is None) != (end_w is None):
            errors.append(
                "phase6 field widths declare together or not at all")
        elif start_w is not None and float(start_w) <= float(end_w):
            errors.append(
                "phase6_field_width_start_rs must exceed the end "
                "width; the zoom goes inward")
        if look.get("phase6_subring_orders_declared") and \
                _is_number(spin) and float(spin) != 0.0 and \
                "non-spinning baseline" not in joined:
            errors.append(
                "subrings on a spinning hole need the words "
                "'non-spinning baseline' on a card or in SCRIPT.md; "
                "23.1x demagnification is the non-spinning value "
                "(T6.3)")

    # T6.6 pulsar damped visual spin.
    if look.get("phase6_pulsar_magnetosphere"):
        period = look.get("phase6_period_s")
        if not _is_number(period) or float(period) <= 0:
            errors.append(
                "phase6 pulsar magnetosphere needs phase6_period_s "
                "(T6.6)")
        else:
            true_hz = 1.0 / float(period)
            visual = look.get("phase6_visual_rev_per_sec")
            fps = float(spec.get("fps") or 30)
            if true_hz > 5.0:
                if look.get("phase6_spin_mode") != "damped_visual":
                    errors.append(
                        f"true spin {true_hz:g} Hz above 5 Hz must "
                        "declare phase6_spin_mode damped_visual (T6.6)")
                if not _is_number(visual) or float(visual) >= true_hz:
                    errors.append(
                        "damped visual rate must be declared and "
                        "slower than true spin (T6.6)")
            if _is_number(visual) and float(visual) > fps / 6.0:
                errors.append(
                    f"visual rate {float(visual):g} rev/s exceeds "
                    f"fps/6 = {fps / 6.0:g} at {fps:g} fps (T6.6)")
            if "slowed" not in joined and "slowdown" not in joined:
                errors.append(
                    "pulsar spin slowdown is not disclosed on a "
                    "card or in SCRIPT.md (T6.6)")
        if look.get("phase6_closed_loops") is not None and \
                int(look["phase6_closed_loops"]) != \
                PHASE6_PULSAR_CLOSED_LOOPS:
            errors.append(
                "phase6_closed_loops must equal the builder-fixed "
                f"{PHASE6_PULSAR_CLOSED_LOOPS}")
        if look.get("phase6_open_lines") is not None and \
                int(look["phase6_open_lines"]) != \
                PHASE6_PULSAR_OPEN_LINES:
            errors.append(
                "phase6_open_lines must equal the builder-fixed "
                f"{PHASE6_PULSAR_OPEN_LINES}")

    # Actor-carried declarations: T6.4 ensemble, T6.5 capture,
    # tidal stream, meteor stream, vector field.
    body_names: set[str] = set()
    for actor in blocks["actors"]:
        for body in actor.get("bodies") or []:
            body_names.add(str(
                body.get("name") if isinstance(body, dict)
                else body).strip().lower())
        for extra in actor.get("extra_bodies") or []:
            if isinstance(extra, dict) and extra.get("name"):
                body_names.add(str(extra["name"]).strip().lower())
    claims = {str(c.get("truth_key")): c
              for c in (packaging.get("claims") or [])
              if isinstance(c, dict)}
    for actor in blocks["actors"]:
        aid = actor.get("id", actor.get("kind", "actor"))
        ensemble = actor.get("ensemble")
        if isinstance(ensemble, dict):
            if not ensemble.get("ledger"):
                errors.append(
                    f"actor {aid} ensemble needs a ledger (T6.4)")
            if not isinstance(ensemble.get("selected_seed"), int):
                errors.append(
                    f"actor {aid} ensemble needs an integer "
                    "selected_seed (T6.4)")
            if ensemble.get("pn_order") not in PHASE6_PN_ORDERS:
                errors.append(
                    f"actor {aid} ensemble pn_order must be one of "
                    f"{list(PHASE6_PN_ORDERS)} (T6.4)")
            if bool(ensemble.get("gw_25pn")) != (
                    ensemble.get("pn_order") == "1PN + 2.5PN"):
                errors.append(
                    f"actor {aid} ensemble gw_25pn disagrees with "
                    "pn_order (T6.4)")
            if not packaging.get("hypothetical"):
                errors.append(
                    "ensemble film must declare "
                    "packaging.hypothetical; the selected start is "
                    "one of many (T6.4)")
            k_claim = claims.get("ensemble_k")
            n_claim = claims.get("ensemble_n")
            if k_claim is not None and n_claim is not None:
                k_val = k_claim.get("expected")
                n_val = n_claim.get("expected")
                if _is_number(k_val) and _is_number(n_val) and not (
                        str(int(k_val)) in joined
                        and str(int(n_val)) in joined):
                    errors.append(
                        "ensemble base rate "
                        f"{int(k_val)} in {int(n_val)} is not stated "
                        "on a card or in SCRIPT.md (T6.4)")
        capture = actor.get("capture")
        if isinstance(capture, dict):
            radius = capture.get("capture_radius_rs")
            if not _is_number(radius) or float(radius) <= 0:
                errors.append(
                    f"actor {aid} capture_radius_rs must be "
                    "positive Schwarzschild radii (T6.5)")
            if list(capture.get("counter_keys") or []) != [
                    "swallowed_count", "survived_count"]:
                errors.append(
                    f"actor {aid} capture counter_keys must be "
                    "swallowed_count and survived_count (T6.5)")
            total = capture.get("n", actor.get("count"))
            expected = capture.get("expected_final") or {}
            if expected and _is_number(total) and sum(
                    int(v) for v in expected.values()) != int(total):
                errors.append(
                    f"actor {aid} capture expected_final does not "
                    "sum to the pulsar total (T6.5)")
        tidal = actor.get("tidal_disruption")
        if isinstance(tidal, dict):
            exponent = tidal.get("fallback_exponent")
            if exponent is not None and (
                    not _is_number(exponent)
                    or abs(float(exponent) + 5.0 / 3.0) > 1e-3):
                errors.append(
                    f"actor {aid} fallback_exponent must be -5/3, "
                    f"got {exponent!r}")
            if tidal.get("visible_before_breach"):
                errors.append(
                    f"actor {aid} tidal stream must not be visible "
                    "before the breach")
            for key in ("donor_body", "bh_body"):
                name = str(tidal.get(key) or "").strip().lower()
                if name and body_names and name not in body_names:
                    errors.append(
                        f"actor {aid} tidal {key} {tidal.get(key)!r} "
                        "is not a film body")
            if tidal.get("donor_orbit") not in (
                    None, "near_parabolic", "integrated"):
                errors.append(
                    f"actor {aid} tidal donor_orbit "
                    f"{tidal.get('donor_orbit')!r} must be "
                    "near_parabolic or integrated")
            # Non-opt-in bound-fraction guard. Every tidal film
            # states a bound share in its script, so every tidal
            # film carries a tidal_bound_fraction claim for Gate A2
            # to check against the bake on every run. The heavy
            # particle bake test is opt-in; this claim is not. A
            # missing claim, or a tolerance wide enough to pass any
            # fraction, fails here instead of shipping a half-bound
            # line over a bake that bound everything.
            bound_claim = claims.get("tidal_bound_fraction")
            if bound_claim is None:
                errors.append(
                    f"actor {aid} tidal film declares no "
                    "tidal_bound_fraction claim; Gate A2 cannot "
                    "check the script bound share against the bake")
            else:
                expected = bound_claim.get("expected")
                tol = bound_claim.get("tol")
                if not _is_number(expected) or not (
                        0.0 <= float(expected) <= 1.0):
                    errors.append(
                        "tidal_bound_fraction claim expected must "
                        f"be a fraction in [0, 1], got {expected!r}")
                if not _is_number(tol) or not (
                        0.0 < float(tol) <= 0.1):
                    errors.append(
                        "tidal_bound_fraction claim tol must be in "
                        f"(0, 0.1], got {tol!r}; a wider tolerance "
                        "passes any bound share")
        meteor = actor.get("meteor_stream")
        if isinstance(meteor, dict):
            if not _is_number(meteor.get("zhr")) or \
                    float(meteor["zhr"]) <= 0:
                errors.append(
                    f"actor {aid} meteor_stream zhr must be positive")
            if not _is_number(meteor.get("entry_speed_km_s")) or \
                    float(meteor["entry_speed_km_s"]) <= 0:
                errors.append(
                    f"actor {aid} meteor_stream entry_speed_km_s "
                    "must be positive")
            if not str(meteor.get("citation") or "").strip():
                errors.append(
                    f"actor {aid} meteor_stream needs a citation")
            for key in ("peak_month_day", "active_start_month_day",
                        "active_end_month_day"):
                value = str(meteor.get(key) or "")
                if value and not re.fullmatch(r"\d{2}-\d{2}", value):
                    errors.append(
                        f"actor {aid} meteor_stream {key} must be "
                        f"MM-DD, got {value!r}")
        vector = actor.get("vector_field")
        if isinstance(vector, dict):
            for radius in vector.get("shell_radii_re") or []:
                if not _is_number(radius) or float(radius) < 1.0:
                    errors.append(
                        f"actor {aid} vector_field shell radius "
                        f"{radius!r} is inside Earth; exterior "
                        "shells sit at or above 1.0 Earth radii")
            for radius in vector.get("cutaway_radii_km") or []:
                if not _is_number(radius) or not (
                        0.0 < float(radius) <= 6371.0):
                    errors.append(
                        f"actor {aid} vector_field cutaway radius "
                        f"{radius!r} km is outside Earth")
            if not str(vector.get("source_note") or "").strip():
                errors.append(
                    f"actor {aid} vector_field needs a source_note")
    score = spec.get("score") or {}
    sonification = score.get("sonification") if isinstance(
        score, dict) else None
    if isinstance(sonification, dict) and sonification.get("mode") \
            not in ("orbital_true_pitch", "pulsar_doppler_gr",
                    "orbit_event_drum_pitch"):
        errors.append(
            "score.sonification mode must be orbital_true_pitch, "
            "pulsar_doppler_gr or orbit_event_drum_pitch, got "
            f"{sonification.get('mode')!r}")
    # orbital_true_pitch / pulsar_doppler_gr producers are wired:
    # the bake emits sonification series and score_gen fails loud
    # when they are absent, so no dead-mode guard is needed here.
    # Sonification unit pairing, mirrored raw so a schema-bypassing
    # spec still fails Gate A2: drum triggers and the drum-pitch
    # stem declare together, exactly one actor, tempo inside the
    # film, and the top-down opening states its reason.
    orbit_actors = [
        a for a in (spec.get("actors") or [])
        if isinstance(a, dict)
        and a.get("kind") == "orbit_event_trigger"]
    orbit_mode = isinstance(sonification, dict) and \
        sonification.get("mode") == "orbit_event_drum_pitch"
    if orbit_mode and len(orbit_actors) != 1:
        errors.append(
            "score.sonification orbit_event_drum_pitch needs "
            f"exactly one orbit_event_trigger actor, got "
            f"{len(orbit_actors)}")
    if orbit_actors and not orbit_mode:
        errors.append(
            "orbit_event_trigger actor needs score.sonification "
            "mode orbit_event_drum_pitch")
    duration = spec.get("duration_sec")
    for actor in orbit_actors:
        ramp_end = actor.get("ramp_end_sec")
        if _is_number(ramp_end) and _is_number(duration) and \
                float(ramp_end) > float(duration):
            errors.append(
                f"orbit_event_trigger[{actor.get('id')}] "
                f"ramp_end_sec {float(ramp_end):g} exceeds film "
                f"duration {float(duration):g}")
        bodies = actor.get("bodies") or []
        if len(bodies) < 2:
            errors.append(
                f"orbit_event_trigger[{actor.get('id')}] needs "
                "at least two bodies")
        for body in bodies:
            if isinstance(body, dict) and not (
                    _is_number(body.get("period_days"))
                    and float(body["period_days"]) > 0):
                errors.append(
                    f"orbit_event_trigger[{actor.get('id')}] "
                    f"body {body.get('name')!r} period_days must "
                    "be positive")
    camera = spec.get("camera") or {}
    shot = camera.get("shot") if isinstance(camera, dict) else None
    if isinstance(shot, dict) and \
            shot.get("preset") == "top_down_to_side_tracking" and \
            not str(shot.get("top_down_reason") or "").strip():
        errors.append(
            "top_down_to_side_tracking needs "
            "camera.shot.top_down_reason")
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
    errors.extend(check_phase6_guards(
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
