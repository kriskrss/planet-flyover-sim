"""Gate A verifier: schema validation, catalogue resolution, and channel wording lint."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import default_data_dir
from sim_core.spec_schema import FilmSpec, load_spec

_BANNED_AI_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AI vocabulary 'delve'", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("AI vocabulary 'tapestry'", re.compile(r"\btapestr(?:y|ies)\b", re.IGNORECASE)),
    ("AI vocabulary 'intricate'", re.compile(r"\bintricate(?:ly)?\b", re.IGNORECASE)),
    ("AI vocabulary 'pivotal'", re.compile(r"\bpivotal\b", re.IGNORECASE)),
    ("AI vocabulary 'underscore'", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("AI vocabulary 'seamless'", re.compile(r"\bseamless(?:ly)?\b", re.IGNORECASE)),
    ("AI vocabulary 'robust'", re.compile(r"\brobust(?:ly|ness)?\b", re.IGNORECASE)),
    ("AI vocabulary 'vibrant'", re.compile(r"\bvibrant(?:ly)?\b", re.IGNORECASE)),
    ("AI vocabulary 'leverage'", re.compile(r"\bleverag(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("AI vocabulary 'serves as'", re.compile(r"\bserv(?:e|es|ed|ing)\s+as\b", re.IGNORECASE)),
    ("AI vocabulary 'boasts'", re.compile(r"\bboast(?:s|ed|ing)?\b", re.IGNORECASE)),
    (
        "negative parallelism ('not just ... but')",
        re.compile(r"\bnot\s+just\b[^.!?\n]{1,80}\bbut\b", re.IGNORECASE),
    ),
    (
        "negative parallelism ('not merely ... but')",
        re.compile(r"\bnot\s+merely\b[^.!?\n]{1,80}\bbut\b", re.IGNORECASE),
    ),
    (
        "negative parallelism ('not X, it is Y')",
        re.compile(
            r"\bnot\b[^.!?\n]{1,50},\s*(?:it(?:'s|\s+is)|they(?:'re|\s+are))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "announcement opener",
        re.compile(
            r"\b(?:here(?:'s|\s+is)\s+the\s+thing|let(?:'s|\s+us)\s+(?:dive\s+in|explore)|in\s+(?:this|today's)\s+video)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "figurative or inflation filler",
        re.compile(
            r"\b(?:highlighting\s+its\s+scale|testament\s+to|cosmic\s+dance|celestial\s+ballet|silent\s+symphony|eternal\s+waltz|mind-blowing|jaw-dropping|breathtaking)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class GateAResult:
    """Structured output of Gate A checks."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    resolved_stars: dict[str, int] = field(default_factory=dict)
    resolved_planets: list[str] = field(default_factory=list)


def lint_text(text: str, field_name: str = "text") -> list[str]:
    """Check text against channel hard fails 12 and 13 (plain language, no AI slop or em dashes)."""
    errors: list[str] = []
    if "\u2014" in text:
        errors.append(f"{field_name}: contains forbidden em dash (U+2014)")
    if "\u2013" in text:
        errors.append(f"{field_name}: contains forbidden en dash (U+2013)")

    for label, pattern in _BANNED_AI_PATTERNS:
        match = pattern.search(text)
        if match:
            errors.append(f"{field_name}: matched {label} -> '{match.group(0)}'")
    return errors


def _check_script_requirements(script_text: str, spec: FilmSpec) -> list[str]:
    errors = lint_text(script_text, field_name="SCRIPT.md")

    has_stars = bool(spec.subjects and spec.subjects.tracked_stars) or any(
        a.kind == "star_field_6d" for a in spec.actors
    )
    has_gaia = any(
        a.kind == "star_field_6d" and a.source == "gaia_dr3" for a in spec.actors
    )
    has_exoplanets = any(
        a.kind == "kepler_bodies" and any(b.get("catalogue") == "exoplanet" for b in a.bodies)
        for a in spec.actors
    )
    # NASA/JPL credit is owed only when ephemeris data is read. An
    # nbody_group with no ephemeris bodies (the seeded ensemble
    # encounter) integrates its own initial conditions and reads no
    # JPL kernel, so demanding the credit there would put a false
    # attribution in the script.
    has_planets = bool(spec.subjects and spec.subjects.planets) or any(
        a.kind == "ephemeris_bodies"
        or (a.kind == "nbody_group" and bool(getattr(a, "bodies", None)))
        for a in spec.actors
    ) or any(
        a.kind == "kepler_bodies" and any(b.get("catalogue") in ("sbdb", "satellite") for b in a.bodies)
        for a in spec.actors
    )
    has_sheet = spec.template in ("gravity_grid", "gravity_sheet") or any(
        a.kind == "potential_sheet" for a in spec.actors
    )

    if has_stars:
        has_hyg = "hyg" in script_text.lower()
        has_cc = "cc by-sa 4.0" in script_text.lower()
        if not (has_hyg and has_cc):
            errors.append(
                "SCRIPT.md: missing required HYG dataset attribution ('HYG' and 'CC BY-SA 4.0')"
            )

    if has_gaia and "gaia dr3" not in script_text.lower():
        errors.append("SCRIPT.md: missing required Gaia DR3 attribution ('Gaia DR3')")

    if has_exoplanets and "nasa exoplanet archive" not in script_text.lower():
        errors.append("SCRIPT.md: missing required NASA Exoplanet Archive attribution ('NASA Exoplanet Archive')")

    if has_planets:
        low = script_text.lower()
        if "jpl" not in low and "nasa" not in low:
            errors.append("SCRIPT.md: missing required NASA/JPL ephemeris attribution")
    if has_sheet:
        if "not a physical membrane" not in script_text.lower():
            errors.append(
                "SCRIPT.md: missing gravity sheet analogy disclosure "
                "('Space itself is not a physical membrane')"
            )

    has_damped_spin = (
        spec.frame.spin_mode == "damped_visual"
        or any(getattr(a, "spin_mode", None) == "damped_visual" for a in spec.actors)
    )
    if has_damped_spin:
        has_spin_disclosure = bool(
            re.search(
                r"\b(?:spin|rotat(?:ion|ing|es?))\b[^.\n]{0,80}\b(?:damp(?:ed|ing)?|slow(?:ed|er)?|visual|display|clarity|readab[a-z]*|visib[a-z]*)\b"
                r"|\b(?:damp(?:ed|ing)?|slow(?:ed|er)?)\b[^.\n]{0,60}\b(?:spin|rotat(?:ion|ing|es?))\b",
                script_text,
                re.IGNORECASE,
            )
        )
        if not has_spin_disclosure:
            errors.append(
                "SCRIPT.md: missing damped-spin disclosure for spin_mode='damped_visual' "
                "(state that body spin/rotation is slowed or damped for visual readability)"
            )

    has_particles = any(a.kind == "particle_swarm" for a in spec.actors)
    if has_particles:
        from sim_core.particles import DISCLOSURE_LINE

        has_particle_disclosure = DISCLOSURE_LINE.lower() in script_text.lower() or bool(
            re.search(
                r"\b(?:particle(?:s)?|debris|rubble|swarm|ensemble|tracers?)\b[^.\n]{0,90}\b(?:seed(?:ed)?|simulat(?:ed|ion|ions)|synthetic|model(?:ed|led)?)\b"
                r"|\b(?:seed(?:ed)?|simulat(?:ed|ion|ions))\b[^.\n]{0,90}\b(?:particle(?:s)?|debris|rubble|swarm|ensemble|tracers?)\b",
                script_text,
                re.IGNORECASE,
            )
        )
        if not has_particle_disclosure:
            errors.append(
                "SCRIPT.md: missing Option 1B seed-ensemble disclosure for particle_swarm actor "
                f"(include '{DISCLOSURE_LINE}' or plain-language seed/simulated-ensemble wording)"
            )

    has_scale = bool(
        re.search(
            r"\bscal(?:e|ed|ing)\b[^.\n]{0,80}\b(?:visib[a-z]*|readab[a-z]*|display|clarity)\b"
            r"|\b(?:visib[a-z]*|readab[a-z]*|display|clarity)\b[^.\n]{0,80}\bscal(?:e|ed|ing)\b",
            script_text,
            re.IGNORECASE,
        )
    )
    if not has_scale:
        errors.append(
            "SCRIPT.md: missing plain-language scale disclosure (stating scaling for visibility)"
        )
    return errors


def verify_spec(
    spec_path: Path | str,
    script_path: Path | str | None = None,
    data_dir: Path | str | None = None,
) -> GateAResult:
    """Validate spec.yaml schema, wording rules, catalogue resolution, and optional SCRIPT.md."""
    errors: list[str] = []
    resolved_stars: dict[str, int] = {}
    resolved_planets: list[str] = []

    spec_file = Path(spec_path)
    try:
        spec = load_spec(spec_file)
    except Exception as exc:
        return GateAResult(passed=False, errors=[f"spec.yaml validation failed: {exc}"])

    if spec.hook is not None:
        for idx, line in enumerate(spec.hook.lines):
            errors.extend(lint_text(line, field_name=f"hook.lines[{idx}]"))
    if getattr(spec.hook_opening, "mode", "none") == "unresolved_question":
        errors.extend(lint_text(spec.hook_opening.question, field_name="hook_opening.question"))
        errors.extend(lint_text(spec.hook_opening.answer, field_name="hook_opening.answer"))
    errors.extend(lint_text(spec.packaging.title, field_name="packaging.title"))
    for c_idx, card in enumerate(spec.hud.cards):
        base = f"hud.cards[{c_idx}]"
        texts = [("header", card.header), ("takeaway", card.takeaway),
                 ("counter_label", card.counter_label)]
        texts += [(f"headline[{i}]", t) for i, t in enumerate(card.headline)]
        for prefix, block in [("", card)] + [
                (f"stages[{i}].", st) for i, st in enumerate(card.stages)]:
            if prefix:
                texts.append((f"{prefix}header", block.header))
            texts += [(f"{prefix}notes[{i}]", t)
                      for i, t in enumerate(block.notes)]
            for i, row in enumerate(block.rows):
                texts += [(f"{prefix}rows[{i}].label", row.label),
                          (f"{prefix}rows[{i}].value", row.value or "")]
        for name, text in texts:
            errors.extend(lint_text(text, field_name=f"{base}.{name}"))
    for idx, row in enumerate(spec.hud.stacked_rows):
        errors.extend(lint_text(row.body, field_name=f"hud.stacked_rows[{idx}].body"))
        errors.extend(lint_text(row.fact, field_name=f"hud.stacked_rows[{idx}].fact"))
    captions = spec_file.parent / "captions.json"
    if captions.is_file():
        for idx, phrase in enumerate(json.loads(captions.read_text(encoding="utf-8"))):
            errors.extend(lint_text(str(phrase.get("text", "")),
                                    field_name=f"captions.json[{idx}]"))
    for idx, beat in enumerate(getattr(spec.hud, "minimal_beats", None) or []):
        if beat.text:
            errors.extend(lint_text(beat.text, field_name=f"hud.minimal_beats[{idx}].text"))
    if spec.epoch is not None:
        for idx, knot in enumerate(spec.epoch.clock_schedule):
            errors.extend(lint_text(knot.label, field_name=f"epoch.clock_schedule[{idx}].label"))
    if spec.frame.kind == "corotating":
        if spec.frame.badge_text is None or not spec.frame.badge_text.strip():
            errors.append("frame.badge_text: co-rotating specs require non-empty frame.badge_text (Option 2B)")
        else:
            errors.extend(lint_text(spec.frame.badge_text, field_name="frame.badge_text"))

    resolved_data = Path(data_dir) if data_dir is not None else default_data_dir()

    if spec.subjects is not None and spec.subjects.tracked_stars:
        hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
        for star_name in spec.subjects.tracked_stars:
            try:
                rec = hyg.get_star(star_name, r0_kpc=spec.subjects.sun_galactic.r0_kpc)
            except KeyError as exc:
                errors.append(f"tracked_stars: {exc}")
                continue
            if not rec.has_complete_kinematics:
                errors.append(
                    f"tracked_stars: '{star_name}' (HYG {rec.hyg_id}) has incomplete/NaN 6D kinematics"
                )
                continue
            if not (math.isfinite(rec.mag) and math.isfinite(rec.dist_ly)):
                errors.append(f"tracked_stars: '{star_name}' has non-finite magnitude or distance")
                continue
            resolved_stars[star_name] = rec.hyg_id

    if spec.subjects is not None and spec.subjects.planets:
        jpl = JPLEphemeris(resolved_data / "de421.bsp")
        try:
            for planet_name in spec.subjects.planets:
                try:
                    pos_au, vel_au = jpl.state_ssb(planet_name, jd=spec.subjects.epoch_jd)
                except KeyError as exc:
                    errors.append(f"planets: {exc}")
                    continue
                if not (all(math.isfinite(x) for x in pos_au) and all(math.isfinite(x) for x in vel_au)):
                    errors.append(f"planets: '{planet_name}' returned non-finite DE421 state")
                    continue
                resolved_planets.append(planet_name)
        finally:
            jpl.close()

    # Validate composable v2 actors
    for actor in spec.actors:
        if actor.kind == "star_field_6d" and actor.tracked_stars:
            hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
            for star_name in actor.tracked_stars:
                try:
                    rec = hyg.get_star(star_name, r0_kpc=actor.r0_kpc, source=actor.source)
                except KeyError as exc:
                    errors.append(f"actor[{actor.id}]: {exc}")
                    continue
                if not rec.has_complete_kinematics:
                    errors.append(f"actor[{actor.id}]: '{star_name}' has incomplete/NaN 6D kinematics")
                    continue
                resolved_stars[star_name] = rec.hyg_id
        elif actor.kind in ("ephemeris_bodies", "nbody_group") and actor.bodies:
            bsp_file = "de440s.bsp" if (actor.kernel == "de440s" and (resolved_data / "de440s.bsp").exists()) else "de421.bsp"
            jpl = JPLEphemeris(resolved_data / bsp_file)
            try:
                for b_name in actor.bodies:
                    try:
                        pos_au, vel_au = jpl.state_ssb(b_name, jd=actor.epoch_jd)
                    except KeyError as exc:
                        errors.append(f"actor[{actor.id}]: {exc}")
                        continue
                    if not (all(math.isfinite(x) for x in pos_au) and all(math.isfinite(x) for x in vel_au)):
                        errors.append(f"actor[{actor.id}]: '{b_name}' returned non-finite ephemeris state")
                        continue
                    if b_name not in resolved_planets:
                        resolved_planets.append(b_name)
            finally:
                jpl.close()
        elif actor.kind == "kepler_bodies":
            from sim_core.catalogues import ExoplanetCatalogue, SatelliteCatalogue, SmallBodyCatalogue
            for b_cfg in actor.bodies:
                cat = b_cfg.get("catalogue")
                q = b_cfg.get("query")
                if not (cat and q):
                    continue
                try:
                    if cat == "sbdb":
                        SmallBodyCatalogue(resolved_data / "jpl_sbdb_pinned.json").get(str(q))
                    elif cat == "exoplanet":
                        ExoplanetCatalogue(resolved_data / "exoplanets_pinned.npz").get(str(q))
                    elif cat == "satellite":
                        SatelliteCatalogue(resolved_data / "jpl_satellites_v1.npz").get(str(q), parent=b_cfg.get("parent"))
                except Exception as exc:
                    errors.append(f"actor[{actor.id}]: catalogue lookup failed for '{q}': {exc}")

    # Rig v3 Gate A checks (Dec 15, 2026)
    if int(spec.schema_version) >= 3:
        if spec.hud.format == "five_cards_v1":
            from hud_overlay.five_cards import validate_cards
            for err in validate_cards(
                [c.model_dump() for c in spec.hud.cards],
                spec.duration_sec, spec.hud.min_card_gap_sec):
                errors.append(f"five_cards: {err}")
        if spec.hud.format == "stacked_infographic_v1":
            from hud_overlay.stacked_infographic import validate_rows
            for err in validate_rows(
                    [r.model_dump() for r in spec.hud.stacked_rows]):
                errors.append(f"stacked_infographic: {err}")
        if spec.hud.format == "minimal_narrated_v1":
            from hud_overlay.minimal_narrated import resolve_minimal_schedule
            beats_payload = None
            for cand in (
                spec_file.parent / "out" / "narration_beats.json",
                (spec_file.parent / spec.hud.narration_beats_path
                 if spec.hud.narration_beats_path else None),
                (spec_file.parent / spec.narration.beats_path
                 if spec.narration and spec.narration.beats_path else None),
            ):
                if cand is not None and cand.is_file():
                    beats_payload = json.loads(cand.read_text(encoding="utf-8"))
                    break
            try:
                resolve_minimal_schedule(
                    spec, beats_payload=beats_payload,
                    duration_sec=float(spec.duration_sec),
                )
            except Exception as exc:
                errors.append(f"minimal_narrated_v1: {exc}")
        # Rig v7 P4 range/disputed wording on cards: a disputed or
        # range rung named on screen carries its range and dispute
        # wording on screen, not only in the caption.
        card_text = " ".join(
            " ".join(c.headline) + " " + c.header + " " + " ".join(
                f"{r.label} {r.value or ''}" for r in c.rows)
            for c in spec.hud.cards).lower()
        if "stephenson" in card_text and "disputed" not in card_text:
            errors.append(
                "cards name Stephenson 2-18 without disputed wording "
                "(radius range and cluster membership are disputed)")
        if "ton 618" in card_text and "40" not in card_text:
            errors.append(
                "cards name TON 618 without its 40 to 66 billion Sun "
                "mass range")
        if "ic 1101" in card_text and "400,000" not in card_text:
            errors.append(
                "cards name IC 1101 without its 400,000 to 550,000 ly "
                "stellar diameter range (halo is a separate veil)")
        title = spec.packaging.title
        if title and (len(title) > 55 or ":" in title):
            errors.append("packaging.title: over 55 chars or contains colon (D10)")
        for actor in spec.actors:
            if actor.kind == "fov_frame":
                from sim_core.curve_cloud import validate_fov_frame
                for err in validate_fov_frame(actor.model_dump()):
                    errors.append(f"actor[{actor.id}]: {err}")
            if actor.kind == "cosmic_structure" and not actor.disclosure:
                pass  # bake fills the standard D7 disclosure; SCRIPT check below

    resolved_script: Path | None = None
    if script_path is not None:
        resolved_script = Path(script_path)
    else:
        candidate = spec_file.parent / "SCRIPT.md"
        if candidate.exists():
            resolved_script = candidate

    if resolved_script is not None:
        if not resolved_script.exists():
            errors.append(f"SCRIPT.md not found at {resolved_script}")
        else:
            script_text = resolved_script.read_text(encoding="utf-8")
            errors.extend(_check_script_requirements(script_text, spec))
            for actor in spec.actors:
                if getattr(actor, "kind", "") == "cosmic_structure":
                    from sim_core.cosmic_structures import disclosure_text
                    need = actor.disclosure or disclosure_text(actor.structure)
                    if need.split(".")[0] not in script_text:
                        errors.append(
                            f"SCRIPT.md: missing D7 disclosure for {actor.structure}")

    return GateAResult(
        passed=len(errors) == 0,
        errors=errors,
        resolved_stars=resolved_stars,
        resolved_planets=resolved_planets,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate A verification on spec.yaml.")
    parser.add_argument("spec", type=Path, help="Path to spec.yaml")
    parser.add_argument("--script", type=Path, default=None, help="Optional path to SCRIPT.md")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory")
    args = parser.parse_args()

    result = verify_spec(args.spec, script_path=args.script, data_dir=args.data_dir)
    print(
        json.dumps(
            {
                "passed": result.passed,
                "errors": result.errors,
                "resolved_stars": result.resolved_stars,
                "resolved_planets": result.resolved_planets,
            },
            indent=2,
        )
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
