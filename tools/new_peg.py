#!/usr/bin/env python3
"""Scaffold a news-peg film in under a minute (Rig v3 F5.3).

Creates films/<slug>/spec.yaml (schema v3, extends the franchise
base, five-card skeleton, packaging block) and SCRIPT.md with the
disclosure skeleton. Refuses to overwrite an existing film.

  tools/new_peg.py --franchise space_this_week --slug 2026-xy1-flyby \
      --title "A New Asteroid Threads Past the Moon" --pin-sbdb "2026 XY1"

Without --pin-sbdb it runs fully offline. With it, the object is
pinned first (tools/pin_object.py) and the spec records the pinned
file. A failed pin scaffolds nothing.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sim_core.series_merge import load_series_base  # noqa: E402

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _spec_dict(
    franchise: str, slug: str, title: str, pinned_file: str | None
) -> dict:
    spec: dict = {
        "schema_version": 3,
        "extends": f"series/{franchise}.yaml",
        "slug": slug,
        "packaging": {
            "title": title,
            "claims": [],
        },
        "hud": {
            "format": "five_cards_v1",
            "cards": [
                {
                    "id": "c1_hook",
                    "preset": "hook_payoff_card",
                    "u_start": 0.0,
                    "u_end": 0.16,
                    "headline": ["TODO hook claim line one", "TODO line two."],
                },
                {
                    "id": "c2_beat",
                    "preset": "beat_card",
                    "u_start": 0.2,
                    "u_end": 0.35,
                    "header": "TODO",
                    "rows": [{"label": "TODO", "value": "TODO"}],
                },
                {
                    "id": "c3_beat",
                    "preset": "beat_card",
                    "u_start": 0.4,
                    "u_end": 0.56,
                    "header": "TODO",
                    "rows": [{"label": "TODO", "value": "TODO"}],
                },
                {
                    "id": "c4_beat",
                    "preset": "beat_card",
                    "u_start": 0.62,
                    "u_end": 0.78,
                    "header": "TODO",
                    "rows": [{"label": "TODO", "value": "TODO"}],
                },
                {
                    "id": "c5_ref",
                    "preset": "reference_end_card",
                    "u_start": 0.82,
                    "u_end": 0.98,
                    "header": "TODO SNAPSHOT",
                    "rows": [{"label": "TODO", "value": "TODO"}],
                    "takeaway": "TODO",
                },
            ],
        },
        "actors": [],
    }
    if pinned_file:
        spec["pinned_object"] = pinned_file
    return spec


def _script_text(franchise: str, slug: str, title: str, pinned_file: str | None) -> str:
    pin_line = (
        f"Pinned record: `{pinned_file}`. Cite its source in the caption."
        if pinned_file
        else "No pinned record yet. Pin the object before baking: "
        "`tools/pin_object.py --sbdb <designation>`."
    )
    return f"""# {title}

Slug: {slug}. Franchise: {franchise}.

## Claim

TODO: one concrete claim with a number. Title stays 31 to 45
characters where possible, hard limit 55, no colon subtitle.

## Truth source

{pin_line}
Every number on screen comes from the bake or the pinned record.

## Display mapping

TODO: declare scale mapping, body disc sizing, and any frame
choice (co-rotating badge, damped spin) in plain words.

## Disclosures

- Boundary shells, seeded tracers, or schematic structures, if
  drawn, are named here and in the caption.
- Telescope imagery, if used, carries agency and instrument credit.
- Procedural shaders represent physical class and scale, not a
  resolved photograph.

## Cards

Five sparse timed cards. Card 1 opens at frame 0 with the payoff.
Card 5 is the saveable reference snapshot, max 3 rows.
"""


def scaffold(
    franchise: str,
    slug: str,
    title: str,
    repo_root: Path = REPO_ROOT,
    pinned_file: str | None = None,
) -> Path:
    """Create films/<slug>/spec.yaml and SCRIPT.md. Refuses overwrite."""
    if not SLUG_RE.match(slug):
        raise ValueError(f"slug must be lowercase words and hyphens, got {slug!r}")
    base_path = Path(repo_root) / "series" / f"{franchise}.yaml"
    if not base_path.exists():
        known = sorted(p.stem for p in (Path(repo_root) / "series").glob("*.yaml"))
        raise ValueError(f"unknown franchise {franchise!r}; known: {', '.join(known)}")
    load_series_base(base_path)  # fail early on a broken base
    film_dir = Path(repo_root) / "films" / slug
    if film_dir.exists():
        raise ValueError(f"films/{slug} already exists; refusing to overwrite")
    film_dir.mkdir(parents=True)
    spec = _spec_dict(franchise, slug, title, pinned_file)
    (film_dir / "spec.yaml").write_text(
        yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
    )
    (film_dir / "SCRIPT.md").write_text(
        _script_text(franchise, slug, title, pinned_file)
    )
    return film_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--franchise", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--pin-sbdb", metavar="DESIGNATION")
    args = parser.parse_args(argv)

    pinned_file = None
    if args.pin_sbdb:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pin_object  # noqa: PLC0415

        rc = pin_object.main(["--sbdb", args.pin_sbdb])
        if rc != 0:
            print("new_peg: pin failed, nothing scaffolded", file=sys.stderr)
            return rc
        pinned_file = f"data/pinned/{pin_object.slugify(args.pin_sbdb)}.json"
    try:
        film_dir = scaffold(args.franchise, args.slug, args.title, pinned_file=pinned_file)
    except ValueError as exc:
        print(f"new_peg: {exc}", file=sys.stderr)
        return 2
    print(f"scaffolded {film_dir}")
    print("next: fill cards and actors in spec.yaml, then run Gate A and the bake")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
