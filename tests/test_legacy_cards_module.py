"""Rig v3 Phase 7 tests: extracted legacy v1 card module.

The extraction is a verbatim copy, so behavior must match hud_overlay.cards
exactly until JARVIS wires cards.py to re-export from the new module.
"""

from __future__ import annotations

from types import SimpleNamespace

import hud_overlay.cards as cards
import hud_overlay.legacy_v1_cards as legacy


def test_public_names_exist() -> None:
    for name in (
        "_build_legacy_card_fn",
        "_fmt_mass_compact",
        "_fmt_year_era",
        "build_legacy_card_fn",
        "fmt_mass_compact",
        "fmt_year_era",
    ):
        assert callable(getattr(legacy, name)), name
    assert legacy.build_legacy_card_fn is legacy._build_legacy_card_fn


def test_helpers_match_cards_module() -> None:
    for year in (2026.0, 1.0, 0.0, -43.0, 10000.0):
        assert legacy.fmt_year_era(year) == cards._fmt_year_era(year)
    for mass in (9.6, 4.3e6, 6.5e9, 4.0e10):
        assert legacy.fmt_mass_compact(mass) == cards._fmt_mass_compact(mass)


def test_unknown_template_returns_none_like_cards() -> None:
    spec = SimpleNamespace(duration_sec=30.0)
    assert legacy.build_legacy_card_fn("no_such_template", spec, {}) is None
    assert cards._build_legacy_card_fn("no_such_template", spec, {}) is None
