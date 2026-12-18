"""Rig v6 Phase 2 part C wiring tests (headless; no Blender render).

Covers the schema additions and their guards (Milky Way band opt-in
with peak luma <= 0.045, star glare awe films only, black-hole jets /
dust torus only on the pinned active M87* and TON 618 with a
citation), the verify mirrors, scene_runner package wiring, and
composite star glare applied to the 3D base before HUD layers.
Defaults are all off/empty: existing films render unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[1]


def _src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ schema

def test_phase2_defaults_are_off_and_backward_compatible() -> None:
    from sim_core.spec_schema import LookSpec, PackagingSpec

    look = LookSpec()
    assert look.milky_way_band is False
    assert look.milky_way_band_peak_luma <= 0.045
    assert look.star_glare is False
    assert look.black_hole_jets == []
    assert look.black_hole_dust_torus == []
    assert look.black_hole_jets_citation == ""
    assert PackagingSpec().awe_film is False
    # Phase 1 defaults untouched.
    assert look.starfield is True
    assert look.ambient_emission == pytest.approx(0.01)


def test_milky_way_band_peak_luma_cap() -> None:
    from sim_core.spec_schema import LookSpec

    assert LookSpec(milky_way_band=True,
                    milky_way_band_peak_luma=0.045).milky_way_band
    with pytest.raises(ValidationError, match="milky_way_band_peak_luma"):
        LookSpec(milky_way_band=True, milky_way_band_peak_luma=0.046)
    # The cap binds even when the band is off, so flipping it on
    # later cannot smuggle a bright band past the schema.
    with pytest.raises(ValidationError):
        LookSpec(milky_way_band_peak_luma=0.5)
    with pytest.raises(ValidationError):
        LookSpec(milky_way_band=True, milky_way_band_peak_luma=0.0)


@pytest.mark.parametrize("name", ["Sagittarius A*", "Sgr A*", "Gaia BH1",
                                  "Cygnus X-1", "HLX-1"])
def test_jets_rejected_on_dormant_and_sgr_a(name: str) -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(ValidationError, match="pinned active"):
        LookSpec(black_hole_jets=[name],
                 black_hole_jets_citation="some citation")
    with pytest.raises(ValidationError, match="pinned active"):
        LookSpec(black_hole_dust_torus=[name])


def test_jets_allowed_on_pinned_active_with_citation() -> None:
    from sim_core.spec_schema import LookSpec

    look = LookSpec(
        black_hole_jets=["M87", "TON618", "M87*"],
        black_hole_dust_torus=["TON 618"],
        black_hole_jets_citation="EHT Collaboration 2019, ApJ 875, L6")
    # Aliases normalize to the pinned names, duplicates collapse.
    assert look.black_hole_jets == ["M87*", "TON 618"]
    assert look.black_hole_dust_torus == ["TON 618"]


def test_jets_require_citation() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(ValidationError, match="citation"):
        LookSpec(black_hole_jets=["M87*"])


def test_star_glare_requires_awe_film_declaration() -> None:
    from sim_core.spec_schema import FilmSpec, load_spec

    spec = load_spec(REPO / "films/black-holes-bh1-to-ton618/spec.yaml")
    data = spec.model_dump()
    data["look"]["star_glare"] = True
    with pytest.raises(ValidationError, match="awe films only"):
        FilmSpec.model_validate(data)
    data["packaging"]["awe_film"] = True
    assert FilmSpec.model_validate(data).look.star_glare is True


def test_existing_film_specs_still_load() -> None:
    from sim_core.spec_schema import load_spec

    for slug in ("black-holes-bh1-to-ton618", "star-types-ladder",
                 "probes-saturn-cassini"):
        # Loads under the Phase 2 schema; whatever Phase 2 features
        # a proof spec declares, they passed the guards to get here.
        spec = load_spec(REPO / f"films/{slug}/spec.yaml")
        assert spec.look.milky_way_band_peak_luma <= 0.045
        assert set(spec.look.black_hole_jets) <= {"M87*", "TON 618"}
        if spec.look.star_glare:
            assert spec.packaging.awe_film is True


# ------------------------------------------------------------ verify guards

def test_verify_claims_phase2_guards() -> None:
    from verify.verify_claims import check_phase2_look_guards

    assert check_phase2_look_guards({}) == []
    assert check_phase2_look_guards({"look": {
        "milky_way_band": True, "milky_way_band_peak_luma": 0.045,
        "star_glare": True,
        "black_hole_jets": ["M87*"],
        "black_hole_jets_citation": "EHT 2019"},
        "packaging": {"awe_film": True}}) == []

    errs = check_phase2_look_guards({"look": {
        "milky_way_band": True, "milky_way_band_peak_luma": 0.09}})
    assert any("0.045" in e for e in errs)

    errs = check_phase2_look_guards({"look": {"star_glare": True}})
    assert any("awe films only" in e for e in errs)

    errs = check_phase2_look_guards({"look": {
        "black_hole_jets": ["Sagittarius A*"],
        "black_hole_jets_citation": "x"}})
    assert any("pinned active" in e for e in errs)

    errs = check_phase2_look_guards({"look": {
        "black_hole_dust_torus": ["Gaia BH2"]}})
    assert any("pinned active" in e for e in errs)

    errs = check_phase2_look_guards({"look": {
        "black_hole_jets": ["TON 618"]}})
    assert any("citation" in e for e in errs)


def test_verify_claims_main_wires_phase2_guards() -> None:
    assert "check_phase2_look_guards(spec)" in _src("verify/verify_claims.py")


def test_verify_bh_shadow_jets_guard() -> None:
    from verify.verify_bh_shadow import check_bh_record, check_jets_request

    assert check_jets_request(["M87*", "ton618"]) == []
    assert check_jets_request(["Sgr A*"])
    assert check_jets_request(["Gaia BH1"], field="dust_torus")

    base = {"name": "Sagittarius A*", "mass_msun": 4297000.0,
            "citation": "GRAVITY Collaboration 2022"}
    assert check_bh_record(base) == []
    assert check_bh_record({**base, "jets": True})
    m87 = {"name": "M87*", "mass_msun": 6.5e9, "citation": "EHT 2019",
           "jets": True, "dust_torus": True}
    assert check_bh_record(m87) == []


def test_pinned_bh_records_pass_with_no_jets_claimed() -> None:
    from verify.verify_bh_shadow import check_bh_record

    data = json.loads((REPO / "data/scale_ladders_pinned.json").read_text())
    for rec in data["black_holes"]:
        assert check_bh_record(rec) == [], rec["name"]


def test_phase2_constants_agree_across_modules() -> None:
    from blender_kit import scene_runner
    from sim_core import spec_schema
    from verify import verify_bh_shadow, verify_claims

    for mod in (spec_schema, scene_runner, verify_claims):
        assert mod.MILKY_WAY_BAND_PEAK_LUMA_MAX == pytest.approx(0.045)
    for mod in (spec_schema, scene_runner, verify_claims, verify_bh_shadow):
        assert tuple(mod.ACTIVE_JET_BLACK_HOLES) == ("M87*", "TON 618")


# ------------------------------------------------------------- scene runner

def test_runner_phase2_config_defaults_and_guards() -> None:
    from blender_kit.scene_runner import _phase2_look_config

    cfg = _phase2_look_config({})
    assert cfg["milky_way_band"] is False
    assert cfg["black_hole_jets"] == [] and cfg["black_hole_dust_torus"] == []

    cfg = _phase2_look_config({
        "milky_way_band": True, "milky_way_band_peak_luma": 0.045,
        "black_hole_jets": ["m87"], "black_hole_jets_citation": "EHT 2019"})
    assert cfg["milky_way_band"] is True
    assert cfg["black_hole_jets"] == ["M87*"]

    with pytest.raises(ValueError, match="cap"):
        _phase2_look_config({"milky_way_band_peak_luma": 0.2})
    with pytest.raises(ValueError, match="pinned active"):
        _phase2_look_config({"black_hole_jets": ["Sgr A*"],
                             "black_hole_jets_citation": "x"})
    with pytest.raises(ValueError, match="citation"):
        _phase2_look_config({"black_hole_jets": ["TON 618"]})


def test_band_emission_rgb_luma_is_exactly_the_cap() -> None:
    from blender_kit.scene_runner import _band_emission_rgb

    for peak in (0.01, 0.04, 0.045):
        r, g, b = _band_emission_rgb(peak)
        assert 0.2126 * r + 0.7152 * g + 0.0722 * b == pytest.approx(peak)
        assert max(r, g, b) < 1.0  # never HDR, never blooms


def test_bh_builder_kwargs_only_for_declared_active_rungs() -> None:
    from blender_kit.scene_runner import _bh_builder_kwargs

    def builder(name, rs_units=1.0, object_id=None,
                include_jets=None, include_dust_torus=None):
        return name

    assert _bh_builder_kwargs(builder, "M87*", ["M87*"], []) == {
        "include_jets": True, "include_dust_torus": False,
        "object_id": "M87*"}
    assert _bh_builder_kwargs(
        builder, "TON 618", ["TON 618"], ["TON 618"]) == {
            "include_jets": True, "include_dust_torus": True,
            "object_id": "TON 618"}
    # Undeclared rungs get explicit False, even active ones: the
    # builder auto-enables on None, and undeclared films must not
    # change. Dormant rungs are always False.
    assert _bh_builder_kwargs(builder, "M87*", [], []) == {
        "include_jets": False, "include_dust_torus": False,
        "object_id": "M87*"}
    assert _bh_builder_kwargs(builder, "Gaia BH1", ["M87*"], []) == {
        "include_jets": False, "include_dust_torus": False,
        "object_id": "Gaia BH1"}

    def legacy_builder(name, rs_units=1.0):
        return name

    assert _bh_builder_kwargs(legacy_builder, "M87*", [], []) == {}
    # A declared jet the builder cannot draw fails loud, not silent.
    with pytest.raises(RuntimeError, match="does not accept"):
        _bh_builder_kwargs(legacy_builder, "M87*", ["M87*"], [])

    def kwargs_builder(name, **kwargs):
        return name

    assert _bh_builder_kwargs(kwargs_builder, "M87*", ["M87*"], []) == {
        "include_jets": True, "include_dust_torus": False}


def test_runner_wiring_call_sites() -> None:
    runner = _src("blender_kit/scene_runner.py")
    # Config validated before geometry, band built only when opted in.
    assert "phase2_cfg = _phase2_look_config(look_cfg)" in runner
    assert 'if phase2_cfg["milky_way_band"]:' in runner
    assert "_build_milky_way_band(" in runner
    assert '"MilkyWayBand"' in runner
    # Jets kwargs reach the black-hole builder; declared-but-undrawn
    # rungs fail loud.
    assert "_bh_builder_kwargs(" in runner
    assert "**bh_kwargs" in runner
    assert "bh_rungs_seen" in runner
    # Star glare is composite-side (before HUD), not a third Blender
    # glare node: the Phase 1 two-tier bloom count stays two.
    assert runner.count("CompositorNodeGlare") == 2


# ---------------------------------------------------------------- composite

def _bright_dot(size: int = 129) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[size // 2, size // 2] = 1.0
    return img


def test_star_glare_streaks_cardinal_axes() -> None:
    from hud_overlay.composite import apply_star_glare

    # A star-sized bright disc: streak brightness follows source flux,
    # so a single pixel is correctly faint and a disc streaks visibly.
    img = np.zeros((129, 129, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:129, 0:129]
    img[(yy - 64) ** 2 + (xx - 64) ** 2 <= 12 ** 2] = 1.0
    out = apply_star_glare(img, threshold=0.85,
                           strength=0.5, length_px=16.0)
    c = 64
    assert out[c, c + 30, 0] > 0.005       # horizontal streak
    assert out[c + 30, c, 0] > 0.005       # vertical streak
    # Diagonal stays dark: four-point star, not a blur disc.
    assert out[c + 30, c + 30, 0] < out[c, c + 30, 0] * 0.05
    assert out.max() <= 1.0


def test_star_glare_noop_cases() -> None:
    from hud_overlay.composite import apply_star_glare

    dim = np.full((32, 32, 3), 0.5, dtype=np.float32)
    assert np.array_equal(apply_star_glare(dim, threshold=0.85), dim)
    dot = _bright_dot(33)
    assert np.array_equal(apply_star_glare(dot, strength=0.0), dot)


def test_glare_applies_before_hud_layers() -> None:
    from hud_overlay.composite import composite_layers_float

    base = _bright_dot()
    card = Image.new("RGBA", (129, 129), (0, 0, 0, 0))
    # Opaque card block right of the star, inside the streak path.
    for x in range(74, 94):
        for y in range(54, 74):
            card.putpixel((x, y), (10, 20, 30, 255))
    glare = {"threshold": 0.85, "strength": 0.5, "length_px": 16.0}
    out = composite_layers_float(base, [card], vignette_strength=0.0,
                                 star_glare=glare)
    # Card pixels are exact: glare never touches the HUD.
    assert out[64, 84] == pytest.approx([10 / 255, 20 / 255, 30 / 255])
    # Base pixels outside the card carry the streak.
    assert out[64, 110, 0] > 0.0
    # Default (no glare) is the pre-Phase-2 result.
    plain = composite_layers_float(base, [card], vignette_strength=0.0)
    assert plain[64, 110, 0] == 0.0
    assert plain[64, 84] == pytest.approx([10 / 255, 20 / 255, 30 / 255])


def test_five_card_path_passes_glare_and_checks_awe() -> None:
    comp = _src("hud_overlay/composite.py")
    # Preview and master frame paths both streak before HUD.
    assert comp.count("star_glare=star_glare") == 2
    assert "awe films only" in comp
