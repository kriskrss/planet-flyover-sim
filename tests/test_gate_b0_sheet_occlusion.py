"""Gate B0 sheet-occlusion model (Phase 2 side item 1).

The old test marched the sight line to each hero's centre and treated
the analytic sheet as a solid surface for every film. On the-well-ladder
(palette: neon, an open emissive wireframe) that reported 1,017
rim-occlusion frames, every one contradicted by the delivered render,
which shows the seated bodies plainly through the grid. The gate now:

- marches the sight line to the sphere's crown (a body is visible when
  any part of it is visible), and
- applies the solid-sheet ray-march only when the film's sheet palette
  is a solid surface; neon wireframe sheets record
  sheet_occlusion_tested=False and keep the diameter/clipping checks.

These tests pin both behaviours on the shipped films so the count
cannot silently regress.
"""

from __future__ import annotations

from pathlib import Path

from verify.verify_visibility import verify_visibility

REPO = Path(__file__).resolve().parents[1]


def test_well_ladder_neon_sheet_passes_without_occlusion_test() -> None:
    out = REPO / "films" / "the-well-ladder" / "out"
    res = verify_visibility(out, REPO / "films" / "the-well-ladder" / "spec.yaml")
    assert res.passed, res.errors[:5]
    assert res.metrics["occluded_frames"] == 0
    assert res.metrics["sheet_occlusion_tested"] is False
    # The non-occlusion checks still ran on the featured frames.
    assert res.metrics["frames_checked"] > 0
    assert res.metrics["clipped_frames"] == 0


def test_gravity_sheet_matte_keeps_full_occlusion_test() -> None:
    out = REPO / "films" / "the-gravity-sheet" / "out"
    res = verify_visibility(out, REPO / "films" / "the-gravity-sheet" / "spec.yaml")
    assert res.passed, res.errors[:5]
    assert res.metrics["sheet_occlusion_tested"] is True
    assert res.metrics["occluded_frames"] == 0
