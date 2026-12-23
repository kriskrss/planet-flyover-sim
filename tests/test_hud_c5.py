"""Phase 1 Proposal C5 tests: declarative 2x cards, card/disc-aware solver, 2-opt uncrossing, alpha fades."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from hud_overlay.cards import ResolvedCard, measure_card_box, resolve_cards_for_sequence
from hud_overlay.composite import composite_sequence
from hud_overlay.draw_hud import render_hud_frame
from hud_overlay.layout_solver import HudLayoutSolver
from sim_core.spec_schema import FilmSpec, load_spec
from verify.verify_hud_bounds import verify_hud_bounds

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_declarative_hud_cards_schema_and_2x_render(tmp_path: Path) -> None:
    spec_dict = {
        "slug": "test-cards",
        "template": "kepler_orbit",
        "duration_sec": 4.0,
        "fps": 30,
        "resolution": [1080, 1920],
        "hook": {"lines": ["One hook line."]},
        "epoch": {
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 1.0, "label": "1 SEC = 1 YR"},
                {"t_sec": 4.0, "rate_yr_per_sec": 1.0, "label": "1 SEC = 1 YR"},
            ],
        },
        "subjects": {
            "kepler_orbits": [
                {"name": "S2", "central_mass_msun": 4.3e6, "period_yr": 16.0, "semi_major_au": 1000.0, "eccentricity": 0.88}
            ]
        },
        "scale_map": {"scheme": "linear_v1"},
        "camera": {
            "rig": "continuous_spline",
            "keyframes": [
                {"t_sec": 0.0, "dist": 20.0, "elev_deg": 45.0, "azim_deg": 0.0, "target": "o"},
                {"t_sec": 4.0, "dist": 25.0, "elev_deg": 50.0, "azim_deg": 20.0, "target": "o"},
            ],
        },
        "hud": {
            "cards": [
                {
                    "id": "timer",
                    "preset": "stopwatch",
                    "anchor": "top_left",
                    "width_px": 460.0,
                    "header": "SOLAR CLOCK",
                    "rows": [{"label": "Frame", "truth_key": "t_yr", "fmt": "{:.1f}", "unit": "yr"}],
                },
                {
                    "id": "pill",
                    "preset": "comparison_pill",
                    "anchor": "bottom_left",
                    "width_px": 440.0,
                    "rows": [{"label": "Mass", "value": "4.3M Suns"}],
                },
            ]
        },
    }
    spec = FilmSpec.model_validate(spec_dict)
    npz_path = tmp_path / "truth.npz"
    np.savez(npz_path, t_yr=np.linspace(0.0, 4.0, 120))

    cards_seq = resolve_cards_for_sequence(spec, npz_path, 120)
    assert len(cards_seq) == 120
    assert len(cards_seq[0]) == 2

    solver = HudLayoutSolver(mode="right_column_docked")
    frames = [{"frame": 0, "t_sec": 0.0, "t_yr": 0.0, "rate_label": "1 SEC = 1 YR", "anchors": {}}]
    lay = solver.solve_sequence(frames, hook_lines=spec.hook.lines, cards_per_frame=[cards_seq[0]])[0]
    img = render_hud_frame(lay, spec.hook.lines, "NOW (+0 YR)", "1 SEC = 1 YR", supersample=2)
    assert img.size == (1080, 1920)
    assert int(np.sum(np.asarray(img)[:, :, 3] > 20)) > 8000


def test_card_aware_solver_hero_disc_repulsion_2opt_and_fades() -> None:
    # 1. Card-aware obstacle avoidance + Gate B2 catches injected collision
    wide_card_box = measure_card_box(
        card_id="wide_panel",
        preset="table",
        header="WIDE PANEL",
        rows=[("Metric A", "123.4 km", "#FFD27D")],
        notes=[],
        anchor="custom",
        x0=64.0,
        y0=360.0,
        width_px=800.0,
    )
    card = ResolvedCard(card_id="wide_panel", preset="table", header="WIDE PANEL", rows=[("Metric A", "123.4 km", "#FFD27D")], box=wide_card_box)

    # 2. Crossing anchors to test 2-opt uncrossing + late-entering anchor to test cosine alpha fade
    frames = []
    cards_seq = []
    for f in range(15):
        anchors = {
            "StarA": {"u": 260.0, "v": 820.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 5.0, "priority": 2.0},
            "StarB": {"u": 260.0, "v": 650.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 9.0, "priority": 1.0},
        }
        if f >= 3:
            anchors["LateStar"] = {"u": 300.0, "v": 900.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 12.0, "priority": 0.5}
        frames.append({"frame": f, "t_sec": f / 30.0, "t_yr": float(f), "rate_label": "1 SEC = 1 YR", "anchors": anchors})
        cards_seq.append([card])

    solver = HudLayoutSolver(mode="right_column_docked", fade_frames=10)
    layouts = solver.solve_sequence(frames, hook_lines=["Hook line"], cards_per_frame=cards_seq)

    # Gate B2 must pass with zero overlaps between card, hook, clock, and labels
    gate = verify_hud_bounds(
        anchors_or_path={"width": 1080, "height": 1920, "frames": frames},
        solved_layouts=layouts,
        cards_per_frame=cards_seq,
    )
    assert gate.passed, f"Card-aware solve failed Gate B2: {gate.errors}"

    # 2-opt uncrossing: StarB (higher v=650) sits ABOVE StarA (lower v=820)
    by_name0 = {l.name: l for l in layouts[0].labels}
    assert by_name0["StarB"].box.center[1] < by_name0["StarA"].box.center[1]
    assert by_name0["StarA"].alpha == 1.0

    # LateStar entering at frame 3 ramps smoothly via cosine fade instead of jumping to 1.0
    late_alphas = [
        next(l.alpha for l in lay.labels if l.name == "LateStar")
        for lay in layouts[3:13]
    ]
    assert 0.0 < late_alphas[0] < 0.2
    assert late_alphas == sorted(late_alphas)
    assert late_alphas[-1] == 1.0

    # Inject overlapping label directly against card and confirm Gate B2 rejects it
    bad_lbl = layouts[0].labels[0]
    from dataclasses import replace

    layouts[0].labels[0] = replace(bad_lbl, box=wide_card_box)
    bad_gate = verify_hud_bounds(anchors_or_path={"width": 1080, "height": 1920, "frames": frames}, solved_layouts=layouts, cards_per_frame=cards_seq)
    assert not bad_gate.passed and bad_gate.metrics["overlap_count"] >= 1

    # 3. 3D hero-disc repulsion in radial_callout mode
    rad_solver = HudLayoutSolver(mode="radial_callout", min_gap_px=10.0)
    rad_frames = [
        {
            "frame": 0,
            "t_sec": 0.0,
            "t_yr": 0.0,
            "anchors": {
                "Jupiter": {"u": 540.0, "v": 960.0, "z_cam": 10.0, "in_frame": True, "dist_ly": 1.0, "r_px": 110.0}
            },
        }
    ]
    rad_lay = rad_solver.solve_sequence(rad_frames, hook_lines=["Hero test"])[0]
    lbl_box = rad_lay.labels[0].box
    cx, cy = lbl_box.center
    assert np.hypot(cx - 540.0, cy - 960.0) >= 110.0


def test_composable_specs_card_regression_and_speed(tmp_path: Path) -> None:
    """Regression-test declarative card resolution on live v3 specs + 2x parallel composite speed."""
    slugs = [
        "voyager-light-day-v3",
        "star-types-ladder",
        "probes-saturn-cassini",
        "inside-europa-ocean",
    ]
    for slug in slugs:
        film_dir = REPO_ROOT / "films" / slug
        spec = load_spec(film_dir / "spec.yaml")
        truth_path = film_dir / "out" / "truth_frames.npz"
        n_frames = int(round(spec.duration_sec * spec.fps))
        cards = resolve_cards_for_sequence(spec, truth_path, n_frames)
        assert len(cards) == n_frames
        assert any(cards), f"{slug} produced no cards"

        # Check safe-zone compliance of resolved cards across sampled frames
        from hud_overlay.safe_zones import is_box_in_safe_zone

        for f_i in (0, n_frames // 2, n_frames - 1):
            for c in cards[f_i]:
                ok, errs = is_box_in_safe_zone(c.box)
                assert ok, f"{slug} frame {f_i} card {c.card_id} out of safe zone: {errs}"

    # Verify 2x single-pass compositing on 20 synthetic frames completes cleanly and fast
    src_dir = tmp_path / "f3d"
    dst_dir = tmp_path / "fcomp"
    src_dir.mkdir()
    blank = Image.new("RGB", (1080, 1920), (5, 7, 11))
    for i in range(20):
        blank.save(src_dir / f"frame_{i:04d}.png")

    spec = load_spec(REPO_ROOT / "films" / "voyager-light-day-v3" / "spec.yaml")
    truth_path = REPO_ROOT / "films" / "voyager-light-day-v3" / "out" / "truth_frames.npz"
    cards = resolve_cards_for_sequence(spec, truth_path, 20)
    hook_lines = list(spec.hook.lines) if spec.hook is not None else ["Voyager 1 at 1 light-day"]
    frames = [{"frame": i, "t_sec": i / 30.0, "t_yr": float(i), "rate_label": "1 SEC = 1 YR", "anchors": {}} for i in range(20)]
    solver = HudLayoutSolver()
    layouts = solver.solve_sequence(frames, hook_lines=hook_lines, cards_per_frame=cards)

    t0 = time.perf_counter()
    out = composite_sequence(
        frames_3d_dir=src_dir,
        frames_comp_dir=dst_dir,
        layouts=layouts,
        hook_lines=hook_lines,
        rate_labels=["1 SEC = 1 YR"] * 20,
        clock_texts=["NOW (+0 YR)"] * 20,
        workers=4,
    )
    dt = time.perf_counter() - t0
    assert len(out) == 20
    assert all(p.exists() for p in out)
    assert dt < 10.0
