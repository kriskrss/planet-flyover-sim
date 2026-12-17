"""Batch calibration solver: margin targets, two independent knobs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.calibrate_proofs import solve


def test_ton618_mid_blowout_moves_zoom_not_fill():
    # Dec 17 2026 Mac: frame0 15.4%, mid 67.4% at fill 0.52 zoom 7.
    r = solve({"frame0_occupancy": 0.1543, "mid_occupancy": 0.6743,
               "banding": 0.0034, "thumbnail_contrast": 0.9373},
              {"fill_frac": 0.52, "zoom_ratio": 7.0,
               "dither_amplitude_lsb": 4.0})
    assert "fill_frac" not in r["changes"]
    assert r["changes"]["zoom_ratio"] == 11.24
    assert r["predicted"]["mid_occupancy"] == 0.42


def test_three_body_inside_targets_no_change():
    # Dec 17 2026 Mac rebuild2: 14.4% / 7.1%, banding 0.0191 is
    # over the 0.012 margin target, vignette already 0.05.
    r = solve({"frame0_occupancy": 0.1436, "mid_occupancy": 0.071,
               "banding": 0.0191, "thumbnail_contrast": 0.9725},
              {"fill_frac": 0.655, "zoom_ratio": 4.05,
               "vignette_strength": 0.05})
    assert r["changes"] == {}
    assert any("banding" in n for n in r["notes"])


def test_empty_speck_pushes_fill_up():
    r = solve({"frame0_occupancy": 0.01, "mid_occupancy": 0.02},
              {"fill_frac": 0.30, "zoom_ratio": 8.0})
    assert r["changes"]["fill_frac"] > 0.30
    assert r["changes"]["fill_frac"] == 0.72  # capped
    assert any("capped" in n for n in r["notes"])


def test_banding_cuts_vignette_before_dither():
    r = solve({"frame0_occupancy": 0.2, "mid_occupancy": 0.2,
               "banding": 0.03},
              {"fill_frac": 0.5, "zoom_ratio": 5.0,
               "vignette_strength": 0.15, "dither_amplitude_lsb": 2.0})
    assert r["changes"]["vignette_strength"] == 0.05
    assert r["changes"]["dither_amplitude_lsb"] == 4.0


def test_missing_knobs_note_not_guess():
    r = solve({"frame0_occupancy": 0.9, "mid_occupancy": 0.9}, {})
    assert r["changes"] == {}
    assert len(r["notes"]) == 2
