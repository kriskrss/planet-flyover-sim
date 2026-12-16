"""Phase 2 Proposal B1 tests: DE440s, satellite/SBDB/exoplanet/binary catalogues, stars_6d_cache, Gate A."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import yaml

from sim_core.catalogues import (
    BinaryStarCatalogue,
    ExoplanetCatalogue,
    HYGCatalogue,
    JPLEphemeris,
    SatelliteCatalogue,
    SmallBodyCatalogue,
)
from sim_core.milkyway import load_hyg_slice
from verify.verify_spec import verify_spec

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def test_b1_checksums_and_lfs_resolved() -> None:
    checksums = {}
    for line in (DATA_DIR / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        checksums[rel] = digest

    expected_b1 = [
        "de440s.bsp",
        "jpl_satellites_v1.npz",
        "jpl_sbdb_pinned.json",
        "exoplanets_pinned.npz",
        "binaries_pinned.json",
        "stars_6d_cache.npz",
    ]
    for rel in expected_b1:
        p = DATA_DIR / rel
        assert p.exists(), f"Missing B1 data file {p}"
        assert rel in checksums, f"Missing checksum for {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == checksums[rel], f"SHA-256 mismatch for {rel}"

    athyg = DATA_DIR / "hyg-repo" / "data" / "athyg_v3" / "hyglike_from_athyg_v32.csv.gz"
    assert athyg.exists() and athyg.stat().st_size > 10_000_000
    assert hashlib.sha256(athyg.read_bytes()).hexdigest() == (
        "7f8b81fcbd1208756bb2b5ae4cb91e62b102f73b3887d15e05614e94099ba883"
    )


def test_de440s_uranus_2091_and_j2000_parity() -> None:
    jpl421 = JPLEphemeris(kernel="de421")
    jpl440 = JPLEphemeris(kernel="de440s")
    try:
        p421, v421 = jpl421.state_heliocentric("Uranus", jd=2451545.0)
        p440, v440 = jpl440.state_heliocentric("Uranus", jd=2451545.0)
        assert np.allclose(p421, p440, atol=1e-5)
        assert np.allclose(v421, v440, atol=1e-5)

        # Year 2091 (JD 2485000.5) is beyond DE421's 2053 cutoff and inside DE440s
        p2091, v2091 = jpl440.state_heliocentric("Uranus", jd=2485000.5)
        r = float(np.linalg.norm(p2091))
        assert 18.0 < r < 20.5
        assert np.all(np.isfinite(v2091))
    finally:
        jpl421.close()
        jpl440.close()


def test_hyg_stars_6d_cache_speed_and_parity() -> None:
    # Cold load (use_cache=False) vs cached load (use_cache=True)
    hyg_csv = HYGCatalogue(use_cache=False)
    t0 = time.perf_counter()
    hyg_cache = HYGCatalogue(use_cache=True)
    dt = time.perf_counter() - t0
    assert dt < 0.25, f"Cached HYGCatalogue load took {dt:.3f}s"

    for star in ("Sirius", "Proxima Centauri", "Ross 248", "Gliese 445", "Vega"):
        r_csv = hyg_csv.get_star(star)
        r_cache = hyg_cache.get_star(star)
        assert r_csv.hyg_id == r_cache.hyg_id
        assert np.array_equal(r_csv.helio_pos_pc, r_cache.helio_pos_pc)
        assert np.array_equal(r_csv.gc_pos_kpc, r_cache.gc_pos_kpc)

    bg_csv = hyg_csv.background_stars(mag_limit=6.5)
    bg_cache = hyg_cache.background_stars(mag_limit=6.5)
    assert np.array_equal(bg_csv["hyg_id"], bg_cache["hyg_id"])
    assert np.array_equal(bg_csv["pos_pc"], bg_cache["pos_pc"])

    sl_csv = load_hyg_slice(hyg_csv, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    sl_cache = load_hyg_slice(hyg_cache, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    assert np.array_equal(sl_csv["hyg_id"], sl_cache["hyg_id"])
    assert np.array_equal(sl_csv["pos_pc"], sl_cache["pos_pc"])

    # Gaia DR3 nearby < 50 pc cross-match lookup
    nearby = hyg_cache.nearby_stars_gaia_dr3(max_dist_pc=10.0, limit=50)
    assert len(nearby) >= 15
    prox = hyg_cache.get_star("Proxima Centauri", source="gaia_dr3")
    assert 4.20 < prox.dist_ly < 4.30


def test_satellites_sbdb_exoplanets_and_binaries() -> None:
    sats = SatelliteCatalogue()
    all_moons = sats.list_moons()
    assert len(all_moons) >= 100
    jup_all = sats.list_moons(parent="Jupiter")
    jup_pro = sats.list_moons(parent="Jupiter", retrograde=False)
    jup_ret = sats.list_moons(parent="Jupiter", retrograde=True)
    assert len(jup_all) >= 70
    assert len(jup_pro) >= 8 and len(jup_ret) >= 50
    io_xyz = sats.propagate_orbit_km("Io", np.array([2451545.0, 2451545.5]), parent="Jupiter")
    assert io_xyz.shape == (2, 3) and np.all(np.isfinite(io_xyz))

    sbdb = SmallBodyCatalogue()
    kamo = sbdb.get("Kamo'oalewa")
    assert 0.9 < kamo["a_au"] < 1.1 and kamo["e"] > 0.05
    assert sbdb.get("Apophis")["a_au"] > 0.8

    exo = ExoplanetCatalogue()
    hd = exo.get("HD 20782 b")
    assert hd["eccentricity"] > 0.90
    wd = exo.get("WD 1856+534 b")
    assert wd["period_days"] < 2.0

    bins = BinaryStarCatalogue()
    sir = bins.get("Sirius")
    assert sir["mass_b_msun"] > 0.9
    rel = bins.relative_orbit_au("Alpha Centauri", np.linspace(0.0, 80.0, 10))
    assert rel.shape == (10, 3) and np.all(np.isfinite(rel))


def test_gate_a_requires_gaia_and_exoplanet_attributions(tmp_path: Path) -> None:
    spec_dict = {
        "schema_version": 2,
        "slug": "test-b1-attributions",
        "template": "composable",
        "duration_sec": 1.0,
        "fps": 24,
        "timeline": {"kind": "static_comparison", "start_yr": 0.0, "label": "TEST"},
        "actors": [
            {"id": "stars", "kind": "star_field_6d", "tracked_stars": ["Proxima Centauri"], "source": "gaia_dr3", "max_bg_stars": 0},
            {"id": "exo", "kind": "kepler_bodies", "bodies": [{"name": "HD 20782 b", "catalogue": "exoplanet", "query": "HD 20782 b"}]},
        ],
        "scale_map": {"scheme": "linear_v1", "units_per_phys": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 10.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "HD 20782 b"},
                {"t_sec": 1.0, "dist": 10.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "HD 20782 b"},
            ],
        },
    }
    sp = tmp_path / "spec.yaml"
    sp.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    sc = tmp_path / "SCRIPT.md"
    sc.write_text("HYG CC BY-SA 4.0. Scaled for visibility.\n", encoding="utf-8")
    res_fail = verify_spec(sp, script_path=sc)
    assert not res_fail.passed
    assert any("Gaia DR3" in e for e in res_fail.errors)
    assert any("NASA Exoplanet Archive" in e for e in res_fail.errors)

    sc.write_text(
        "Star positions from HYG (CC BY-SA 4.0) and Gaia DR3. Exoplanet parameters from NASA Exoplanet Archive. Scaled for visibility.\n",
        encoding="utf-8",
    )
    res_ok = verify_spec(sp, script_path=sc)
    assert res_ok.passed, f"Unexpected Gate A errors: {res_ok.errors}"
