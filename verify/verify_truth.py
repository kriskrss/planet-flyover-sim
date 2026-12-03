"""Gate B1 verifier: conservation laws, monotonicity, and frame-0 catalogue truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import default_data_dir
from sim_core import gravity_sheet as gs
from sim_core.spec_schema import load_spec

# Standard astronomy reference distances (light years) at present epoch (J2000 / Hipparcos)
BENCHMARK_STAR_DISTANCES_LY: dict[str, float] = {
    "sirius": 8.60,
    "canopus": 309.15,
    "arcturus": 36.72,
    "alpha centauri": 4.37,
    "rigil kentaurus": 4.37,
    "vega": 25.04,
    "capella": 42.80,
    "rigel": 862.85,
    "procyon": 11.46,
    "achernar": 139.44,
    "betelgeuse": 497.95,
    "hadar": 392.02,
    "altair": 16.73,
    "acrux": 321.97,
    "aldebaran": 66.64,
    "spica": 249.74,
    "antares": 553.75,
    "pollux": 33.78,
    "fomalhaut": 25.13,
    "mimosa": 278.53,
    "deneb": 1411.93,
    "toliman": 4.37,
    "regulus": 79.30,
    "adhara": 405.16,
    "castor": 50.87,
    "kochab": 130.93,
    "proxima": 4.24,
    "proxima centauri": 4.24,
    "barnard's star": 5.96,
}


@dataclass
class GateB1Result:
    """Structured output of Gate B1 physics truth checks."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_truth(
    truth_dir: Path | str,
    spec_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    max_energy_drift: float = 1e-4,
    max_angmom_drift: float = 1e-4,
) -> GateB1Result:
    """Verify truth_frames.npz and truth_summary.json against physics and catalogue invariants."""
    errors: list[str] = []
    metrics: dict[str, float] = {}

    t_dir = Path(truth_dir)
    npz_path = t_dir / "truth_frames.npz"
    summary_path = t_dir / "truth_summary.json"
    if not npz_path.exists():
        return GateB1Result(passed=False, errors=[f"Missing {npz_path}"])
    if not summary_path.exists():
        return GateB1Result(passed=False, errors=[f"Missing {summary_path}"])

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(npz_path)
    expected_sha = summary.get("truth_frames_sha256")
    if expected_sha != actual_sha:
        errors.append(f"SHA-256 mismatch: summary={expected_sha}, actual={actual_sha}")

    resolved_data = Path(data_dir) if data_dir is not None else default_data_dir()
    spec = load_spec(spec_path) if spec_path is not None else None

    with np.load(npz_path, allow_pickle=False) as data:
        # NaN / Inf check across all numeric arrays
        for key in data.files:
            arr = data[key]
            if np.issubdtype(arr.dtype, np.number):
                if not np.all(np.isfinite(arr)):
                    errors.append(f"Non-finite values found in array '{key}'")

        if "t_yr" not in data.files:
            errors.append("Missing 't_yr' array in truth_frames.npz")
            return GateB1Result(passed=False, errors=errors, metrics=metrics)

        t_yr = data["t_yr"]
        expected_frames = int(summary.get("num_frames", len(t_yr)))
        if len(t_yr) != expected_frames:
            errors.append(f"Frame count mismatch: len(t_yr)={len(t_yr)} vs summary={expected_frames}")
        if spec is not None:
            spec_frames = int(round(spec.duration_sec * spec.fps))
            if len(t_yr) != spec_frames:
                errors.append(f"Frame count mismatch vs spec: {len(t_yr)} != {spec_frames}")

        diffs = np.diff(t_yr)
        if "rate_yr_per_sec" in data.files and np.all(data["rate_yr_per_sec"] > 0.0):
            if np.any(diffs <= 0.0):
                errors.append("t_yr is not strictly increasing despite positive clock rates")
        elif np.any(diffs < 0.0):
            errors.append("t_yr decreases across frames")

        if "energy_drift_max" in data.files:
            e_drift = float(data["energy_drift_max"])
            metrics["energy_drift_max"] = e_drift
            if e_drift > max_energy_drift:
                errors.append(
                    f"Energy drift {e_drift:.3e} exceeds tolerance {max_energy_drift:.3e}"
                )

        if "angmom_drift_max" in data.files:
            l_drift = float(data["angmom_drift_max"])
            metrics["angmom_drift_max"] = l_drift
            if l_drift > max_angmom_drift:
                errors.append(
                    f"Angular momentum drift {l_drift:.3e} exceeds tolerance {max_angmom_drift:.3e}"
                )

        if spec is not None and spec.template in ("gravity_grid", "gravity_sheet"):
            layout = summary.get("sheet_layout", {})
            masses = layout.get("masses_msun", {})
            # Hard fail 17: well depths strictly increase with mass.
            order = ["Moon", "Earth", "Jupiter", "Sun"]
            depths = {}
            for name in order:
                w = gs.well_weight(masses[name],
                                   sun_well_weight=layout.get("sun_well_weight", 5.0),
                                   gamma=layout.get("mass_exponent", 0.30))
                depths[name] = gs.well_depth(w, gs.well_eps(name, w))
            for a, b in zip(order, order[1:]):
                if not depths[a] < depths[b]:
                    errors.append(f"Well-depth order broken: {a} ({depths[a]:.3f}) !< {b} ({depths[b]:.3f})")
            if not depths["Sun"] < float(layout.get("bh_throat_depth", 14.0)):
                errors.append("Well-depth order broken: Sun well not shallower than the black hole throat")
            metrics["well_depths"] = {k: round(v, 3) for k, v in depths.items()}
            # Seating spot check for the Sun and Jupiter.
            if "seated_names" in data.files and "seated_xyz" in data.files:
                names = [str(n) for n in data["seated_names"]]
                seated = data["seated_xyz"]
                radii = np.array([gs.SPHERE_RADII.get(n, 0.06) for n in names])
                throat = (
                    {
                        "x": layout["bh_center_xy"][0], "y": layout["bh_center_xy"][1],
                        "rh": layout["rh_units"], "core_depth": layout["bh_throat_depth"],
                        "r_cut": 30.0, "w_bh": 2.4,
                    }
                    if summary.get("compact_objects")
                    else None
                )
                planet_names_all = [str(n) for n in data["planet_names"]]
                for f in (0, len(t_yr) // 2, len(t_yr) - 1):
                    wells_f = []
                    well_names = []
                    for i, name in enumerate(names):
                        if name.startswith("BH test"):
                            continue
                        well_names.append(name)
                        # Wells sit at body CENTRES, as the bake placed
                        # them: planet centres come from the planets
                        # branch; moon centres are their seated positions
                        # (their seating shift is a few hundredths).
                        if name in planet_names_all:
                            wx, wy = data["planet_scene_xyz"][f, planet_names_all.index(name), :2]
                        else:
                            wx, wy = seated[f, i, :2]
                        w_name = gs.well_weight(masses[name],
                                               sun_well_weight=layout.get("sun_well_weight", 5.0),
                                               gamma=layout.get("mass_exponent", 0.30))
                        wells_f.append({
                            "x": float(wx), "y": float(wy),
                            "W": w_name,
                            "eps": gs.well_eps(name, w_name),
                            "r_cut": 30.0 if name == "Sun" else 8.0,
                        })
                    for i, name in ((0, "Sun"), (names.index("Jupiter"), "Jupiter")):
                        # Mirror the bake: a planet seats on the full sheet
                        # (its own well included) without its moons' wells,
                        # and the surface is evaluated at the body's centre,
                        # not its seated (shifted) position.
                        children = {
                            m for m, el in gs.J2000_SATELLITE_ELEMENTS.items()
                            if el.get("parent") == name
                        }
                        others = [
                            w for j, w in enumerate(wells_f)
                            if well_names[j] not in children
                        ]
                        centre_xy = data["planet_scene_xyz"][f, planet_names_all.index(name), :2]
                        z_bg, normals = gs.evaluate_sheet_height_and_normals(
                            centre_xy[None, :], others, throat=throat
                        )
                        expect = z_bg[0] + gs.seat_eta(name) * radii[i] * normals[0, 2]
                        if abs(float(seated[f, i, 2]) - expect) > 0.02:
                            errors.append(f"Seating gap off at frame {f} for {name}")
            # Galilean Laplace relation from moon angles around Jupiter.
            # Angles are measured around Jupiter's true centre (the planets
            # branch positions), not its seated display position, and fitted
            # over the settled-clock window (27.5 to 34 s): the full Jupiter stop
            # the clock is still ramping down and Io's per-frame angle step
            # reaches pi, which aliases any fit.
            if "moons_scene_xyz" in data.files and "moons_names" in data.files:
                moon_names = [str(n) for n in data["moons_names"]]
                planet_names = [str(n) for n in data["planet_names"]]
                jup = data["planet_scene_xyz"][:, planet_names.index("Jupiter"), :2]
                act2 = (data["t_sec"] >= 27.5) & (data["t_sec"] <= 34.0)
                rates = {}
                for j, name in enumerate(moon_names):
                    if name not in ("Io", "Europa", "Ganymede"):
                        continue
                    rel = data["moons_scene_xyz"][act2, j, :2] - jup[act2]
                    angle = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
                    slope, _ = np.polyfit(data["t_yr"][act2], angle, 1)
                    rates[name] = slope
                if len(rates) == 3:
                    laplace = rates["Io"] - 3.0 * rates["Europa"] + 2.0 * rates["Ganymede"]
                    if abs(laplace) / abs(rates["Io"]) > 0.005:
                        errors.append(f"Galilean Laplace residual too large: {laplace:.3e}")
                    metrics["galilean_laplace_rel"] = float(abs(laplace) / abs(rates["Io"]))
            # Black hole test spheres: stable pair, monotonic plunge.
            if "bh_test_r_rs" in data.files and data["bh_test_r_rs"].shape[1] >= 3:
                r_rs = data["bh_test_r_rs"]
                for k in (0, 1):
                    if np.min(r_rs[:, k]) <= 3.0 or np.max(r_rs[:, k]) >= 8.0:
                        errors.append(f"BH test sphere {k} left its stable band")
                plunge = r_rs[:, 2]
                if plunge[-1] > 1.05:
                    errors.append("BH plunging sphere did not reach the horizon")
                falling = plunge[plunge < 2.85]
                if len(falling) > 1 and np.any(np.diff(falling) > 1e-6):
                    errors.append("BH plunging sphere radius is not monotonic")


        # Frame-0 star distance cross-check against HYG and standard reference table
        start_yr = float(summary.get("start_yr", 0.0))
        if abs(start_yr) < 1e-6 and "tracked_names" in data.files and "tracked_dist_ly" in data.files:
            hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
            names = [str(n) for n in data["tracked_names"]]
            dists0 = data["tracked_dist_ly"][0]
            max_hyg_err = 0.0
            max_bench_err = 0.0
            for idx, name in enumerate(names):
                d_sim = float(dists0[idx])
                rec = hyg.get_star(name)
                hyg_err = abs(d_sim - rec.dist_ly)
                max_hyg_err = max(max_hyg_err, hyg_err)
                if hyg_err > 1e-3:
                    errors.append(
                        f"Frame-0 distance mismatch vs HYG for {name}: sim={d_sim:.4f} ly vs HYG={rec.dist_ly:.4f} ly"
                    )
                bench_key = name.strip().lower()
                if bench_key in BENCHMARK_STAR_DISTANCES_LY:
                    ref_ly = BENCHMARK_STAR_DISTANCES_LY[bench_key]
                    bench_err = abs(d_sim - ref_ly)
                    max_bench_err = max(max_bench_err, bench_err)
                    if bench_err > 0.05:
                        errors.append(
                            f"Frame-0 distance mismatch vs standard reference for {name}: sim={d_sim:.3f} ly vs ref={ref_ly:.3f} ly"
                        )
            metrics["max_frame0_hyg_err_ly"] = max_hyg_err
            metrics["max_frame0_ref_err_ly"] = max_bench_err

    return GateB1Result(passed=len(errors) == 0, errors=errors, metrics=metrics)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Gate B1 verification on baked truth files.")
    parser.add_argument("truth_dir", type=Path, help="Directory holding truth_frames.npz and truth_summary.json")
    parser.add_argument("--spec", type=Path, default=None, help="Optional path to spec.yaml")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory")
    args = parser.parse_args()

    result = verify_truth(args.truth_dir, spec_path=args.spec, data_dir=args.data_dir)
    print(
        json.dumps(
            {
                "passed": result.passed,
                "errors": result.errors,
                "metrics": result.metrics,
            },
            indent=2,
        )
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
