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
