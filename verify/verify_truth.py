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
        tl_kind = summary.get("timeline_kind", "integrated_clock")
        if tl_kind not in ("parameter_sweep", "static_comparison"):
            if "rate_yr_per_sec" in data.files and np.all(data["rate_yr_per_sec"] > 0.0):
                if np.any(diffs <= 0.0):
                    errors.append("t_yr is not strictly increasing despite positive clock rates")
            elif np.any(diffs < 0.0):
                errors.append("t_yr decreases across frames")

        pkg_path = t_dir / "scene_package.json"
        if pkg_path.exists():
            try:
                pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
                for actor in pkg.get("actors", []):
                    pk = actor.get("pos_key")
                    if pk and pk not in data.files:
                        errors.append(f"scene_package actor '{actor.get('id')}' missing pos_key '{pk}' in truth_frames.npz")
            except Exception as exc:
                errors.append(f"Invalid scene_package.json: {exc}")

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
            ladder_wells = layout.get("ladder_wells")
            if ladder_wells and "seated_names" in data.files and "seated_xyz" in data.files:
                # Ladder films (the-well-ladder): when the rungs carry
                # a truth block, depths and radii must match the
                # played-scale mapping recomputed here from the
                # declared true masses and radii; every body must seat
                # on the full sheet built from the declared wells,
                # with the same z-only seat formula and 0.02 tolerance
                # as the sheet film's spot check below. The spot check
                # itself assumes orbiting planets and the formula eps
                # values, so it does not apply to a declared ladder.
                order_l = layout.get("ladder_order", list(ladder_wells))
                ldepths = {
                    n: gs.well_depth(
                        float(ladder_wells[n]["W"]), float(ladder_wells[n]["eps"])
                    )
                    for n in order_l
                }
                ladder_truth = layout.get("ladder_truth") or {}
                if ladder_truth:
                    # Played-scale ladder (Dec 3, 2026): every depth
                    # must equal the log map on surface potential
                    # (gs.ladder_display_depth) recomputed here from
                    # the rung's declared true mass and radius, with
                    # the reference escape velocity derived from the
                    # same declared inputs (gs.ladder_reference_v_esc);
                    # escape velocity is c for a black hole, so every
                    # black hole depth must land on the cap and all
                    # four must be equal. Every body radius must equal
                    # the power map on the true radius
                    # (gs.ladder_display_radius), every black hole's
                    # funnel width and mouth must equal the derivation
                    # from its display radius, and every black hole's
                    # declared radius must match its Schwarzschild
                    # radius within the published rounding. This
                    # replaces the rising-order check for mapped
                    # ladders: under the mapping the depths follow
                    # escape velocity, not rung order (Betelgeuse is
                    # shallower than the Sun), so the mapping itself is
                    # the truth being verified.
                    v_ref = gs.ladder_reference_v_esc(
                        [
                            {
                                "name": n,
                                "mass_msun": ladder_truth[n]["mass_msun"],
                                "radius_km": ladder_truth[n]["radius_km"],
                                "kind": ladder_truth[n]["kind"],
                            }
                            for n in order_l
                        ]
                    )
                    scale_rec = layout.get("ladder_scale") or {}
                    if scale_rec:
                        rec_v = float(scale_rec.get("v_ref_km_s", v_ref))
                        if abs(rec_v - v_ref) > 1e-9 * v_ref:
                            errors.append(
                                f"Ladder scale v_ref drift: baked {rec_v:.6g} "
                                f"vs recomputed {v_ref:.6g} km/s"
                            )
                    radii_map = layout.get("sphere_radii", {})
                    bh_depths: list[float] = []
                    for n in order_l:
                        t = ladder_truth[n]
                        if t["kind"] == "black_hole":
                            bh_depths.append(ldepths[n])
                            rs = gs.schwarzschild_radius_km(float(t["mass_msun"]))
                            if abs(float(t["radius_km"]) - rs) > 0.02 * rs:
                                errors.append(
                                    f"Ladder horizon radius off for {n}: declared "
                                    f"{float(t['radius_km']):.6g} km vs Schwarzschild "
                                    f"{rs:.6g} km (2% published-rounding tolerance)"
                                )
                            v = gs.C_KM_S
                        else:
                            v = gs.escape_velocity_km_s(
                                float(t["mass_msun"]), float(t["radius_km"])
                            )
                        expect_d = gs.ladder_display_depth(v, v_ref)
                        got_d = ldepths[n]
                        if abs(got_d - expect_d) > max(1e-12, 1e-6 * expect_d):
                            errors.append(
                                f"Ladder played-scale depth off for {n}: baked "
                                f"{got_d:.6g} vs log-map depth {expect_d:.6g}"
                            )
                        expect_r = gs.ladder_display_radius(float(t["radius_km"]))
                        got_r = float(radii_map.get(n, -1.0))
                        if abs(got_r - expect_r) > 1e-9 * max(1.0, expect_r):
                            errors.append(
                                f"Ladder played-scale radius off for {n}: baked "
                                f"{got_r:.6g} vs power-map radius {expect_r:.6g}"
                            )
                        if t["kind"] == "black_hole":
                            expect_eps = gs.ladder_black_hole_eps(expect_r)
                            got_eps = float(ladder_wells[n]["eps"])
                            if abs(got_eps - expect_eps) > 1e-9 * max(1.0, expect_eps):
                                errors.append(
                                    f"Ladder black hole eps off for {n}: baked "
                                    f"{got_eps:.6g} vs derived {expect_eps:.6g}"
                                )
                            expect_rc = gs.ladder_black_hole_r_cut(expect_r)
                            got_rc = float(ladder_wells[n]["r_cut"])
                            if abs(got_rc - expect_rc) > 1e-9 * max(1.0, expect_rc):
                                errors.append(
                                    f"Ladder black hole r_cut off for {n}: baked "
                                    f"{got_rc:.6g} vs derived {expect_rc:.6g}"
                                )
                    if bh_depths and max(bh_depths) - min(bh_depths) > 1e-9:
                        errors.append(
                            "Ladder black hole depths are not all equal: "
                            f"{[round(d, 6) for d in bh_depths]}"
                        )
                    metrics["ladder_depths"] = {
                        k: float(f"{v:.6g}") for k, v in ldepths.items()
                    }
                    metrics["ladder_v_ref_km_s"] = float(f"{v_ref:.6g}")
                else:
                    for a, b in zip(order_l, order_l[1:]):
                        if not ldepths[a] < ldepths[b]:
                            errors.append(
                                f"Ladder depth order broken: {a} ({ldepths[a]:.3f}) !< {b} ({ldepths[b]:.3f})"
                            )
                    metrics["ladder_depths"] = {k: round(v, 3) for k, v in ldepths.items()}
                names_l = [str(n) for n in data["seated_names"]]
                seated_l = data["seated_xyz"]
                radii_l = np.array(
                    [float(layout.get("sphere_radii", {}).get(n, 0.06)) for n in names_l]
                )
                wells_l = [
                    {
                        "x": float(ladder_wells[n]["x"]),
                        "y": float(ladder_wells[n]["y"]),
                        "W": float(ladder_wells[n]["W"]),
                        "eps": float(ladder_wells[n]["eps"]),
                        "r_cut": float(ladder_wells[n]["r_cut"]),
                    }
                    for n in names_l
                ]
                xy_l = np.array([[w["x"], w["y"]] for w in wells_l], dtype=np.float64)
                expect_l = gs.seat_spheres_on_sheet(
                    xy_l, radii_l, wells_l, eta=[gs.seat_eta(n) for n in names_l]
                )
                for f in (0, len(t_yr) // 2, len(t_yr) - 1):
                    gap = np.abs(seated_l[f] - expect_l)
                    if float(gap.max()) > 0.02:
                        bad = names_l[
                            int(np.unravel_index(int(np.argmax(gap)), gap.shape)[0])
                        ]
                        errors.append(
                            f"Ladder seating gap off at frame {f} for {bad}: {float(gap.max()):.4f}"
                        )
            # Seating spot check for the Sun and Jupiter.
            elif "seated_names" in data.files and "seated_xyz" in data.files:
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

        # Gate B1 pairwise_ratio_check + true-scale comparison ring verification (Rig v8 M1.1).
        pw_errors, pw_metrics = verify_pairwise_ratios(data, rel_tol=1e-3)
        errors.extend(pw_errors)
        metrics.update(pw_metrics)

    return GateB1Result(passed=len(errors) == 0, errors=errors, metrics=metrics)


def verify_pairwise_ratios(
    npz_data,
    *,
    rel_tol: float = 1e-3,
    ladders_path: Path | str | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Gate B1 pairwise_ratio_check & true-scale comparison ring verifier (Rig v8 M1.1).

    Checks two invariants at relative tolerance ``rel_tol`` (default ``1e-3 = 0.1%``):
    1. Every scale-journey ladder ``{prefix}_names`` + ``{prefix}_sizes`` (and
       optional ``{prefix}_pairwise_ratios``) in ``truth_frames.npz`` matches
       ``sim_core.scale_journey.pairwise_ratio_check`` against pinned catalogue
       records and remains strictly ascending when the pinned subset is ascending.
    2. True-scale comparison ring arrays (``comparison_ring_radii_au``,
       ``comparison_ring_radii_rg``, ``comparison_ring_drawn_radii``,
       ``comparison_ring_true_ratio``) preserve their exact physical ratio
       (e.g. ``34.796:1`` TON 618 ``r_s`` vs Neptune orbit) to ``< rel_tol``.
    """
    from sim_core.scale_journey import load_ladders, pairwise_ratio_check
    from verify.verify_bh_shadow import (
        AU_KM,
        COMPARISON_RINGS_AU,
        schwarzschild_radius_km,
    )

    errors: list[str] = []
    metrics: dict[str, float] = {}
    files = set(npz_data.files)
    tol = float(rel_tol)

    # Index all pinned scale-ladder records by lower-case name.
    ladders = load_ladders(ladders_path)
    pinned_by_name: dict[str, dict] = {}
    for ladder_recs in ladders.values():
        if isinstance(ladder_recs, list):
            for rec in ladder_recs:
                if isinstance(rec, dict) and rec.get("name"):
                    pinned_by_name[str(rec["name"]).strip().lower()] = rec

    max_pw_err = 0.0
    pw_checked = 0
    for key in sorted(files):
        if not key.endswith("_names"):
            continue
        prefix = key[:-6]
        sizes_key = f"{prefix}_sizes"
        if sizes_key not in files:
            continue
        names = [str(v) for v in npz_data[key].tolist()]
        sizes = np.asarray(npz_data[sizes_key], dtype=np.float64).ravel()
        if len(names) < 2 or len(names) != len(sizes):
            continue
        matched = [pinned_by_name.get(n.strip().lower()) for n in names]
        if not all(rec is not None for rec in matched):
            continue
        expected_checks = pairwise_ratio_check([rec for rec in matched if rec is not None])
        if np.any(sizes <= 0.0) or not np.all(np.isfinite(sizes)):
            errors.append(f"pairwise_ratio_check ({prefix}): non-positive or non-finite sizes")
            continue
        baked_ratios = sizes[1:] / sizes[:-1]
        for idx, chk in enumerate(expected_checks):
            exp_r = float(chk["ratio"])
            got_r = float(baked_ratios[idx])
            rel_err = abs(got_r - exp_r) / max(abs(exp_r), 1e-12)
            max_pw_err = max(max_pw_err, rel_err)
            pw_checked += 1
            if rel_err > tol:
                errors.append(
                    f"pairwise_ratio_check ({prefix} {chk['from']} -> {chk['to']}): "
                    f"baked ratio {got_r:.6g} differs from pinned {exp_r:.6g} "
                    f"(rel_err={rel_err:.4%} > {tol:.2%})"
                )
        ratios_key = f"{prefix}_pairwise_ratios"
        if ratios_key in files:
            stored = np.asarray(npz_data[ratios_key], dtype=np.float64).ravel()
            if len(stored) != len(expected_checks):
                errors.append(
                    f"pairwise_ratio_check ({ratios_key}): length {len(stored)} != {len(expected_checks)}"
                )
            else:
                for idx, chk in enumerate(expected_checks):
                    exp_r = float(chk["ratio"])
                    got_s = float(stored[idx])
                    rel_err = abs(got_s - exp_r) / max(abs(exp_r), 1e-12)
                    max_pw_err = max(max_pw_err, rel_err)
                    if rel_err > tol:
                        errors.append(
                            f"pairwise_ratio_check ({ratios_key}[{idx}]): "
                            f"stored ratio {got_s:.6g} != pinned {exp_r:.6g} "
                            f"(rel_err={rel_err:.4%} > {tol:.2%})"
                        )
    if pw_checked > 0:
        metrics["pairwise_ratio_pairs_checked"] = float(pw_checked)
        metrics["pairwise_ratio_max_rel_err"] = float(max_pw_err)

    # True-Scale Comparison Ring ratio check (e.g., 34.8:1 TON 618 r_s vs Neptune orbit).
    if "comparison_ring_radii_au" in files:
        r_au = np.asarray(npz_data["comparison_ring_radii_au"], dtype=np.float64).ravel()
        if r_au.size != 2 or np.any(r_au <= 0.0) or not np.all(np.isfinite(r_au)):
            errors.append(
                f"comparison_ring_radii_au must have 2 positive finite radii, got {r_au.tolist()}"
            )
        else:
            true_ratio = float(r_au[0] / r_au[1])
            max_comp_err = 0.0

            # If TON 618 vs Neptune orbit, pin against canonical physical ratio (34.796:1).
            if "comparison_ring_names" in files:
                cnames = [str(v).lower() for v in npz_data["comparison_ring_names"].tolist()]
                if len(cnames) == 2 and "ton 618" in cnames[0] and "neptune" in cnames[1]:
                    ton_rec = pinned_by_name.get("ton 618")
                    if ton_rec is not None:
                        exp_rs_au = schwarzschild_radius_km(float(ton_rec["mass_msun"])) / AU_KM
                        exp_nep_au = float(COMPARISON_RINGS_AU["neptune_orbit_30au"])
                        exp_ratio = exp_rs_au / exp_nep_au
                        rel_err = abs(true_ratio - exp_ratio) / exp_ratio
                        max_comp_err = max(max_comp_err, rel_err)
                        if rel_err > tol:
                            errors.append(
                                f"comparison_ring TON 618/Neptune AU ratio {true_ratio:.6f} "
                                f"!= pinned {exp_ratio:.6f} (rel_err={rel_err:.4%} > {tol:.2%})"
                            )

            if "comparison_ring_true_ratio" in files:
                baked_tr = float(np.asarray(npz_data["comparison_ring_true_ratio"], dtype=np.float64).ravel()[0])
                rel_err = abs(baked_tr - true_ratio) / true_ratio
                max_comp_err = max(max_comp_err, rel_err)
                if rel_err > tol:
                    errors.append(
                        f"comparison_ring_true_ratio {baked_tr:.6f} != AU ratio {true_ratio:.6f} "
                        f"(rel_err={rel_err:.4%} > {tol:.2%})"
                    )

            for rkey in ("comparison_ring_radii_rg", "comparison_ring_drawn_radii"):
                if rkey not in files:
                    continue
                vals = np.asarray(npz_data[rkey], dtype=np.float64).ravel()
                if vals.size != 2 or np.any(vals <= 0.0) or not np.all(np.isfinite(vals)):
                    errors.append(f"{rkey} must have 2 positive finite radii, got {vals.tolist()}")
                    continue
                got_ratio = float(vals[0] / vals[1])
                rel_err = abs(got_ratio - true_ratio) / true_ratio
                max_comp_err = max(max_comp_err, rel_err)
                if rel_err > tol:
                    errors.append(
                        f"{rkey} ratio {got_ratio:.6f} != true ratio {true_ratio:.6f} "
                        f"(rel_err={rel_err:.4%} > {tol:.2%})"
                    )

            metrics["comparison_ring_true_ratio"] = float(true_ratio)
            metrics["comparison_ring_ratio_rel_err"] = float(max_comp_err)

    return errors, metrics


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


# ---------------------------------------------------------------------------
# Phase 3 A2 Gate B1 additions: generalized-energy and convergence checks
# for the adaptive integrators. These are library-level checks the bake
# and the test suite call directly; the file-level verify_truth above is
# unchanged.
# ---------------------------------------------------------------------------


def verify_generalized_energy(
    pos_series: np.ndarray,
    vel_series: np.ndarray,
    masses: np.ndarray,
    physics: dict | None = None,
    max_drift: float = 1e-6,
    G: float | None = None,
    softening: float = 0.0,
    c: float | None = None,
) -> GateB1Result:
    """Check conservation of the generalized (Newtonian + J2 + 1PN) energy.

    pos_series / vel_series have shape (T, N, 3). When pn1 is enabled on a
    primary, generalized_energy includes the test-particle 1PN Hamiltonian
    term, so drift is bounded down to the O(v^6 / c^4) 2PN floor.
    """
    from sim_core.constants import G_AU_YR_MSUN
    from sim_core.integrators import C_AU_PER_YR, generalized_energy

    g_val = G_AU_YR_MSUN if G is None else float(G)
    c_val = C_AU_PER_YR if c is None else float(c)
    pos_series = np.asarray(pos_series, dtype=np.float64)
    vel_series = np.asarray(vel_series, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    energies = np.array(
        [
            generalized_energy(
                pos_series[i],
                vel_series[i],
                masses,
                G=g_val,
                softening=softening,
                physics=physics,
                c=c_val,
            )
            for i in range(len(pos_series))
        ]
    )
    e0 = float(energies[0])
    drift = float(np.max(np.abs(energies - e0)) / max(abs(e0), 1e-30))
    errors: list[str] = []
    if not np.all(np.isfinite(energies)):
        errors.append("Non-finite generalized energy in series")
    if drift > max_drift:
        errors.append(
            f"Generalized energy drift {drift:.3e} exceeds bound {max_drift:.3e}"
        )
    return GateB1Result(
        passed=not errors,
        errors=errors,
        metrics={"generalized_energy_drift": drift, "energy0": e0},
    )


def verify_adaptive_convergence(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_out: np.ndarray,
    physics: dict | None = None,
    rtol: float = 1e-11,
    max_final_sep: float = 1e-6,
    G: float | None = None,
    softening: float = 0.0,
    c: float | None = None,
) -> GateB1Result:
    """Integrate at rtol and at rtol/100; the end states must agree.

    This is the adaptive-step convergence leg of Gate B1: a stepper that
    claims a tolerance must land within max_final_sep (position units)
    of the same integration run one hundred times tighter.
    """
    from sim_core.constants import G_AU_YR_MSUN
    from sim_core.integrators import C_AU_PER_YR, ias15_nbody

    g_val = G_AU_YR_MSUN if G is None else float(G)
    c_val = C_AU_PER_YR if c is None else float(c)
    coarse = ias15_nbody(
        pos0, vel0, masses, t_out,
        G=g_val, softening=softening, physics=physics,
        rtol=rtol, atol=rtol * 1e-2, c=c_val,
    )
    fine = ias15_nbody(
        pos0, vel0, masses, t_out,
        G=g_val, softening=softening, physics=physics,
        rtol=rtol / 100.0, atol=rtol * 1e-4, c=c_val,
    )
    sep = float(np.max(np.linalg.norm(coarse["pos"][-1] - fine["pos"][-1], axis=-1)))
    errors: list[str] = []
    if sep > max_final_sep:
        errors.append(
            f"Adaptive convergence: final separation {sep:.3e} exceeds {max_final_sep:.3e}"
        )
    return GateB1Result(
        passed=not errors,
        errors=errors,
        metrics={
            "adaptive_final_separation": sep,
            "coarse_steps": float(coarse["n_steps"]),
            "fine_steps": float(fine["n_steps"]),
        },
    )
