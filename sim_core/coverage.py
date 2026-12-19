"""Composable coverage list (Rig v5 Phase 5).

Every actor kind the composable bake and scene runner support, with
the film types it can carry. A new topic that fits this list is built
as spec plus pinned data only, with no new sim_core module and no new
Blender template. The bespoke budget test keeps this list honest:
every kind named here must exist in the bake, and vice versa.
"""
from __future__ import annotations

# kind -> film types it can carry without new code.
COVERAGE: dict[str, list[str]] = {
    "ephemeris_bodies": ["planet flybys", "moon tours", "sky events"],
    "kepler_bodies": ["asteroid flybys", "comet returns", "exoplanet transits"],
    "nbody_group": ["resonant chains", "binary systems", "moon systems"],
    "particle_swarm": ["rings", "belts", "debris and coma clouds"],
    "star_field_6d": ["stellar neighbourhood", "hypervelocity stars",
                      "galactic probe escapes"],
    "potential_sheet": ["gravity wells", "escape speed comparisons"],
    "reference_geometry": ["hill spheres", "roche lobes", "reference circles",
                           "synodic chord webs"],
    "body_vectors": ["spin poles", "velocity and subsolar markers"],
    "trajectory_bodies": ["news pegs", "probe trajectories", "visitor flybys"],
    "curve_cloud": ["orbit families", "data curves", "ring sets"],
    "fov_frame": ["telescope image features"],
    "cosmic_structure": ["cosmic zoom", "heliosphere", "local group", "cosmic web"],
    "scale_journey": ["size ladders", "mass ladders", "distance ladders"],
    "interior": ["interior cutaways", "ocean worlds"],
    "eclipse": ["eclipse tracks", "transit shadows"],
    "magnetosphere": ["solar storms", "aurora features"],
    # Rig v6 Phase 6 P6.1 actors. The earthset and planets-horizon
    # proofs declare the same blocks under scale_map.phase6; the
    # bake emits the same actor records either way.
    "limb_foreground": ["limb POV foregrounds", "surface horizon plates"],
    "horizon_landmark": ["sky-scale horizon plates", "engulfment reveals"],
    "orbit_event_trigger": ["resonance drum triggers", "phase-crossing events"],
    "moon_systems_stack": ["stacked moon systems with exact counts"],
}

# Shared engine modules: not per-film bespoke code. Everything else
# in sim_core/ counts against the bespoke budget (Rig v5 Phase 5).
SHARED_ENGINE = {
    "__init__", "bake", "catalogues", "composable_bake", "constants",
    "coverage", "curve_cloud", "eclipse", "frames", "integrators",
    "interior", "loop_solver", "magnetosphere", "mission_segments",
    "multiscale", "scale_journey", "scale_maps", "scene_package",
    "series_merge", "sky_dome", "spec_schema", "stellar_color",
    "tidal", "time_curves", "trajectory", "truth_keys", "variants",
    "cosmic_structures", "particles", "orientation", "shot_design",
    # Rig v6 Phase 2/4/6 shared engines: pinned truth, perturber,
    # and the Phase 6 declaration modules every proof film reads.
    # They are shared infrastructure, not per-film bespoke code.
    "phase2_truth", "pulsar_perturber",
    "capture", "ensemble", "geodesics", "horizon_landmark", "kerr",
    "limb_foreground", "pulsar_magnetosphere", "script_shapes",
    "tidal_disruption", "vector_field", "orbit_events", "moon_systems",
    "grade_guard", "synodic_chords", "galactic_probes",
}


def bespoke_modules(sim_core_dir) -> list[str]:
    """Per-film sim_core modules: files outside the shared engine."""
    from pathlib import Path

    return sorted(
        p.stem for p in Path(sim_core_dir).glob("*.py")
        if p.stem not in SHARED_ENGINE)
