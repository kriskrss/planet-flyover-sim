"""Rig v6 Phase 4 part A: pulsar perturber and escape truth.

Pure, testable core for the pulsar-flyby proof (film, HUD sparkline,
and Blender work are later parts). Three pieces:

- ATNF pin: ``data/atnf_pulsar_pinned.json`` fixes the catalogue
  version and count a card may quote, with the distance caveat. Most
  ATNF distances are dispersion-measure estimates through the YMW16
  electron model, not measurements; the loader fails closed if the
  caveat, version, or count goes missing, so a count or distance can
  never be printed bare.
- Declarative perturber: a neutron-star-mass body declared in the
  spec (``nbody_group.perturber``), integrated with the group, not
  drawn on a scripted path. The flyby is invented, so the declaration
  must carry ``hypothetical=True`` and a Card 1 line that says so.
  There is no way to declare a real approaching pulsar here.
- Escape truth: per tracked body, per frame, the osculating
  eccentricity and specific orbital energy relative to the primary
  (the Sun). Escape is specific energy >= 0, which is the same
  boundary as eccentricity >= 1; the eccentricity series is what the
  later sparkline draws, with the escape threshold line at e = 1.
  The live counter counts bodies unbound at that frame. The
  cumulative counter latches the first escape of each body and never
  decreases, so a body that is recaptured does not rewrite history.
  Both are computed from the integrated states, never authored.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim_core.constants import G_AU_YR_MSUN

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ATNF_PATH = DATA_DIR / "atnf_pulsar_pinned.json"

# Escape boundary for the eccentricity series / sparkline threshold.
ESCAPE_ECCENTRICITY_THRESHOLD = 1.0
# Neutron-star mass window for a declared pulsar perturber (Msun).
PULSAR_MASS_MIN_MSUN = 0.5
PULSAR_MASS_MAX_MSUN = 3.0

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_HYPOTHETICAL_RE = re.compile(r"\bhypothetical\b", re.IGNORECASE)


# ------------------------------------------------------------------ ATNF pin

def load_atnf_record(path: str | Path | None = None) -> dict:
    """Load and validate the pinned ATNF catalogue record.

    Validation is the definition-trap guard: a record without a
    version, a count, or the dispersion-measure distance caveat
    fails here, before any card can quote a bare number.
    """
    p = Path(path) if path is not None else ATNF_PATH
    with p.open(encoding="utf-8") as fh:
        data = json.load(fh)
    for key in ("catalogue", "version", "version_date", "pinned_date",
                "pulsar_count", "source_url", "citation", "pin_scope",
                "distance", "hypothetical_flyby"):
        if key not in data:
            raise ValueError(f"ATNF record missing {key!r}")
    if not _VERSION_RE.match(str(data["version"])):
        raise ValueError(
            f"ATNF record version {data['version']!r} is not a pinned "
            "x.y.z catalogue version")
    count = data["pulsar_count"]
    if not isinstance(count, int) or count <= 0:
        raise ValueError("ATNF record pulsar_count must be a positive int")
    if "not a dump" not in str(data["pin_scope"]):
        raise ValueError(
            "ATNF record pin_scope must state it is not a full table dump")
    distance = data["distance"] or {}
    caveat = str(distance.get("caveat", ""))
    for term in ("dispersion", "YMW16", "parallax", "model"):
        if term.lower() not in caveat.lower():
            raise ValueError(
                f"ATNF distance caveat must mention {term!r}: distances "
                "are model estimates, not measurements")
    if "YMW16" not in str(distance.get("default_method", "")):
        raise ValueError("ATNF distance default_method must name YMW16")
    flyby = data["hypothetical_flyby"] or {}
    if flyby.get("is_catalogue_object") is not False:
        raise ValueError(
            "ATNF hypothetical_flyby.is_catalogue_object must be false: "
            "the perturber trajectory is invented")
    if "hypothetical" not in str(flyby.get("note", "")).lower():
        raise ValueError("ATNF hypothetical_flyby note must say hypothetical")
    return data


def atnf_truth_summary(record: dict | None = None) -> dict[str, Any]:
    """Truth keys a proof film may claim against the ATNF pin."""
    rec = record if record is not None else load_atnf_record()
    return {
        "atnf_catalogue_version": str(rec["version"]),
        "atnf_catalogue_version_date": str(rec["version_date"]),
        "atnf_pulsar_count": int(rec["pulsar_count"]),
        "atnf_distance_caveat": str(rec["distance"]["caveat"]),
        "atnf_distance_default_method": str(
            rec["distance"]["default_method"]),
        "atnf_citation": str(rec["citation"]),
    }


# ------------------------------------------------------- perturber declaration

def validate_hypothetical_card1(card1_text: str) -> str:
    """Card 1 of a perturber proof must state the flyby is hypothetical."""
    text = str(card1_text or "").strip()
    if not text:
        raise ValueError("perturber card1_text must not be empty")
    if not _HYPOTHETICAL_RE.search(text):
        raise ValueError(
            "perturber card1_text must contain the word 'Hypothetical' "
            "(Rig v6 Phase 4: hypothetical stated on Card 1)")
    return text


def _vec3(name: str, value: Sequence[float]) -> tuple[float, float, float]:
    vals = tuple(float(v) for v in value)
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"perturber {name} must be 3 finite numbers")
    if math.sqrt(sum(v * v for v in vals)) <= 0.0:
        raise ValueError(f"perturber {name} must be non-zero")
    return vals  # type: ignore[return-value]


@dataclass(frozen=True)
class PerturberDeclaration:
    """One declarative pulsar perturber, heliocentric state at epoch.

    ``pos_au`` / ``vel_au_yr`` are relative to the primary (Sun).
    ``tracked_bodies`` names the bodies whose eccentricity series and
    escape state the bake records; the counter counts those bodies.
    """

    name: str
    mass_msun: float
    pos_au: tuple[float, float, float]
    vel_au_yr: tuple[float, float, float]
    card1_text: str
    tracked_bodies: tuple[str, ...]
    hypothetical: bool = True
    radius_units: float = 0.30
    color_hex: str = "#A8E6CF"

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("perturber name must not be empty")
        mass = float(self.mass_msun)
        if not (PULSAR_MASS_MIN_MSUN <= mass <= PULSAR_MASS_MAX_MSUN):
            raise ValueError(
                f"perturber mass_msun {mass:g} outside the neutron-star "
                f"window [{PULSAR_MASS_MIN_MSUN:g}, "
                f"{PULSAR_MASS_MAX_MSUN:g}] Msun")
        object.__setattr__(self, "mass_msun", mass)
        object.__setattr__(self, "pos_au", _vec3("pos_au", self.pos_au))
        object.__setattr__(
            self, "vel_au_yr", _vec3("vel_au_yr", self.vel_au_yr))
        if self.hypothetical is not True:
            raise ValueError(
                "perturber hypothetical must be true: the flyby "
                "trajectory is invented, not a catalogue pulsar "
                "approaching the Solar System")
        object.__setattr__(
            self, "card1_text", validate_hypothetical_card1(self.card1_text))
        tracked = tuple(str(b).strip() for b in self.tracked_bodies)
        if not tracked or any(not b for b in tracked):
            raise ValueError("perturber tracked_bodies must name 1+ bodies")
        lowered = [b.lower() for b in tracked]
        if len(set(lowered)) != len(lowered):
            raise ValueError("perturber tracked_bodies must be unique")
        if "sun" in lowered or str(self.name).strip().lower() in lowered:
            raise ValueError(
                "perturber tracked_bodies must not include the Sun or "
                "the perturber itself")
        object.__setattr__(self, "tracked_bodies", tracked)
        if not (math.isfinite(float(self.radius_units))
                and float(self.radius_units) > 0.0):
            raise ValueError("perturber radius_units must be positive")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "PerturberDeclaration":
        return cls(
            name=str(cfg.get("name", "Pulsar")),
            mass_msun=float(cfg["mass_msun"]),
            pos_au=tuple(cfg["pos_au"]),  # type: ignore[arg-type]
            vel_au_yr=tuple(cfg["vel_au_yr"]),  # type: ignore[arg-type]
            card1_text=str(cfg.get("card1_text", "")),
            tracked_bodies=tuple(cfg.get("tracked_bodies") or ()),
            hypothetical=bool(cfg.get("hypothetical", True)),
            radius_units=float(cfg.get("radius_units", 0.30)),
            color_hex=str(cfg.get("color_hex", "#A8E6CF")),
        )

    def state_relative_primary(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(self.pos_au, dtype=np.float64),
                np.asarray(self.vel_au_yr, dtype=np.float64))


# --------------------------------------------------------------- escape truth

def escape_truth(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: Sequence[float],
    names: Sequence[str],
    *,
    primary_index: int = 0,
    tracked_indices: Sequence[int] | None = None,
    G: float = G_AU_YR_MSUN,
) -> dict[str, Any]:
    """Eccentricity series and live escape counter from integrated states.

    ``pos`` / ``vel`` are (frames, bodies, 3) in AU and AU/yr, any
    inertial frame; states are taken relative to the primary body.
    Escape is specific orbital energy >= 0 relative to the primary,
    with mu = G * (m_primary + m_body). That boundary is e = 1.
    """
    pos_arr = np.asarray(pos, dtype=np.float64)
    vel_arr = np.asarray(vel, dtype=np.float64)
    mass_arr = np.asarray(masses, dtype=np.float64)
    name_list = [str(n) for n in names]
    if pos_arr.ndim != 3 or pos_arr.shape[2] != 3:
        raise ValueError("escape_truth pos must have shape (frames, bodies, 3)")
    if vel_arr.shape != pos_arr.shape:
        raise ValueError("escape_truth vel must match pos shape")
    n_frames, n_bodies, _ = pos_arr.shape
    if n_frames < 1 or len(name_list) != n_bodies or len(mass_arr) != n_bodies:
        raise ValueError("escape_truth names/masses must match body count")
    if not (np.all(np.isfinite(pos_arr)) and np.all(np.isfinite(vel_arr))):
        raise ValueError("escape_truth states must be finite")
    if not 0 <= int(primary_index) < n_bodies:
        raise ValueError("escape_truth primary_index out of range")
    if tracked_indices is None:
        tracked = [i for i in range(n_bodies) if i != int(primary_index)]
    else:
        tracked = [int(i) for i in tracked_indices]
    if not tracked:
        raise ValueError("escape_truth needs at least one tracked body")
    if len(set(tracked)) != len(tracked) or int(primary_index) in tracked:
        raise ValueError(
            "escape_truth tracked_indices must be unique and exclude "
            "the primary")
    if any(i < 0 or i >= n_bodies for i in tracked):
        raise ValueError("escape_truth tracked index out of range")
    if np.any(mass_arr <= 0.0) or not np.all(np.isfinite(mass_arr)):
        raise ValueError("escape_truth masses must be positive and finite")

    rel_pos = pos_arr[:, tracked, :] - pos_arr[:, [int(primary_index)], :]
    rel_vel = vel_arr[:, tracked, :] - vel_arr[:, [int(primary_index)], :]
    r = np.linalg.norm(rel_pos, axis=-1)                       # (F, T)
    if np.any(r <= 0.0):
        raise ValueError("escape_truth tracked body coincides with primary")
    mu = float(G) * (mass_arr[int(primary_index)] + mass_arr[tracked])
    speed2 = np.sum(rel_vel * rel_vel, axis=-1)
    specific_energy = 0.5 * speed2 - mu[None, :] / r
    # Eccentricity vector e = (v x h) / mu - r_hat, h = r x v.
    h_vec = np.cross(rel_pos, rel_vel)
    e_vec = (np.cross(rel_vel, h_vec) / mu[None, :, None]
             - rel_pos / r[:, :, None])
    eccentricity = np.linalg.norm(e_vec, axis=-1)

    escaped = specific_energy >= 0.0
    escape_count_live = np.sum(escaped, axis=1).astype(np.int64)
    ever = np.maximum.accumulate(escaped, axis=0)
    escape_count_cumulative = np.sum(ever, axis=1).astype(np.int64)
    tracked_names = [name_list[i] for i in tracked]
    first_escape_frame: dict[str, int] = {}
    for j, name in enumerate(tracked_names):
        hits = np.flatnonzero(escaped[:, j])
        first_escape_frame[name] = int(hits[0]) if hits.size else -1

    summary: dict[str, Any] = {
        "eccentricity_escape_threshold": ESCAPE_ECCENTRICITY_THRESHOLD,
        "tracked_bodies": list(tracked_names),
        "escape_count_live_initial": int(escape_count_live[0]),
        "escape_count_live_final": int(escape_count_live[-1]),
        "escape_count_live_max": int(escape_count_live.max()),
        "escape_count_cumulative_final": int(escape_count_cumulative[-1]),
        "escaped_final": [tracked_names[j] for j in range(len(tracked))
                          if escaped[-1, j]],
        "ever_escaped": [tracked_names[j] for j in range(len(tracked))
                         if ever[-1, j]],
        "first_escape_frame": dict(first_escape_frame),
        "eccentricity_initial": {
            tracked_names[j]: float(eccentricity[0, j])
            for j in range(len(tracked))},
        "eccentricity_final": {
            tracked_names[j]: float(eccentricity[-1, j])
            for j in range(len(tracked))},
        "eccentricity_max": {
            tracked_names[j]: float(eccentricity[:, j].max())
            for j in range(len(tracked))},
    }
    return {
        "tracked_names": tracked_names,
        "tracked_indices": list(tracked),
        "eccentricity": eccentricity,
        "specific_energy": specific_energy,
        "escaped": escaped,
        "escape_count_live": escape_count_live,
        "escape_count_cumulative": escape_count_cumulative,
        "first_escape_frame": first_escape_frame,
        "eccentricity_escape_threshold": ESCAPE_ECCENTRICITY_THRESHOLD,
        "summary": summary,
    }


def simulate_perturber(
    names: Sequence[str],
    masses: Sequence[float],
    pos: np.ndarray,
    vel: np.ndarray,
    perturber: PerturberDeclaration,
    t_yr: Sequence[float],
    *,
    primary_index: int = 0,
    method: str = "dop853",
    max_dt_yr: float = 1.0 / 365.25,
    rtol: float = 1e-12,
    atol: float = 1e-14,
) -> dict[str, Any]:
    """Small-N pure integration: declared perturber plus escape truth.

    ``pos`` / ``vel`` are (bodies, 3) initial states; the perturber
    state is relative to the primary and is appended as the last body.
    Tracked bodies are resolved by name from the declaration.
    """
    from sim_core.integrators import (
        integrate_adaptive_at_times,
        integrate_nbody_at_times,
    )

    name_list = [str(n) for n in names]
    if perturber.name.lower() in [n.lower() for n in name_list]:
        raise ValueError(
            f"perturber name {perturber.name!r} collides with a body")
    lower_to_idx = {n.lower(): i for i, n in enumerate(name_list)}
    tracked: list[int] = []
    for body in perturber.tracked_bodies:
        if body.lower() not in lower_to_idx:
            raise ValueError(
                f"perturber tracked body {body!r} not in {name_list}")
        tracked.append(lower_to_idx[body.lower()])
    pos0 = np.asarray(pos, dtype=np.float64)
    vel0 = np.asarray(vel, dtype=np.float64)
    mass_arr = np.asarray(masses, dtype=np.float64)
    if pos0.shape != (len(name_list), 3) or vel0.shape != pos0.shape:
        raise ValueError("simulate_perturber pos/vel must be (bodies, 3)")
    if len(mass_arr) != len(name_list):
        raise ValueError("simulate_perturber masses must match names")
    p_rel, v_rel = perturber.state_relative_primary()
    pos_all = np.vstack([pos0, pos0[int(primary_index)] + p_rel])
    vel_all = np.vstack([vel0, vel0[int(primary_index)] + v_rel])
    masses_all = np.append(mass_arr, perturber.mass_msun)
    names_all = name_list + [perturber.name]
    t_arr = np.asarray(t_yr, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size < 2 or np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("simulate_perturber t_yr must increase, 2+ samples")
    dt_grid = t_arr - t_arr[0]
    if method in ("ias15", "dop853"):
        sim = integrate_adaptive_at_times(
            pos_all, vel_all, masses_all, dt_grid, method=method,
            rtol=float(rtol), atol=float(atol))
    elif method in ("verlet", "yoshida4"):
        sim = integrate_nbody_at_times(
            pos_all, vel_all, masses_all, dt_grid,
            max_dt_yr=float(max_dt_yr), method=method)
    else:
        raise ValueError(f"unknown simulate_perturber method {method!r}")
    truth = escape_truth(
        sim["pos"], sim["vel"], masses_all, names_all,
        primary_index=int(primary_index), tracked_indices=tracked)
    return {
        "t_yr": t_arr,
        "names": names_all,
        "masses": masses_all,
        "pos": sim["pos"],
        "vel": sim["vel"],
        "max_energy_drift": float(sim["max_energy_drift"]),
        "max_angmom_drift": float(sim["max_angmom_drift"]),
        "escape": truth,
        "summary": truth["summary"],
    }
