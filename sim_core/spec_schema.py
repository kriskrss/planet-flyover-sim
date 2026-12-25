"""Pydantic v2 schema validation for per-film spec.yaml files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import (BaseModel, ConfigDict, Field, PrivateAttr,
                      field_validator, model_validator)

from sim_core.grade_guard import grade_occupancy_error
from sim_core.scale_maps import AVAILABLE_SCALE_MAPS
from sim_core.shot_design import ANGULAR_CAP_DEG_S, compile_shot as _compile_shot

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

# Rig v6 Phase 2 (proposal Phase 2 + D2/D6): the Milky Way band is
# opt-in with a hard peak-luma cap, star glare is awe films only, and
# black-hole jets / dust torus exist only on the pinned active
# objects. Dormant holes and Sgr A* never get cosmetic jets.
MILKY_WAY_BAND_PEAK_LUMA_MAX = 0.045
ACTIVE_JET_BLACK_HOLES = ("M87*", "TON 618")

# Rig v6 Phase 3 (hero worlds + DEM): every feature is opt-in and
# defaults to the pre-Phase-3 render. Authors declare a feature on
# its actor (interior / eclipse / magnetosphere) or in look; the
# FilmSpec validator syncs actor declarations into look, because
# look is the block the scene package carries to the runner (the
# bake's actor records are explicit and would drop new fields).
# dem_slope_gain 1.0 is neutral; any other value is display
# exaggeration and must be disclosed in SCRIPT.md (Gate A2 mirror
# in verify.verify_claims.check_phase3_look_guards).
DEM_SLOPE_GAIN_MAX = 4.0
PHASE3_BOOL_FEATURES = (
    "hero_world_texture",
    "solid_cutaway_walls",
    "aurora_ovals",
    "dipole_loops",
    "magnetopause_bow_edge",
    "solar_wind_streaks",
    "eclipse_umbra_track",
)
# Feature -> actor kind that draws it. hero_world_texture and
# dem_slope_gain also apply to ephemeris hero bodies, so they carry
# no kind requirement.
PHASE3_FEATURE_ACTOR_KINDS = {
    "solid_cutaway_walls": "interior",
    "aurora_ovals": "magnetosphere",
    "dipole_loops": "magnetosphere",
    "magnetopause_bow_edge": "magnetosphere",
    "solar_wind_streaks": "magnetosphere",
    "eclipse_umbra_track": "eclipse",
}
# Rig v6 Phase 4 (pulsar perturber + Geminids, part C declarations):
# a hypothetical encounter is declared, never implied. The word
# "hypothetical" must sit on Card 1 (Gate A2 guard in
# verify.verify_claims.check_hypothetical_card1_guard), the basis is
# stated in packaging, and the part A PulsarPerturberSpec on an
# nbody_group forces the packaging declaration at load. Earth night lights and
# pulsar beams are opt-in look declarations; beams are cited physics
# (D6), not decoration. A meteor_stream particle swarm carries the
# shower's published peak, rate, speed and radiant so the seasonal
# template (series/meteor_shower_season.yaml) reuses one shape for
# the Geminids, Perseids and Quadrantids.
HYPOTHETICAL_CARD1_WORD = "hypothetical"
PHASE4_BOOL_FEATURES = ("earth_night_lights", "pulsar_beams")
_MONTH_DAY_RE = re.compile(r"^(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$")


class MeteorStreamSpec(BaseModel):
    """Published meteor-shower declaration on a particle swarm.

    Dates are month-day (the shower recurs yearly; the film's
    calendar timeline pins the year). zhr is the IMO zenithal hourly
    rate at peak, entry_speed_km_s the IMO V-infinity, radiant the
    IMO peak radiant. citation names the calendar the numbers came
    from; an uncited shower does not load.
    """

    shower_name: str = Field(min_length=1)
    parent_body: str = Field(min_length=1)
    peak_month_day: str
    active_start_month_day: str
    active_end_month_day: str
    zhr: float = Field(gt=0.0)
    entry_speed_km_s: float = Field(gt=0.0)
    radiant_ra_deg: float = Field(ge=0.0, lt=360.0)
    radiant_dec_deg: float = Field(ge=-90.0, le=90.0)
    solar_longitude_deg: float | None = Field(default=None, ge=0.0, lt=360.0)
    citation: str = Field(min_length=1)

    @field_validator("peak_month_day", "active_start_month_day",
                     "active_end_month_day")
    @classmethod
    def check_month_day(cls, v: str) -> str:
        if not _MONTH_DAY_RE.match(str(v).strip()):
            raise ValueError(
                f"meteor stream dates are month-day 'MM-DD', got {v!r}")
        return str(v).strip()


# Rig v6 Phase 6 declarations (P6.1-P6.6). Every block below was
# previously dropped at load (look.phase6_*, scale_map.phase6, and
# the ensemble / capture / tidal_disruption / vector_field /
# sonification sub-blocks on actors and score), so the bake, the
# runner and Gate A2 could not see what the proof specs declared.
# They are typed here, extra keys fail loud, and FilmSpec runs the
# T6.1-T6.8 guards from the owning sim_core modules at load. The
# same declarations are mirrored raw in verify.verify_claims
# (check_phase6_guards) and re-checked from the scene package in
# blender_kit.scene_runner (_phase6_config), so a hand-edited spec
# or package cannot bypass them.
PHASE6_SCRIPT_SHAPES = (
    "scale_ambiguity_reveal",
    "existential_physics_question",
    "misconception_flip",
    "simultaneous_spin_race",
)
# Builder-fixed pulsar magnetosphere counts (morphology.
# build_pulsar_magnetosphere draws exactly these); a declaration
# naming other counts would silently not be what renders.
PHASE6_PULSAR_CLOSED_LOOPS = 12
PHASE6_PULSAR_OPEN_LINES = 16
PHASE6_FOREGROUND_CONTEXTS = (
    "planetary_ring", "asteroid_belt", "kuiper_belt",
    "meteor_stream", "tidal_stream", "debris_stream",
)


class _Phase6Decl(BaseModel):
    """Base for Phase 6 declaration blocks: no silent extra keys."""

    model_config = ConfigDict(extra="forbid")

    # Honest carrier state a spec may state while wiring lands.
    # Once wired these stay readable; they never gate rendering.
    wiring_status: str | None = None
    drawn_by_current_actor: bool | None = None


class CaptionEssaySpec(_Phase6Decl):
    """Two-block caption essay (D16, truth rule T6.7)."""

    established_physics: str = Field(min_length=1)
    theoretical_interpretation: str = Field(min_length=1)


class ScriptShapeSpec(_Phase6Decl):
    """One of the four Phase 6 script shapes (P6.2)."""

    script_shape: Literal[
        "scale_ambiguity_reveal",
        "existential_physics_question",
        "misconception_flip",
        "simultaneous_spin_race",
    ]
    layout_mode: str | None = None
    bodies: list[str] = Field(default_factory=list)
    clock_hours_per_sec: float | None = Field(default=None, gt=0.0)
    reference_grid: bool = False
    fill_frac: float | None = Field(default=None, gt=0.0, le=1.0)
    card1_text: str | None = None
    pullback_zoom: float | None = Field(default=None, gt=1.0)
    reveal_u: float | None = Field(default=None, gt=0.0, lt=1.0)
    flip_u: float | None = Field(default=None, gt=0.0, lt=1.0)
    contrast_frames: list[str] = Field(default_factory=list)
    source_note: str | None = None
    source_note_card_index: int | None = Field(default=None, ge=0, le=4)
    caption_essay: CaptionEssaySpec | None = None


class ReferenceGridCellSpec(_Phase6Decl):
    label: str = Field(min_length=1)
    value: str = Field(min_length=1)
    sub: str = ""


class ReferenceGridSpec(_Phase6Decl):
    """Companion reference grid declaration (D12)."""

    title: str = Field(min_length=1)
    footer: str = ""
    cells: list[ReferenceGridCellSpec] = Field(min_length=2)


class CalendarPegSpec(_Phase6Decl):
    name: str = Field(min_length=1)
    date: str = Field(min_length=1)
    basis: str = Field(min_length=1)


class LimbForegroundSpec(_Phase6Decl):
    """Displaced limb foreground patch (P6.1, T6.8 relief honesty)."""

    opening_mode: Literal[
        "limb_pov", "horizon_plate", "terminator_track"] = "limb_pov"
    dem_product: str | None = None
    albedo_pair: str | None = None
    claim_real_topography: bool = False
    centre_lat_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    centre_lon_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    sector_deg: float = Field(default=35.0, gt=0.0, le=120.0)
    grid_n: int = Field(default=160, ge=16, le=256)
    vertical_exaggeration: float = Field(default=1.0, gt=0.0)
    camera_altitude_km: float = Field(default=18.0, gt=0.0)
    scene_radius_units: float = Field(default=6.0, gt=0.0)
    body_radius_km: float | None = Field(default=None, gt=0.0)
    elev_start_deg: float = 3.5
    lift_u: float = Field(default=0.42, gt=0.0, lt=1.0)
    zoom_ratio: float = Field(default=4.6, gt=1.0)
    foreground_parallax: bool = False
    context: str | None = None
    near_clip_units: float | None = Field(default=None, gt=0.0)
    dof_fstop: float | None = Field(default=None, ge=1.0, le=16.0)

    @model_validator(mode="after")
    def _no_phantom_dem(self) -> LimbForegroundSpec:
        if self.dem_product is not None:
            raise ValueError(
                "limb_foreground.dem_product has no pinned DEM "
                "consumer; the patch is procedural and must not "
                "name a product it does not draw")
        return self


class HorizonLandmarkSpec(_Phase6Decl):
    """Horizon landmark plate + exact-angular discs (P6.1, T6.1)."""

    landmark: str = Field(min_length=1)
    centre_distance_km: float = Field(default=384400.0, gt=0.0)
    bodies: list[str] = Field(min_length=1)
    sun_engulfment_reveal: bool = False
    opening_mode: str = "horizon_plate"
    dwell_stops: list[float] = Field(default_factory=list)
    plate_distance_units: float = Field(default=30.0, gt=0.0)
    plate_width_units: float = Field(default=20.0, gt=0.0)
    disc_distance_units: float = Field(default=26.0, gt=0.0)
    source_note: str | None = None
    source_note_card_index: int | None = Field(default=None, ge=0, le=4)
    foreground_parallax: bool = False
    context: str | None = None
    near_clip_units: float | None = Field(default=None, gt=0.0)
    dof_fstop: float | None = Field(default=None, ge=1.0, le=16.0)

    @model_validator(mode="after")
    def _no_phantom_dwell(self) -> HorizonLandmarkSpec:
        if self.dwell_stops:
            raise ValueError(
                "horizon_landmark.dwell_stops has no camera "
                "consumer; disc windows are equal shares")
        if self.disc_distance_units >= self.plate_distance_units:
            raise ValueError(
                "horizon discs must sit in front of the plate "
                "(disc_distance_units < plate_distance_units); "
                "coplanar discs z-fight the plate")
        return self


class Phase6ScaleMapSpec(_Phase6Decl):
    """scale_map.phase6 carrier for the P6.1/P6.2 declarations."""

    limb_foreground: LimbForegroundSpec | None = None
    horizon_landmark: HorizonLandmarkSpec | None = None
    script_shape: ScriptShapeSpec | None = None
    reference_grid: ReferenceGridSpec | None = None
    foreground_parallax: bool = False
    context: str | None = None
    near_clip_units: float | None = Field(default=None, gt=0.0)
    dof_fstop: float | None = Field(default=None, ge=1.0, le=16.0)


class EnsembleSpec(_Phase6Decl):
    """Chaotic-encounter ensemble ledger declaration (P6.4, T6.4)."""

    ledger: str = Field(min_length=1)
    selected_seed: int
    pn_order: Literal["Newtonian", "1PN", "1PN + 2.5PN"] = "1PN"
    gw_25pn: bool = False


class CaptureSpec(_Phase6Decl):
    """Horizon capture sink + dual counters (P6.4, T6.5)."""

    capture_radius_rs: float = Field(gt=0.0)
    counter_keys: list[str] = Field(
        default_factory=lambda: ["swallowed_count", "survived_count"])
    period_source: str = Field(min_length=1)
    # Seeded ensemble parameters (sim_core.capture.
    # simulate_capture_ensemble); defaults are that function's.
    seed: int | None = None
    n: int | None = Field(default=None, ge=1)
    start_radius_rs: float = Field(default=45.0, gt=0.0)
    speed_min_c: float = Field(default=0.30, gt=0.0, lt=1.0)
    speed_max_c: float = Field(default=0.60, gt=0.0, lt=1.0)
    impact_param_max_rs: float = Field(default=9.0, gt=0.0)
    frames: int = Field(default=240, ge=2)
    duration: float = Field(default=220.0, gt=0.0)
    expected_final: dict[str, int] | None = None


class TidalDisruptionSpec(_Phase6Decl):
    """Roche-breach stream trigger + fallback (P6.4)."""

    donor_body: str = Field(min_length=1)
    bh_body: str = Field(min_length=1)
    roche_eta: float = Field(default=1.0, gt=0.0)
    donor_radius_km: float | None = Field(default=None, gt=0.0)
    donor_mass_msun: float | None = Field(default=None, gt=0.0)
    bh_mass_msun: float | None = Field(default=None, gt=0.0)
    tidal_radius_km: float | None = Field(default=None, gt=0.0)
    seed: int | None = None
    count: int | None = Field(default=None, ge=1)
    spawn_trigger: Literal["tidal_radius_crossing"] | None = None
    spawn_at: Literal["t_breach"] | None = None
    visible_before_breach: bool = False
    energy_spread: str | None = None
    bound_fraction: str | None = None
    # Donor centre-of-mass orbit about the hole at spawn.
    # near_parabolic: staged TDE donor scattered onto a parabolic
    # pass, spawn velocity set to escape speed at breach so the
    # frozen-in spread straddles zero energy. integrated: donor
    # velocity comes from the film integration as baked (the
    # three-body encounter), and the bound fraction is whatever
    # that energy gives. Undeclared keeps the baked velocity.
    donor_orbit: Literal["near_parabolic", "integrated"] | None = None
    fallback_exponent: float = -5.0 / 3.0
    fallback_applies_to: Literal["bound_debris_return_rate"] | None = None
    jet_class_citation: str | None = None


class VectorFieldSpec(_Phase6Decl):
    """PREM g(r) vector field + crossing planes (P6.5)."""

    shell_radii_re: list[float] = Field(
        default_factory=lambda: [1.0, 1.4, 1.9, 2.8])
    arrows_per_shell: int = Field(default=160, ge=1, le=2000)
    cutaway_radii_km: list[float] = Field(default_factory=list)
    crossing_planes: list[Literal["xy", "xz", "yz"]] = Field(
        default_factory=list)
    source_note: str = Field(min_length=1)


class SonificationSpec(_Phase6Decl):
    """Calibrated sonification stem declaration (P6.4).

    orbit_event_drum_pitch (sonification unit) needs exactly one
    orbit_event_trigger actor: its baked phase crossings are the
    drum timestamps and its tempo integral is the tone phase.
    FilmSpec enforces the pairing at load.
    """

    mode: Literal["orbital_true_pitch", "pulsar_doppler_gr",
                  "orbit_event_drum_pitch"]
    gain_db_below_score: float = Field(default=8.0, ge=-12.0, le=24.0)
    pitch_transpose_octaves: int = 0



_JET_NAME_ALIASES = {
    "m87*": "M87*",
    "m87": "M87*",
    "messier 87*": "M87*",
    "ton 618": "TON 618",
    "ton618": "TON 618",
}


def normalize_black_hole_name(name: str) -> str:
    """Canonical pinned name for a black hole, alias-resolved."""
    text = " ".join(str(name).strip().split())
    return _JET_NAME_ALIASES.get(text.lower(), text)


def check_active_jet_names(names: list[str], field: str) -> list[str]:
    """Normalized jet/dust-torus names, or ValueError naming the guard."""
    out: list[str] = []
    for name in names or []:
        canon = normalize_black_hole_name(name)
        if canon not in ACTIVE_JET_BLACK_HOLES:
            raise ValueError(
                f"look.{field} names {name!r}: jets and dust torus are "
                f"only allowed on the pinned active black holes "
                f"{list(ACTIVE_JET_BLACK_HOLES)} (Rig v6 D6); dormant "
                "black holes and Sgr A* get no jets")
        if canon not in out:
            out.append(canon)
    return out


class HookSpec(BaseModel):
    """Top-center hook lines and color."""

    lines: list[str] = Field(min_length=1, max_length=2)
    color: str = "#A8E6CF"

    @field_validator("lines")
    @classmethod
    def check_nonempty_lines(cls, v: list[str]) -> list[str]:
        cleaned = [line.strip() for line in v]
        if any(not line for line in cleaned):
            raise ValueError("hook.lines cannot contain empty lines")
        return cleaned

    @field_validator("color")
    @classmethod
    def check_hex_color(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class ClockKnot(BaseModel):
    """One knot in the Star Clock rate schedule."""

    t_sec: float = Field(ge=0.0)
    rate_yr_per_sec: float
    label: str = Field(min_length=1)


class EpochSpec(BaseModel):
    """Starting epoch and time-rate schedule."""

    start_yr: float = 0.0
    clock_schedule: list[ClockKnot] = Field(min_length=1)

    @model_validator(mode="after")
    def check_schedule_sorted(self) -> EpochSpec:
        if self.clock_schedule[0].t_sec > 0.0:
            raise ValueError("epoch.clock_schedule must start at t_sec = 0.0")
        for idx in range(len(self.clock_schedule) - 1):
            if self.clock_schedule[idx + 1].t_sec < self.clock_schedule[idx].t_sec:
                raise ValueError("epoch.clock_schedule t_sec must be sorted ascending")
        return self


class SunGalacticSpec(BaseModel):
    """Galactocentric solar orbital configuration."""

    r0_kpc: float = Field(default=8.178, gt=0.0)
    v_circ_kms: float = Field(default=232.0, gt=0.0)
    z_amp_pc: float = Field(default=68.0, ge=0.0)
    z_period_myr: float = Field(default=64.0, gt=0.0)


class CompactObjectSpec(BaseModel):
    """A compact object (black hole / neutron star) placed on the sheet."""

    name: str
    kind: Literal["black_hole", "neutron_star"] = "black_hole"
    mass_msun: float = Field(gt=0.0)
    center_xy: tuple[float, float] = (62.0, 0.0)
    test_orbits_rs: list[float] = Field(default_factory=lambda: [6.5, 4.2, 2.85])


class SheetSpec(BaseModel):
    """Gravity sheet display configuration (gravity_grid films only)."""

    palette: Literal["matte_grey", "observatory_dark", "neon"] = "matte_grey"
    grid_lines: bool = False
    contour_lines: bool = True
    marker_rungs: list[str] = Field(default_factory=list)

    @field_validator("marker_rungs", mode="before")
    @classmethod
    def split_marker_rungs(cls, v: Any) -> Any:
        # Shipped specs write marker_rungs as one comma-separated string
        # ("Moon, Earth, Jupiter"); accept that form as well as a YAML list.
        if isinstance(v, str):
            return [part.strip() for part in v.split(",") if part.strip()]
        return v
    grid_res: int = Field(default=384, ge=128, le=640)
    half_extent_units: float = Field(default=95.0, gt=20.0)
    mass_exponent: float = Field(default=0.30, gt=0.05, le=1.0)
    sun_well_weight: float = Field(default=5.0, gt=0.1)
    bh_throat_depth: float = Field(default=14.0, gt=2.0)


class LadderRungSpec(BaseModel):
    """One fixed rung of a gravity well ladder (the-well-ladder film).

    The rung never moves: x_units is its place along the row on the
    sheet. Two declaration styles are supported:

    - Played scale (the-well-ladder from Dec 3, 2026): radius_km is
      the body's true radius (for a black hole, its Schwarzschild
      radius) and kind marks black holes. The bake derives the
      display radius and the well depth from the declared mass and
      radius under one compressed mapping (a power map on radius, a
      log map on escape velocity squared; black holes land on the
      sheet's depth cap and grow by throat width), so the true values
      stay on the rung while the drawn sizes and depths are scaled
      for visibility. weight and radius stay unset; eps and r_cut
      are declared only for non-black-hole rungs (for a black hole
      the bake derives both from the display horizon radius).
    - Declared display values (the original ladder): weight, eps and
      r_cut are the declared display well values (centre depth is
      weight / eps); radius is the display body radius.

    mass_msun is the body's true mass, or None for a rung with no
    single mass. body_hex is the matte material colour for rungs with
    no texture in the kit. card_name / card_mass are the exact name
    card lines for the comp pass (card_name defaults to the rung
    name in capitals).
    """

    name: str = Field(min_length=1)
    mass_msun: float | None = Field(default=None, gt=0.0)
    x_units: float
    weight: float | None = Field(default=None, gt=0.0)
    eps: float | None = Field(default=None, gt=0.0)
    r_cut: float = Field(gt=0.0)
    radius: float | None = Field(default=None, gt=0.0)
    radius_km: float | None = Field(default=None, gt=0.0)
    kind: str = "body"
    body_hex: str | None = None
    card_name: str | None = None
    card_mass: str | None = None

    @field_validator("kind")
    @classmethod
    def check_kind(cls, v: str) -> str:
        if v not in ("body", "black_hole"):
            raise ValueError(f"Unknown ladder rung kind '{v}'")
        return v

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class KeplerOrbitSpec(BaseModel):
    """One body on a published Kepler orbit around a central mass.

    The elements are a published fit set (for S2: Gillessen et al.
    2017 and the GRAVITY collaboration; for Halley's Comet: the NASA
    JPL Small-Body Database). The bake propagates the body by solving
    Kepler's equation with the published period and semi-major axis,
    and takes speeds from the published central mass through the
    vis-viva equation.

    The optional fields declare the calendar-anchored variant used
    by the Halley film. orbits is the minimum span the bake must
    cover, in full orbits (two for S2, one for Halley).
    start_epoch_yr is the calendar year, as a decimal, of the
    apocenter the film opens on; when it is set, the bake writes
    calendar clock text and passage dates. reference_ring_au draws
    one faint reference circle at that distance from the focus.
    sun_at_focus draws the Sun at the focus in place of the empty
    focus marker. elements_source replaces the default S2 credit
    line in the bake summary.
    """

    name: str = Field(min_length=1)
    central_mass_msun: float = Field(gt=0.0)
    period_yr: float = Field(gt=0.0)
    semi_major_au: float = Field(gt=0.0)
    eccentricity: float = Field(ge=0.0, lt=1.0)
    orbits: float = Field(default=2.0, gt=0.0)
    start_epoch_yr: float | None = None
    reference_ring_au: float | None = Field(default=None, gt=0.0)
    sun_at_focus: bool = False
    elements_source: str | None = None


class HyperbolicVisitorSpec(BaseModel):
    """One interstellar visitor on a published hyperbolic orbit.

    The elements are a published JPL Small-Body Database heliocentric
    fit set. The bake propagates the visitor by solving the hyperbolic
    Kepler equation with the published eccentricity and perihelion
    distance around one solar mass, rotates the perifocal state into
    the ecliptic frame with the published node, inclination and
    argument of perihelion, and takes speeds from the vis-viva
    equation. window_au is the heliocentric distance at which the
    film's leg for this visitor starts and ends.
    """

    name: str = Field(min_length=1)
    year: int = Field(ge=1900, le=2100)
    eccentricity: float = Field(gt=1.0)
    perihelion_au: float = Field(gt=0.0)
    inclination_deg: float
    node_deg: float
    arg_peri_deg: float
    window_au: float = Field(default=7.0, gt=0.0)


class PoleStarSpec(BaseModel):
    """One named star fixed at published J2000 equatorial coordinates.

    The precession bake holds the star fixed and moves the north
    celestial pole past it. ra_deg and dec_deg are the published
    J2000 position, cited in the film SCRIPT.md.
    """

    name: str = Field(min_length=1)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)


class HvsStarSpec(BaseModel):
    """One hypervelocity star at its published present-day state.

    The fields are the star's measured present-day observables from
    its discovery paper (for S5-HVS1: Koposov et al. 2020, Table 1):
    Gaia position and proper motions, the survey heliocentric radial
    velocity, and the paper's published heliocentric distance. The
    hypervelocity bake converts them to a galactocentric state with
    astropy at the spec's r0_kpc and integrates that state in the
    repo Milky Way potential. distance_note names which of the
    paper's distance figures distance_kpc is, in plain words, and is
    recorded in the bake summary next to the values.
    """

    name: str = Field(min_length=1)
    ra_deg: float = Field(ge=0.0, lt=360.0)
    dec_deg: float = Field(ge=-90.0, le=90.0)
    pm_ra_cosdec_mas_yr: float
    pm_dec_mas_yr: float
    radial_velocity_kms: float
    distance_kpc: float = Field(gt=0.0)
    distance_note: str = Field(min_length=1)


class TransitSystemSpec(BaseModel):
    """One planet on a published circular orbit around a white dwarf.

    The values are the discovery paper's published set (for
    WD 1856+534: Vanderburg et al. 2020): the star's mass and
    radius, the planet's radius, and the orbit's period and
    semi-major axis. The bake propagates the orbit by solving
    Kepler's equation with the published period and semi-major
    axis, takes speeds from the published central mass through the
    vis-viva equation, and measures the transit geometry (disc
    coverage and crossing durations) from the propagated samples
    and the two cited radii. planet_radius_units is the planet's
    declared display radius in scene units; the bake derives the
    star's display radius from it through the true radius ratio,
    so the two discs keep their true size ratio on screen.
    elements_source replaces the credit line in the bake summary.
    """

    star_name: str = Field(min_length=1)
    planet_name: str = Field(min_length=1)
    central_mass_msun: float = Field(gt=0.0)
    period_days: float = Field(gt=0.0)
    semi_major_au: float = Field(gt=0.0)
    eccentricity: float = Field(default=0.0, ge=0.0, lt=1.0)
    star_radius_rsun: float = Field(gt=0.0)
    planet_radius_rearth: float = Field(gt=0.0)
    orbits: float = Field(default=6.0, gt=0.0)
    planet_radius_units: float = Field(default=0.60, gt=0.0)
    elements_source: str | None = None


class BlackHoleSwapSpec(BaseModel):
    """The midpoint central-body swap (black_hole_swap films only).

    swap_fraction is where in the simulated span the Sun is replaced
    by a black hole of exactly the same mass. The swap is a label and
    drawing change only: the bake integrates straight through it with
    the same mass array. stats_planets names the planets whose before
    and after orbit numbers the film reports in detail; the bake
    measures all eight regardless. jump_window_days is the window
    either side of the swap for the swap-jump test.
    """

    swap_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    stats_planets: list[str] = Field(
        default_factory=lambda: ["Earth", "Mars", "Jupiter"]
    )
    jump_window_days: int = Field(default=90, ge=10, le=365)


class SizeWeightBodySpec(BaseModel):
    """One body in a size-and-weight comparison (size_weight films).

    radius_km and mass_kg are the body's published values (NASA
    planetary and satellite fact sheets and JPL values, named in
    values_source on the parent block). x_units is the body's fixed
    place along the row in scene units. texture names a kit planet
    texture used as the body's surface (Mercury uses its own);
    body_hex is the matte colour for a body with no texture in the
    kit. reference marks the one body the width and mass ratios are
    taken against.
    """

    name: str = Field(min_length=1)
    radius_km: float = Field(gt=0.0)
    mass_kg: float = Field(gt=0.0)
    x_units: float
    texture: str | None = None
    body_hex: str | None = None
    reference: bool = False

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class SizeWeightSpec(BaseModel):
    """Worlds compared by size, mass and gravity well depth.

    The bake computes the mean density, surface gravity and escape
    speed of each body from its declared radius and mass. Well depth
    follows surface gravity under one stated mapping: the depth in
    scene units is depth_units_per_ms2 times the surface gravity in
    m/s^2. display_units_per_km sets every body's drawn radius from
    its true radius under one shared factor, so the bodies keep
    their true relative sizes. Each well is a funnel whose width
    follows its body (funnel_eps_factor times the drawn radius) and
    whose rim sits funnel_rim_units from the body's axis. The wells
    grow from flat between ramp_start_sec and ramp_end_sec while
    the bodies settle into them, each body resting with its lower
    pole at its funnel's lowest point.
    """

    bodies: list[SizeWeightBodySpec] = Field(min_length=2, max_length=4)
    well_measure: str = "surface_gravity"
    depth_units_per_ms2: float = Field(default=1.0, gt=0.0)
    display_units_per_km: float = Field(gt=0.0)
    funnel_eps_factor: float = Field(default=1.5, gt=0.0)
    funnel_rim_units: float = Field(default=4.0, gt=0.0)
    ramp_start_sec: float = Field(default=7.0, ge=0.0)
    ramp_end_sec: float = Field(default=13.0, gt=0.0)
    values_source: str | None = None

    @model_validator(mode="after")
    def check_size_weight(self) -> SizeWeightSpec:
        refs = [b for b in self.bodies if b.reference]
        if len(refs) != 1:
            raise ValueError("size_weight needs exactly one reference body")
        if self.ramp_end_sec <= self.ramp_start_sec:
            raise ValueError("size_weight ramp_end_sec must exceed ramp_start_sec")
        if self.well_measure != "surface_gravity":
            raise ValueError(
                f"Unsupported size_weight well_measure '{self.well_measure}'"
            )
        return self


class WellComparisonBodySpec(BaseModel):
    """One body in a well comparison (well_comparison films).

    radius_km and mass_kg are the body's published values (NASA
    planetary fact sheet, named in values_source on the parent
    block). x_units is the body's fixed place along the row in
    scene units. texture names a kit planet texture used as the
    body's surface; body_hex is the matte colour for a body with
    no texture in the kit. reference marks the one body the width
    and mass ratios are taken against. drawn_radius_units
    overrides the drawn radius for a body whose true relative
    size cannot fit the row (Sirius A is 187 Earth widths wide:
    it is drawn at 3.60 units, 1/47 of its true relative size,
    with the reduction stated in drawn_radius_note on the parent
    block and in the film's SCRIPT.md). emissive_strength is the
    emissive strength of a body_hex sphere in the Blender scene.
    """

    name: str = Field(min_length=1)
    radius_km: float = Field(gt=0.0)
    mass_kg: float = Field(gt=0.0)
    x_units: float
    texture: str | None = None
    body_hex: str | None = None
    reference: bool = False
    drawn_radius_units: float | None = Field(default=None, gt=0.0)
    emissive_strength: float = Field(default=2.0, gt=0.0)

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class WellComparisonStageSpec(BaseModel):
    """One evolutionary stage of a single body in a stages film.

    A stages film (WellComparisonSpec.stages) steps one body
    through its life on one sheet: the funnel shallows and
    plunges, the disc grows and shrinks, and an orbit ring
    widens, while the bake interpolates every drawn quantity
    between the stage holds with a smoothstep across the gaps.
    radius_km and mass_kg are the stage's published values.
    drawn_radius_units is the stage's drawn disc radius: the
    true relative sizes across stages cannot fit one sheet (the
    red giant is 256 Sun radii wide), so each stage declares
    its drawn size outright and the film's SCRIPT.md discloses
    it, the Sirius A precedent. ring_radius_units is the orbit
    ring's radius at this stage in scene units. clock_text is
    the stage name the HUD clock shows while the stage holds;
    card_title and card_notes head the table card the HUD shows
    during the stage's hold.
    """

    name: str = Field(min_length=1)
    radius_km: float = Field(gt=0.0)
    mass_kg: float = Field(gt=0.0)
    body_hex: str = Field(min_length=1)
    emissive_strength: float = Field(default=2.0, gt=0.0)
    drawn_radius_units: float = Field(gt=0.0)
    hold_start_sec: float = Field(ge=0.0)
    hold_end_sec: float = Field(gt=0.0)
    ring_radius_units: float = Field(gt=0.0)
    clock_text: str = Field(min_length=1)
    card_title: str = Field(min_length=1)
    card_notes: list[str] = Field(default_factory=list)

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class WellComparisonSpec(BaseModel):
    """Two or three worlds compared by gravity well depth and surface pull.

    The bake computes the mean density, surface gravity and escape
    speed of each body from its declared radius and mass. Well depth
    follows escape speed under the well ladder scale: the log map
    on surface potential in sim_core/rogue_well_math.py
    (ladder_depth), normalised on the Moon's escape speed (from
    moon_radius_km and moon_mass_kg), so the Moon lands at about
    0.5 units and a black hole at the 17-unit cap. display_units_per_km
    sets every body's drawn radius from its true radius under one
    shared factor, so the bodies keep their true relative sizes,
    unless a body declares drawn_radius_units (Sirius A). Each well
    is a funnel whose width follows its body
    (funnel_eps_factor times the drawn radius) and whose rim sits
    funnel_rim_units from the body's axis. The body rests with its
    lower pole at its funnel's lowest point. The tangent slope
    lines at each body's 1-bar surface draw in between
    slope_line_start_sec and slope_line_end_sec, each a straight
    segment of slope_half_len_units either side of the surface
    point, tangent to its funnel profile there. card_mid_rows and
    card_end_rows name the rows the HUD cards show, from
    mass_ratio, radius, escape_speed, surface_pull, slope,
    well_depth, width_ratio and density; the defaults are the
    Uranus film's rows. card_title, card_notes, end_title and
    end_notes override the card headings and footnotes; the
    defaults are the Uranus film's text.
    """

    bodies: list[WellComparisonBodySpec] = Field(min_length=1, max_length=3)
    # A stages film declares exactly one body (the morphing star)
    # and three stages: the bake interpolates the funnel, the disc
    # and the orbit ring between the stage holds, so one sheet
    # steps through the star's life. Without stages the film is
    # the familiar fixed comparison of two or three bodies.
    stages: list[WellComparisonStageSpec] | None = None
    orbit_ring_name: str | None = None
    orbit_ring_color: str | None = None
    well_measure: str = "ladder_depth"
    display_units_per_km: float = Field(gt=0.0)
    funnel_eps_factor: float = Field(default=1.5, gt=0.0)
    funnel_rim_units: float = Field(default=6.0, gt=0.0)
    slope_line_start_sec: float = Field(default=12.0, ge=0.0)
    slope_line_end_sec: float = Field(default=18.0, gt=0.0)
    slope_half_len_units: float = Field(default=2.5, gt=0.0)
    moon_radius_km: float = Field(default=1737.4, gt=0.0)
    moon_mass_kg: float = Field(default=7.342e22, gt=0.0)
    values_source: str | None = None
    card_title: str | None = None
    card_mid_rows: list[str] | None = None
    card_notes: list[str] | None = None
    end_title: str | None = None
    end_rows: list[str] | None = None
    end_notes: list[str] | None = None
    drawn_radius_note: str | None = None
    # Docked labels show the body's name plus its escape speed
    # and well depth by default. A film whose camera closes in
    # on a big disc sets this false: the disc pushes a wide
    # value label up into the table card (the Sirius B film's
    # plunge past Sirius A), while a name-only label sits clear
    # of the card in the right column. The numbers then live in
    # the table cards alone.
    label_values: bool = True

    @model_validator(mode="after")
    def check_well_comparison(self) -> WellComparisonSpec:
        refs = [b for b in self.bodies if b.reference]
        if len(refs) != 1:
            raise ValueError("well_comparison needs exactly one reference body")
        if self.stages is not None:
            if len(self.bodies) != 1:
                raise ValueError(
                    "well_comparison with stages needs exactly one body"
                )
            if len(self.stages) != 3:
                raise ValueError(
                    "well_comparison stages must list exactly three stages"
                )
            if self.orbit_ring_color is not None and not _HEX_COLOR_RE.match(
                self.orbit_ring_color
            ):
                raise ValueError(
                    f"Invalid hex color '{self.orbit_ring_color}'"
                )
            prev_end = 0.0
            for i, stage in enumerate(self.stages):
                if stage.hold_end_sec <= stage.hold_start_sec:
                    raise ValueError(
                        f"well_comparison stage '{stage.name}' hold_end_sec "
                        "must exceed hold_start_sec"
                    )
                if i == 0 and stage.hold_start_sec != 0.0:
                    raise ValueError(
                        "well_comparison first stage must hold from 0.0 s"
                    )
                if i > 0 and stage.hold_start_sec <= prev_end:
                    raise ValueError(
                        "well_comparison stage holds must not overlap and "
                        "must run in order"
                    )
                prev_end = stage.hold_end_sec
        elif len(self.bodies) < 2:
            raise ValueError(
                "well_comparison without stages needs at least two bodies"
            )
        if self.slope_line_end_sec <= self.slope_line_start_sec:
            raise ValueError(
                "well_comparison slope_line_end_sec must exceed slope_line_start_sec"
            )
        if self.well_measure != "ladder_depth":
            raise ValueError(
                f"Unsupported well_comparison well_measure '{self.well_measure}'"
            )
        allowed_rows = {
            "mass_ratio",
            "radius",
            "escape_speed",
            "surface_pull",
            "slope",
            "well_depth",
            "width_ratio",
            "density",
        }
        for rows in (self.card_mid_rows, self.end_rows):
            if rows is not None:
                for kind in rows:
                    if kind not in allowed_rows:
                        raise ValueError(
                            f"Unsupported well_comparison card row '{kind}'"
                        )
        return self


class BeltMemberSpec(BaseModel):
    """One named member of the belt in a belt_rollup film.

    radius_km and mass_kg are the member's published values, named
    in values_source on the parent block. x_units and y_units are
    the member's fixed place in the opening field. body_hex is the
    matte colour the member is drawn in (the texture kit holds no
    surface for these bodies). density_reference marks the one
    member whose computed mean density the rolled ball is built
    at (Ceres).
    """

    name: str = Field(min_length=1)
    radius_km: float = Field(gt=0.0)
    mass_kg: float = Field(gt=0.0)
    x_units: float
    y_units: float = 0.0
    z_units: float = 0.0
    body_hex: str | None = None
    density_reference: bool = False

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class BeltRollupSpec(BaseModel):
    """The whole asteroid belt rolled into one ball.

    The bake is a constants computation: from the declared belt
    total, the members' published radii and masses and the Moon's
    published radius and mass, it computes the belt's share of the
    Moon's mass, each member's share of the belt, the density
    reference member's mean density, and the radius of the whole
    belt rolled into one ball at that density. No time passes and
    nothing is integrated: the gather is staged over the declared
    windows (members and the seeded crowd of small rocks travel to
    the centre and shrink away; the ball grows as the cube root of
    the gathered share; the Moon slides in at the end). All bodies
    are drawn at true relative sizes under display_units_per_km.
    """

    belt_mass_kg: float = Field(gt=0.0)
    moon_radius_km: float = Field(gt=0.0)
    moon_mass_kg: float = Field(gt=0.0)
    members: list[BeltMemberSpec] = Field(min_length=3, max_length=6)
    display_units_per_km: float = Field(gt=0.0)
    ball_centre_x: float = -2.3
    moon_final_x: float = 3.6
    moon_start_x: float = 17.0
    gather_start_sec: float = Field(default=8.0, ge=0.0)
    gather_end_sec: float = Field(default=17.5, gt=0.0)
    growth_start_sec: float = Field(default=9.0, ge=0.0)
    growth_end_sec: float = Field(default=17.5, gt=0.0)
    moon_start_sec: float = Field(default=18.5, ge=0.0)
    moon_end_sec: float = Field(default=24.5, gt=0.0)
    rock_count: int = Field(default=150, ge=0, le=600)
    rock_seed: int = 14045
    values_source: str | None = None

    @model_validator(mode="after")
    def check_belt_rollup(self) -> BeltRollupSpec:
        refs = [m for m in self.members if m.density_reference]
        if len(refs) != 1:
            raise ValueError("belt_rollup needs exactly one density_reference member")
        for name, start, end in (
            ("gather", self.gather_start_sec, self.gather_end_sec),
            ("growth", self.growth_start_sec, self.growth_end_sec),
            ("moon", self.moon_start_sec, self.moon_end_sec),
        ):
            if end <= start:
                raise ValueError(f"belt_rollup {name}_end_sec must exceed {name}_start_sec")
        return self


class PhobosDecaySpec(BaseModel):
    """Phobos spiralling into Mars (phobos_decay films only).

    The declared values are the published ones named in
    values_source: Mars's radius, mass, mean density and rotation
    period; Phobos's mean radius, mass and mean density; Phobos's
    present orbit radius; and its measured inward drift. The bake
    carries the orbit with the standard tidal decay model,
    da/dt = -v0 (a/a0)^(-11/2), calibrated on the measured drift,
    and computes the rigid and fluid Roche limits from the two
    densities. display_units_per_km sets the drawn orbit scale
    (Mars and the orbit keep their true relative sizes under it);
    Phobos itself is drawn enlarged at phobos_radius_units, since
    at the orbit scale it would be a speck, and the enlargement is
    disclosed in SCRIPT.md. The drawn circling is slowed by
    drawn_period_start_sec (the drawn period at today's orbit)
    with the speed-up keeping the true period ratio. The breakup
    is staged over [breakup_start_sec, breakup_end_sec] with a
    seeded field of fragment_count pieces.
    """

    mars_radius_km: float = Field(gt=0.0)
    mars_mass_kg: float = Field(gt=0.0)
    mars_density_kg_m3: float = Field(gt=0.0)
    mars_rotation_period_hr: float = Field(gt=0.0)
    phobos_radius_km: float = Field(gt=0.0)
    phobos_mass_kg: float = Field(gt=0.0)
    phobos_density_kg_m3: float = Field(gt=0.0)
    orbit_radius_km: float = Field(gt=0.0)
    drift_m_per_century: float = Field(gt=0.0)
    display_units_per_km: float = Field(gt=0.0)
    phobos_radius_units: float = Field(default=0.16, gt=0.0)
    drawn_period_start_sec: float = Field(default=2.4, gt=0.0)
    breakup_start_sec: float = Field(default=24.0, ge=0.0)
    breakup_end_sec: float = Field(default=28.5, gt=0.0)
    fragment_count: int = Field(default=110, ge=0, le=600)
    fragment_seed: int = 15015
    values_source: str | None = None

    @model_validator(mode="after")
    def check_phobos_decay(self) -> PhobosDecaySpec:
        if self.breakup_end_sec <= self.breakup_start_sec:
            raise ValueError("phobos_decay breakup_end_sec must exceed breakup_start_sec")
        if self.orbit_radius_km <= self.mars_radius_km:
            raise ValueError("phobos_decay orbit_radius_km must exceed mars_radius_km")
        return self


class PlutoCharonSpec(BaseModel):
    """Pluto and Charon, a double world (pluto_charon films only).

    The declared values are the published ones named in
    values_source: Pluto's radius and mass, Charon's radius and
    mass, and the centre-to-centre separation. The bake splits
    the separation between the two bodies in the inverse mass
    ratio to place the barycenter, and takes the shared period
    from Kepler's third law on the total mass. One shared
    display_units_per_km factor draws both bodies, both circles
    and the separation at their true relative sizes; nothing is
    enlarged.
    """

    pluto_radius_km: float = Field(gt=0.0)
    pluto_mass_kg: float = Field(gt=0.0)
    charon_radius_km: float = Field(gt=0.0)
    charon_mass_kg: float = Field(gt=0.0)
    separation_km: float = Field(gt=0.0)
    display_units_per_km: float = Field(gt=0.0)
    values_source: str | None = None

    @model_validator(mode="after")
    def check_pluto_charon(self) -> PlutoCharonSpec:
        if self.separation_km <= self.pluto_radius_km + self.charon_radius_km:
            raise ValueError("pluto_charon separation_km must exceed the two radii summed")
        return self

class HillPlanetSpec(BaseModel):
    """One planet in a Hill sphere comparison (hill_spheres films).

    mass_kg and semi_major_au are the published values named in
    values_source on the parent block (NASA planetary fact sheets).
    The bake computes the planet's Hill radius from them and the
    declared Sun mass.
    """

    name: str = Field(min_length=1)
    mass_kg: float = Field(gt=0.0)
    semi_major_au: float = Field(gt=0.0)


class HillMoonSpec(BaseModel):
    """One small moon of the Pluto system (hill_spheres films).

    distance_km is the moon's published semi-major axis from the
    system barycenter (Showalter and Hamilton 2015). phase_deg is
    the fixed angle the frozen comparison draws it at.
    display_radius_units and body_hex are display values: the true
    moons are a few tens of kilometres wide and would not read at
    the system scale, so they are drawn enlarged, as SCRIPT.md
    discloses.
    """

    name: str = Field(min_length=1)
    distance_km: float = Field(gt=0.0)
    phase_deg: float
    display_radius_units: float = Field(gt=0.0)
    body_hex: str | None = None

    @field_validator("body_hex")
    @classmethod
    def check_body_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class HillSpheresSpec(BaseModel):
    """Hill spheres compared: Venus empty, Pluto full.

    The bake is a constants computation. From the declared Sun
    mass and each planet's published mass and mean distance it
    computes the four Hill radii, the stable-zone radius of each
    sphere (stable_fraction of the Hill radius, the drawn form of
    the prograde stability limit of about 0.49 Hill radii in
    Domingos, Winter and Yokoyama 2006), Earth's Moon's distance
    as a share of Earth's sphere, and each Pluto moon's distance
    as a share of Pluto's sphere. Pluto's sphere is computed from
    the mass of the whole Pluto system (pluto_mass_kg plus
    charon_mass_kg), because the moons circle the pair.

    Display: both spheres are drawn under one shared
    display_units_per_km, so their drawn radii keep the true
    ratio. Venus is drawn at venus_display_radius_units, enlarged
    against the sphere scale so it stays readable. The Pluto
    system's orbit rings are drawn under system_units_per_km and
    its bodies at declared display radii that keep the Pluto and
    Charon size ratio true. SCRIPT.md states the enlargements.
    """

    sun_mass_kg: float = Field(gt=0.0)
    au_km: float = Field(default=149597870.7, gt=0.0)
    stable_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    planets: list[HillPlanetSpec] = Field(min_length=2, max_length=6)
    moon_distance_km: float = Field(gt=0.0)
    pluto_mass_kg: float = Field(gt=0.0)
    charon_mass_kg: float = Field(gt=0.0)
    pluto_semi_major_au: float = Field(gt=0.0)
    pluto_charon_separation_km: float = Field(gt=0.0)
    pluto_radius_km: float = Field(gt=0.0)
    charon_radius_km: float = Field(gt=0.0)
    moons: list[HillMoonSpec] = Field(min_length=1, max_length=6)
    venus_radius_km: float = Field(gt=0.0)
    venus_x_units: float
    venus_display_radius_units: float = Field(gt=0.0)
    pluto_display_radius_units: float = Field(gt=0.0)
    charon_display_radius_units: float = Field(gt=0.0)
    charon_phase_deg: float = 35.0
    display_units_per_km: float = Field(gt=0.0)
    system_units_per_km: float = Field(gt=0.0)
    values_source: str | None = None

    @model_validator(mode="after")
    def check_hill_spheres(self) -> HillSpheresSpec:
        names = [p.name for p in self.planets]
        if len(set(names)) != len(names):
            raise ValueError("hill_spheres planet names must be unique")
        moon_names = [m.name for m in self.moons]
        if len(set(moon_names)) != len(moon_names):
            raise ValueError("hill_spheres moon names must be unique")
        if "Pluto" in names:
            raise ValueError(
                "hill_spheres planets must not list Pluto; its sphere "
                "comes from the Pluto system masses"
            )
        return self


class EightyJupitersSpec(BaseModel):
    """One planet and the smallest star (eighty_jupiters).

    The bake is a constants computation. Jupiter is declared in
    kilometres and kilograms (NASA Planetary Fact Sheet); the star
    EBLM J0555-57Ab is declared in Jupiter masses and Jupiter
    radii, as its discovery paper (von Boetticher et al. 2017)
    states them, and the bake converts through the declared
    Jupiter and Sun values. The hydrogen-burning limit is declared
    in solar masses (Chabrier et al. 2023) and converted to Jupiter
    masses by the bake. Both bodies are drawn at their true
    relative sizes under one shared factor set by Jupiter's drawn
    radius, so the drawn radius ratio is the true share.
    """

    jupiter_radius_km: float = Field(gt=0.0)
    jupiter_mass_kg: float = Field(gt=0.0)
    sun_mass_kg: float = Field(gt=0.0)
    star_name: str = Field(min_length=1)
    star_mass_mjup: float = Field(gt=0.0)
    star_radius_rjup: float = Field(gt=0.0)
    burning_limit_msun: float = Field(gt=0.0)
    jupiter_texture: str | None = "Jupiter"
    star_hex: str | None = "#E8562A"
    jupiter_x_units: float = -3.55
    star_x_units: float = 3.45
    jupiter_display_radius_units: float = Field(default=3.0, gt=0.0)
    values_source: str | None = None

    @field_validator("star_hex")
    @classmethod
    def check_star_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v

    @model_validator(mode="after")
    def check_eighty_jupiters(self) -> EightyJupitersSpec:
        if self.star_radius_rjup >= 1.0:
            raise ValueError(
                "eighty_jupiters star must be smaller than Jupiter "
                "(star_radius_rjup below 1)"
            )
        limit_mjup = (
            self.burning_limit_msun * self.sun_mass_kg / self.jupiter_mass_kg
        )
        if self.star_mass_mjup <= limit_mjup:
            raise ValueError(
                "eighty_jupiters star must sit above the declared "
                "hydrogen-burning limit"
            )
        if self.jupiter_x_units == self.star_x_units:
            raise ValueError("eighty_jupiters body places must differ")
        return self


class RogueWellSpec(BaseModel):
    """One rogue planet, its well, and the star it does not orbit (rogue_well).

    The bake is a constants computation. The rogue planet is
    declared in Jupiter masses and Jupiter radii, as its
    discovery paper states them (PSO J318.5-22: Liu et al. 2013),
    and Jupiter and the Sun are declared in kilometres and
    kilograms (NASA Planetary and Sun Fact Sheets); the bake
    converts through the declared Jupiter values. Well depths
    follow the well ladder scale, the gravity sheet line's
    declared depth measure: a log map on surface potential
    (escape speed squared), normalised on the Moon rung of
    the-well-ladder (declared here as ladder_moon_mass_msun and
    ladder_moon_radius_km, the ladder film's own rung values),
    with a black hole on the 17-unit cap. The contrast places the
    same planet at orbit_distance_au from the Sun: the bake
    computes the sheet sink there (the ladder depth of the local
    escape speed) and the slope there (the Sun's gravitational
    acceleration at that distance). Funnel widths (the eps and
    r_cut fields) are declared display choices, as on the ladder
    rungs: they set each funnel's width and mouth, never its
    depth. Body sizes follow the ladder's power map on true
    radius, so the drawn Sun and planet keep the ladder's sizes.
    """

    planet_name: str = Field(min_length=1)
    planet_mass_mjup: float = Field(gt=0.0)
    planet_radius_rjup: float = Field(gt=0.0)
    jupiter_radius_km: float = Field(gt=0.0)
    jupiter_mass_kg: float = Field(gt=0.0)
    sun_radius_km: float = Field(gt=0.0)
    sun_mass_kg: float = Field(gt=0.0)
    ladder_moon_mass_msun: float = Field(gt=0.0)
    ladder_moon_radius_km: float = Field(gt=0.0)
    orbit_distance_au: float = Field(default=1.0, gt=0.0)
    au_km: float = Field(default=149597870.7, gt=0.0)
    planet_hex: str | None = "#8A3B26"
    sun_hex: str | None = "#FFD9A0"
    sun_x_units: float = -13.0
    planet_x_units: float = 5.0
    rogue_centre_x_units: float = 66.0
    sun_funnel_eps: float = Field(default=3.0, gt=0.0)
    sun_funnel_r_cut: float = Field(default=30.0, gt=0.0)
    planet_funnel_eps: float = Field(default=1.15, gt=0.0)
    planet_funnel_r_cut: float = Field(default=5.6, gt=0.0)
    bound_sheet_cx: float = -14.0
    bound_sheet_sx: float = Field(default=64.0, gt=0.0)
    bound_sheet_sy: float = Field(default=30.0, gt=0.0)
    rogue_sheet_sx: float = Field(default=52.0, gt=0.0)
    rogue_sheet_sy: float = Field(default=30.0, gt=0.0)
    values_source: str | None = None

    @field_validator("planet_hex", "sun_hex")
    @classmethod
    def check_hex(cls, v: str | None) -> str | None:
        if v is not None and not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v

    @model_validator(mode="after")
    def check_rogue_well(self) -> RogueWellSpec:
        # The example body must be a planet, not a star: its mass
        # stays under the hydrogen-burning limit of 0.075 solar
        # masses, converted through the declared Sun and Jupiter
        # masses (the eighty_jupiters check, same limit).
        limit_mjup = 0.075 * self.sun_mass_kg / self.jupiter_mass_kg
        if self.planet_mass_mjup >= limit_mjup:
            raise ValueError(
                "rogue_well planet must sit below the hydrogen-burning "
                "limit (0.075 solar masses in Jupiter masses)"
            )
        if self.sun_x_units == self.planet_x_units:
            raise ValueError("rogue_well bound view places must differ")
        bound_right = self.bound_sheet_cx + self.bound_sheet_sx / 2.0
        rogue_left = self.rogue_centre_x_units - self.rogue_sheet_sx / 2.0
        if rogue_left <= bound_right:
            raise ValueError(
                "rogue_well sheets overlap: the rogue sheet must sit "
                "clear of the bound sheet"
            )
        return self


class HorizonCrossingSpec(BaseModel):

    """Two black holes, one star: shred or swallow (horizon_crossing).

    The bake is a constants computation. From the two published
    black hole masses and the one stated Sun-like star it computes
    each hole's Schwarzschild radius (2 G M / c^2) and the star's
    tidal disruption radius at each hole (R_star (M / m)^(1/3)),
    and the ratio of the two radii, which decides the outcome:
    outside 1 the star breaks in the open, inside 1 it crosses
    whole. The encounters are staged drawings of those computed
    outcomes, not integrations: each star falls on a declared
    staged path, stretches by the tide's 1 / r^3 scaling, and at
    Sagittarius A* gives way to a seeded field of stream pieces.
    Each encounter is drawn at its own declared scale (one drawn
    horizon radius per hole), because the true horizons differ by
    a factor of about 1,566 and no shared scale keeps both
    readable; SCRIPT.md states both scales and the star's
    enlargement at each.
    """

    sagra_mass_msun: float = Field(gt=0.0)
    m87_mass_msun: float = Field(gt=0.0)
    star_mass_msun: float = Field(default=1.0, gt=0.0)
    star_radius_km: float = Field(gt=0.0)
    sun_mass_kg: float = Field(gt=0.0)
    sgra_centre_x_units: float = -16.0
    m87_centre_x_units: float = 16.0
    sgra_rs_units: float = Field(default=0.55, gt=0.0)
    m87_rs_units: float = Field(default=3.2, gt=0.0)
    star_display_radius_units: float = Field(default=0.30, gt=0.0)
    enc1_disruption_sec: float = Field(default=8.0, gt=0.0)
    enc1_freeze_sec: float = Field(default=14.0, gt=0.0)
    enc2_start_sec: float = Field(default=15.5, gt=0.0)
    enc2_crossing_sec: float = Field(default=24.0, gt=0.0)
    fragment_count: int = Field(default=90, ge=0, le=600)
    fragment_seed: int = 18018
    values_source: str | None = None

    @model_validator(mode="after")
    def check_horizon_crossing(self) -> HorizonCrossingSpec:
        if not (
            self.enc1_disruption_sec
            < self.enc1_freeze_sec
            < self.enc2_start_sec
            < self.enc2_crossing_sec
        ):
            raise ValueError(
                "horizon_crossing times must run disruption < freeze "
                "< encounter 2 start < encounter 2 crossing"
            )
        if self.sgra_centre_x_units == self.m87_centre_x_units:
            raise ValueError("horizon_crossing centres must differ")
        return self


class SeasonsSpec(BaseModel):
    """One body's true ephemeris year, split at the equinoxes and solstices (seasons).

    The bake samples the body's heliocentric state directly from the
    NASA JPL DE421 ephemeris, finds the five season boundaries of the
    declared year (the opening March equinox, the two solstices and
    the September equinox between them, and the closing March
    equinox) as crossings of the Sun's apparent ecliptic longitude,
    and measures each season's length from those crossings. start_jd
    is the Julian date of the opening March equinox, precomputed from
    DE421; the bake re-derives it and refuses a spec whose clock does
    not land on it. The drawn orbit keeps the true direction of every
    sample and draws the radius on an ellipse of the same semi-major
    axis with the eccentricity multiplied by
    eccentricity_exaggeration, so the year reads at phone size; every
    printed number is the true DE421 value. The two display radii are
    set for visibility and disclosed in SCRIPT.md.
    """

    body: str = Field(default="Earth", min_length=1)
    start_jd: float = Field(gt=0.0)
    eccentricity_exaggeration: float = Field(default=5.0, gt=1.0)
    sun_radius_units: float = Field(default=2.4, gt=0.0)
    body_radius_units: float = Field(default=0.85, gt=0.0)


class VenusDaysSpec(BaseModel):
    """One full retrograde spin of Venus on its true ephemeris orbit (venus_days).

    The bake samples Venus's heliocentric state directly from the
    NASA JPL DE421 ephemeris and its orientation from the IAU 2018
    rotation elements, over one star-to-star spin from a solar noon.
    start_jd is the Julian date of that opening solar noon,
    precomputed from DE421 plus the IAU prime-meridian rate; the bake
    re-derives it and refuses a spec whose clock does not land on it.
    The bake measures the three day lengths of the run: the solar
    day (noon to noon), the orbital period, and the sidereal spin.
    The drawn orbit keeps the true direction of every sample and
    draws the radius on an ellipse of the same semi-major axis with
    the eccentricity multiplied by eccentricity_exaggeration, so the
    orbit reads at phone size; every printed number is the true
    DE421/IAU value. The two display radii and the arrow length are
    set for visibility and disclosed in SCRIPT.md.
    """

    body: str = Field(default="Venus", min_length=1)
    start_jd: float = Field(gt=0.0)
    eccentricity_exaggeration: float = Field(default=5.0, gt=1.0)
    sun_radius_units: float = Field(default=2.4, gt=0.0)
    body_radius_units: float = Field(default=1.0, gt=0.0)
    arrow_length_units: float = Field(default=4.0, gt=0.0)


class UranusDaylightSpec(BaseModel):
    """One full orbit of Uranus from equinox to equinox, on its true
    ephemeris path (uranus_daylight).

    The bake samples Uranus's heliocentric state directly from the
    NASA JPL DE421 ephemeris and its orientation from the IAU 2018
    rotation elements, over one equinox-to-equinox orbit from a
    subsolar-latitude crossing of zero. start_jd is the Julian date
    of that opening equinox, precomputed from DE421 plus the IAU
    pole; the bake re-derives it and refuses a spec whose clock does
    not land on it. The bake measures the orbital period, the two
    solstices and the middle equinox, the maximum subsolar latitude
    and each pole's daylight span. The drawn orbit keeps the true
    direction of every sample and draws the radius on an ellipse of
    the same semi-major axis with the eccentricity multiplied by
    eccentricity_exaggeration, so the orbit reads at phone size; every
    printed number is the true DE421/IAU value. The two display radii
    and the axis-arrow length are set for visibility and disclosed in
    SCRIPT.md.
    """

    body: str = Field(default="Uranus", min_length=1)
    start_jd: float = Field(gt=0.0)
    eccentricity_exaggeration: float = Field(default=5.0, gt=1.0)
    sun_radius_units: float = Field(default=3.5, gt=0.0)
    body_radius_units: float = Field(default=1.5, gt=0.0)
    axis_length_units: float = Field(default=8.0, gt=0.0)


class KamoOalewaSpec(BaseModel):
    """Kamo'oalewa quasi-satellite film: Sun-Earth-asteroid N-body
    motion from JPL SBDB elements, with a smooth blend from the
    Sun-centred frame to Earth's co-rotating frame."""

    model_config = ConfigDict(extra="forbid")

    template: Literal["kamo_oalewa"] = "kamo_oalewa"
    asteroid: str = "Kamo'oalewa"
    # Per-asteroid overrides for other quasi-satellites (2025 PN7);
    # None keeps the Kamo'oalewa SBDB values baked into the module.
    asteroid_full: str | None = None
    elements: dict[str, float] | None = None
    published_period_days: float | None = None
    published_eccentricity: float | None = None
    min_hill_clearance: float = 5.0
    period_tolerance_rel: float = 0.002
    max_rel_dist_au: float = 0.35
    orbit_credit: str | None = None
    card_intro_notes: list[str] | None = None
    card_frame_notes: list[str] | None = None
    card_end_notes: list[str] | None = None
    start_jd: float = 2460400.5
    eccentricity_exaggeration: float = 1.0
    hill_exaggeration: float = 5.0
    earth_radius_units: float = 1.0
    sun_radius_units: float = 2.4
    asteroid_radius_units: float = 0.5
    hill_ring_width_units: float = 0.28
    hill_ring_opacity: float = 0.8
    trail_taper_units: float = 0.28
    # Capture variant (2024 PT5): a temporarily captured flyby whose
    # geocentric energy goes negative for a published number of days
    # without one revolution. "quasi" keeps the quasi-satellite loop
    # checks; "capture" swaps them for the energy-episode checks.
    variant: str = "quasi"
    epoch_jd: float | None = None
    state_pos_au: list[float] | None = None
    state_vel_au_day: list[float] | None = None
    published_capture_days: float | None = None
    capture_tolerance_days: float = 2.0
    earth_trail_radius_units: float | None = None
    asteroid_trail_radius_units: float | None = None
    ellipse_ring_radius_units: float | None = None
    card_bound_notes: list[str] | None = None
    card_released_notes: list[str] | None = None


class RefCircleSpec(BaseModel):
    """One dashed reference circle around the host star (hd20782b).

    The circle marks the orbit distance of a Solar System planet,
    drawn centred on the star at radius_au so the diving planet's
    distance reads against distances the viewer already knows.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    radius_au: float = Field(gt=0.0)


class Hd20782bSpec(BaseModel):
    """HD 20782 b film: two full orbits of the most eccentric planet
    known, propagated exactly on its published Kepler orbit.

    The bake propagates the planet with the repo Kepler solver on
    the Kane et al. (2016) elements (semi-major axis 1.3804 AU,
    eccentricity 0.956, the Phase 3 A2 acceptance orbit) with the
    NASA Exoplanet Archive composite period (597.0643 days); the
    host mass follows from Kepler's third law applied to those two
    numbers. The bake measures the period from pericenter passages,
    the apsides, the apsidal speed ratio and the inverse-square
    flux ratio, and checks them against the published orbit. The
    drawn orbit is the true ellipse at the spec's linear scale
    (eccentricity exaggeration 1.0: the stretch is the fact). The
    two display radii are set for visibility and disclosed in
    SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["hd20782b"] = "hd20782b"
    planet: str = "HD 20782 b"
    star: str = "HD 20782"
    semi_major_au: float = 1.3804
    eccentricity: float = 0.956
    period_days: float = 597.0643
    sun_radius_units: float = Field(default=0.7, gt=0.0)
    planet_radius_units: float = Field(default=0.45, gt=0.0)
    ref_circles: list[RefCircleSpec] = Field(
        default_factory=lambda: [
            RefCircleSpec(name="Mercury", radius_au=0.39),
            RefCircleSpec(name="Earth", radius_au=1.00),
            RefCircleSpec(name="Mars", radius_au=1.52),
        ]
    )



class MarsFlybySpec(BaseModel):
    """3I/ATLAS over Mars film: the third known interstellar object's
    2025 passage through the inner Solar System.

    The bake integrates the Sun, Mars, Earth and the comet as a
    four-body system with the IAS15 integrator across 122 days
    centred on perihelion. Mars and Earth start from their DE421
    states at the window start; the comet starts from its JPL
    Small-Body Database orbit 55 elements (eccentricity 6.12347,
    perihelion 1.35200 AU, perihelion time JD 2460977.9418), held
    in this spec as the film's declared inputs. The bake measures
    the closest approaches to Mars and to Earth, the perihelion and
    the peak speed from the integrated states, and checks them
    against the published encounter values. The display radii are
    set for visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["mars_flyby"] = "mars_flyby"
    comet: str = "3I/ATLAS"
    eccentricity: float = 6.123467394525528
    perihelion_au: float = 1.351998619400212
    semi_major_au: float = -0.2638835217034532
    inclination_deg: float = 175.2403121571192
    node_deg: float = 323.0251782090054
    arg_peri_deg: float = 128.7969426041922
    perihelion_jd: float = 2460977.941795880909
    window_half_days: float = 61.0
    sun_radius_units: float = Field(default=1.5, gt=0.0)
    mars_radius_units: float = Field(default=0.85, gt=0.0)
    earth_radius_units: float = Field(default=0.8, gt=0.0)
    comet_radius_units: float = Field(default=0.55, gt=0.0)


class ClipperDetourSpec(BaseModel):
    """Europa Clipper detour film: the 2.9-billion-km Mars-Earth
    gravity assist route to Jupiter, drawn as three Lambert legs
    through the published waypoints.

    The bake solves one heliocentric Lambert transfer ellipse per
    leg from the DE421 planet positions at the waypoint dates:
    launch 14 Oct 2024, Mars assist 1 Mar 2025, Earth assist
    3 Dec 2026, Jupiter arrival 1 Apr 2030 (standing in for the
    published April 2030). The assist altitudes are published
    facts carried in the cards, not derived from the heliocentric
    legs. The display radii are set for visibility and disclosed
    in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["clipper_detour"] = "clipper_detour"
    launch_utc: str = "2024-10-14 16:06:00"
    mars_assist_utc: str = "2025-03-01 12:00:00"
    earth_assist_utc: str = "2026-12-03 20:14:00"
    arrival_utc: str = "2030-04-01 00:00:00"
    mars_assist_altitude_km: float = 884.0
    earth_assist_altitude_km: float = 3228.0
    europa_flybys: int = 49
    europa_closest_km: float = 25.0
    sun_radius_units: float = Field(default=1.5, gt=0.0)
    earth_radius_units: float = Field(default=0.55, gt=0.0)
    mars_radius_units: float = Field(default=0.5, gt=0.0)
    jupiter_radius_units: float = Field(default=1.0, gt=0.0)
    clipper_radius_units: float = Field(default=0.35, gt=0.0)

class ApophisFlybySpec(BaseModel):
    """Apophis 2029 film: the 340-metre asteroid's 13 April 2029
    pass inside the geostationary ring.

    The bake integrates the Sun, Venus, Earth, the Moon, Mars,
    Jupiter, Saturn and 99942 Apophis as an eight-body system with
    the IAS15 integrator from the JPL Small-Body Database solution
    220 epoch (JD 2461200.5, 9 June 2026) to the end of a 12-hour
    window centred on the closest approach (13 April 2029 21:45
    UT). The planets and the Moon start from their DE421 states
    at the epoch; Apophis starts from the solution 220 elements
    at full precision (eccentricity 0.19114923, semi-major axis
    0.92235922 AU, perihelion time JD 2461042.9192), held in this
    spec as the film's declared inputs. The Moon's pull is not
    optional: without it the integrated pass misses Earth by
    about 690,000 km; with it the bake measures the closest
    approach at about 38,300 km from Earth's centre, 21:45 UT,
    against the published 38,015 km. The display radii are set
    for visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["apophis_flyby"] = "apophis_flyby"
    asteroid: str = "99942 Apophis"
    epoch_jd: float = 2461200.5
    eccentricity: float = 0.19114923
    semi_major_au: float = 0.92235922
    inclination_deg: float = 3.34099688
    node_deg: float = 203.89365142408
    arg_peri_deg: float = 126.67957068958
    perihelion_jd: float = 2461042.9192
    period_days: float = 323.5553
    closest_jd: float = 2462240.4062962963
    window_half_days: float = 0.25
    earth_radius_units: float = Field(default=8.0, gt=0.0)
    asteroid_radius_units: float = Field(default=1.2, gt=0.0)


class Yr4MoonFlybySpec(BaseModel):
    """2024 YR4 film: the 60-metre asteroid's 22 December 2032
    pass 21,200 km above the Moon's surface.

    The bake integrates the Sun, Venus, Earth, the Moon, Mars,
    Jupiter, Saturn and 2024 YR4 as an eight-body system with
    the IAS15 integrator from the JPL Horizons solution 80
    osculating elements at JD 2463392.5 (9 June 2032), six
    months before the encounter, to the end of a 6-hour window
    centred on the closest approach to the Moon (22 December
    2032 14:57 TDB). The integration starts six months out
    rather than at the solution epoch because the osculating
    elements drift over a 6.5-year propagation without the
    full perturber set and the Yarkovsky model: starting from
    the 2026 elements lands the measured pass 892 km outside
    the published value, while the June 2032 elements land it
    272 km out, inside the 600 km gate. The planets and the
    Moon start from their DE421 states at the epoch; 2024 YR4
    starts from the solution 80 osculating elements at full
    precision (eccentricity 0.6557585859799513, semi-major axis
    2.524792975979859 AU, perihelion time JD
    2463557.617498240434), held in this spec as the film's
    declared inputs. The bake measures the closest approach at
    about 23,209 km from the Moon's centre, 21,472 km above the
    surface, against the published 22,938 km (JPL SBDB close
    approach data, orbit 80). The display radii are set for
    visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["yr4_moon_flyby"] = "yr4_moon_flyby"
    asteroid: str = "2024 YR4"
    epoch_jd: float = 2463392.5
    eccentricity: float = 0.6557585859799513
    semi_major_au: float = 2.524792975979859
    inclination_deg: float = 3.428730507316317
    node_deg: float = 270.7869941168742
    arg_peri_deg: float = 134.9726530642196
    perihelion_jd: float = 2463557.617498240434
    period_days: float = 1465.3355528318436
    closest_jd: float = 2463589.123218060
    window_half_days: float = 0.125
    moon_radius_units: float = Field(default=5.0, gt=0.0)
    asteroid_radius_units: float = Field(default=1.2, gt=0.0)


class IoEruptionsSpec(BaseModel):
    """Io's Synchronised Eruptions film: Juno/JIRAM power timeline, 26-27 Dec 2024.

    The bake draws the power timeline of the five hot spots that
    erupted together (Mura et al., JGR Planets 2026, DOI
    10.1029/2025JE009047): the main feature rose from the old
    Pfd454 level of 34 GW to 140-260 TW (table value 200 TW), and
    P139, PV18, feature B and Illyrikon A rose with it. The film
    clock runs from the onset, about one day before the pass, through
    the 73-minute JIRAM window. The rise between the two measured
    states is a normalised smooth ramp, disclosed in SCRIPT.md. The
    display is a log-power chart; marker sizes are set for
    visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["io_eruptions"] = "io_eruptions"
    onset_jd: float = 2460670.529861111
    window_start_jd: float = 2460671.529861111
    window_end_jd: float = 2460671.5805555554
    main_base_tw: float = 0.034
    main_tw: float = 200.0
    main_tw_lo: float = 140.0
    main_tw_hi: float = 260.0
    surt_tw: float = 80.0
    p139_pre_tw: float = 0.08
    p139_tw: float = 1.40
    pv18_pre_tw: float = 0.09
    pv18_tw: float = 1.0
    feature_b_pre_tw: float = 0.001
    feature_b_tw: float = 1.7
    illyrikon_pre_tw: float = 0.0015
    illyrikon_tw: float = 0.05
    rise_centre: float = 0.5
    rise_width: float = 0.12
    marker_radius_units: float = Field(default=0.35, gt=0.0)
    curve_radius_units: float = Field(default=0.09, gt=0.0)


class EnceladusPhosphateSpec(BaseModel):
    """Enceladus's Ocean phosphate film: Cassini CDA grain-count survey.

    The bake counts through the 345 salt-rich (Type 3) ice grains
    Postberg et al. re-analysed (Nature 618, 489-493, 2023, DOI
    10.1038/s41586-023-05987-9): nine carried sodium phosphates,
    pinning ocean phosphate at hundreds of micromoles per kilogram,
    at least 100 times Earth's ocean average. The film clock is a
    survey count, not a date. The nine phosphate grains are spread
    through the count for visibility; the paper does not order them.
    The display is a log-count chart; marker sizes are set for
    visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["enceladus_phosphate"] = "enceladus_phosphate"
    total_grains: int = 345
    phosphate_grains: int = 9
    phosphate_positions: list[int] = [23, 61, 104, 147, 189, 226, 264, 301, 338]
    earth_multiple_min: int = 100
    marker_radius_units: float = Field(default=0.35, gt=0.0)


class LigeiaMareSpec(BaseModel):
    """Titan's Ligeia Mare bathymetry film: Cassini RADAR altimetry, T91.

    The bake flies the 23 May 2013 (T91) nadir altimetry track,
    nearly 300 km across Ligeia Mare, at 10 km per second over the
    film's 30 seconds (Mastrogiuseppe et al., Geophysical Research
    Letters 41, 1432-1437, 2014, DOI 10.1002/2013GL058707). The
    greatest depth is about 170 m, the sea spans about 126,000 km2,
    the liquid volume is about 9,000 km3, and the liquid is about
    71% methane, 12% ethane, 17% nitrogen. The film clock is a track
    distance, not a date. The seafloor profile's exact shape is the
    film's schematic: a smooth rise to the greatest depth at
    deepest_km and a gentler fall to the far shore, as the paper
    reports for the northern shore. The display is a bathymetry
    cross-section chart; marker sizes are set for visibility and
    disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["ligeia_mare"] = "ligeia_mare"
    track_km: float = 300.0
    max_depth_m: float = 170.0
    deepest_km: float = 110.0
    area_km2: float = 126000.0
    volume_km3: float = 9000.0
    methane_pct: float = 71.0
    ethane_pct: float = 12.0
    nitrogen_pct: float = 17.0
    marker_radius_units: float = Field(default=0.35, gt=0.0)


class JupiterMoonsSpec(BaseModel):
    """Jupiter's Two-Way Moon Cloud film: all 115 known moons of
    Jupiter from the Phase 2 B1 pinned satellite catalogue, drawn
    on one continuous fifteen-fold pull-back.

    The bake propagates every moon on its own Kepler orbit from the
    catalogue mean elements (NASA/JPL Solar System Dynamics) at one
    linear scale of 1 scene unit per 1,000,000 km, Jupiter at the
    origin. The eight regular moons lie within 1.1 degrees of one
    plane in the catalogue frame, so the film draws that plane as
    Jupiter's equatorial plane; the irregulars' inclinations are
    measured from the same plane. The bake measures the counts and
    the prograde/retrograde split from the catalogue, derives
    Jupiter's gravitational parameter from the moons' periods and
    axes, and checks every moon's angular-momentum sign against
    its catalogue retrograde flag. The display radii are set for
    visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["jupiter_moon_cloud"] = "jupiter_moon_cloud"
    parent: str = "Jupiter"
    start_jd: float = 2461041.5
    clock_days_per_sec: float = 0.25
    jupiter_radius_units: float = Field(default=0.10, gt=0.0)
    galilean_radius_units: float = Field(default=0.08, gt=0.0)
    moonlet_radius_units: float = Field(default=0.025, gt=0.0)
    irregular_radius_units: float = Field(default=0.05, gt=0.0)


class SaturnMoonsSpec(BaseModel):
    """Saturn Gains 128 Moons in One Day film: Saturn's 274 confirmed
    moons as of 11 March 2025 from the Phase 2 B1 pinned satellite
    catalogue, split by announcement date into the 146 confirmed
    before that day, the 128 recognised that day, and the 19
    announced later in 2026 (excluded from the film).

    The bake propagates every film moon on its own Kepler orbit from
    the catalogue mean elements (NASA/JPL Solar System Dynamics) at
    one linear scale of 1 scene unit per 1,000,000 km, Saturn at the
    origin. The regular moons lie within 1.6 degrees of one plane in
    the catalogue frame, so the film draws that plane as Saturn's
    equatorial plane; the irregulars' inclinations are measured from
    the same plane. The 128 new moons light up one by one,
    innermost first, between 6 and 24 seconds, and the
    confirmed-moons counter ticks 146 to 274 in step with them.
    S/2009 S 1, a 300 m B-ring moonlet the JPL elements page does
    not carry, is added from its published semi-major axis and
    period. The bake measures the three-way split from the
    catalogue, derives Saturn's gravitational parameter from the
    moons' periods and axes, and checks every moon's
    angular-momentum sign against its catalogue retrograde flag.
    The display radii are set for visibility and disclosed in
    SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["saturn_moons"] = "saturn_moons"
    parent: str = "Saturn"
    start_jd: float = 2460745.5
    clock_days_per_sec: float = 0.0333333333
    saturn_radius_units: float = Field(default=0.10, gt=0.0)
    titan_radius_units: float = Field(default=0.08, gt=0.0)
    moonlet_radius_units: float = Field(default=0.025, gt=0.0)
    irregular_radius_units: float = Field(default=0.05, gt=0.0)


class UranusMoonsSpec(BaseModel):
    """Uranus's 29th Moon film: Webb finds S/2025 U1 on 2 February
    2025, taking the known count from 28 to 29.

    The bake propagates Uranus's 19 regular moons on their own
    Kepler orbits from the pinned JPL catalogue mean elements at
    one linear scale of 1 scene unit per 1,000,000 km, Uranus at
    the origin. The regular moons lie within 4.4 degrees of one
    plane in the catalogue frame, so the film draws that plane as
    Uranus's equatorial plane. S/2025 U1, the 14th inner small
    moon, about 10 km across and about 56,000 km out between
    Ophelia and Bianca, lights up at 10 seconds, and the
    confirmed-moons counter ticks 28 to 29 in step with it. The
    10 irregular moons are counted, not drawn: their orbits reach
    20.4 million km, far outside the closing field. The bake
    measures the split from the catalogue, derives Uranus's
    gravitational parameter from the moons' periods and axes, and
    checks every moon's angular-momentum sign against its
    catalogue retrograde flag. The display radii are set for
    visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["uranus_moons"] = "uranus_moons"
    parent: str = "Uranus"
    start_jd: float = 2460708.5
    clock_days_per_sec: float = 0.0333333333
    uranus_radius_units: float = Field(default=0.03, gt=0.0)
    large_radius_units: float = Field(default=0.01, gt=0.0)
    moonlet_radius_units: float = Field(default=0.005, gt=0.0)


class StellarKinematicsSpec(BaseModel):
    """The Star That Replaces Proxima Centauri film: five nearby
    stars on straight-line space-velocity trajectories from their
    present HYG / Gaia DR3 positions, over 60,000 years.

    The bake resolves each star through the pinned HYG catalogue
    (Gaia DR3 rows) and advances it on a straight line at its
    measured heliocentric velocity, at one linear scale of 1 scene
    unit per 1 light-year with the Sun at the origin. The bake
    measures every star's closest approach and the year of it, and
    the year each star first becomes the nearest star to the Sun,
    and checks all of them against windows from the Bailer-Jones
    encounter values. The Alpha Centauri pair is drawn as one
    marker at the HYG Rigil Kentaurus position and velocity. Star
    marker sizes are set for visibility and disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["stellar_kinematics"] = "stellar_kinematics"
    stars: list[str] = Field(
        default_factory=lambda: [
            "Proxima Centauri",
            "Rigil Kentaurus",
            "Barnard's Star",
            "Ross 248",
            "Gliese 445",
        ]
    )
    display_names: list[str] = Field(
        default_factory=lambda: [
            "Proxima Centauri",
            "Alpha Centauri AB",
            "Barnard's Star",
            "Ross 248",
            "Gliese 445",
        ]
    )
    clock_years_per_sec: float = Field(default=2000.0, gt=0.0)
    sun_radius_units: float = Field(default=0.35, gt=0.0)
    alpha_radius_units: float = Field(default=0.22, gt=0.0)
    star_radius_units: float = Field(default=0.18, gt=0.0)
    # Display names the camera is allowed to let drift out of frame
    # (v2 push-in: Barnard's Star races to 23.76 ly while the camera
    # closes in, so it slips out of the frame near the end). The
    # bake's field-radius guard covers only the remaining stars; an
    # exit star's HUD label fades once its disc leaves the frame.
    exit_stars: list[str] = Field(default_factory=list)



class BetelgeuseCompanionSpec(BaseModel):
    """Betelgeuse's companion Siwarha: one probable orbit inside
    the atmosphere of a red supergiant.

    The values are the published set: period 2,110 days (MacLeod
    et al. 2025), orbit at 2.3 stellar radii from the centre
    (Dupree et al.; MacLeod et al.), Betelgeuse radius about 700
    Suns (NSF NOIRLab), companion mass about 1.5 solar masses
    (Howell et al. 2025), distance about 650 light-years (NASA).
    The Gemini North detection is probable, so the film wording
    says "probably" wherever it names the companion. The bake
    propagates one circular orbit at one scene unit per stellar
    radius, starting behind Betelgeuse, crossing in front at half
    the period, with the Hubble wake drawn from that crossing.
    The companion marker radius is set for visibility and
    disclosed in SCRIPT.md.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["betelgeuse_companion"] = "betelgeuse_companion"
    star_name: str = "Betelgeuse"
    companion_name: str = "Siwarha"
    period_days: float = Field(default=2110.0, gt=0.0)
    orbit_radii: float = Field(default=2.3, gt=0.0)
    star_radius_rsun: float = Field(default=700.0, gt=0.0)
    companion_mass_msun: float = Field(default=1.5, gt=0.0)
    distance_ly: float = Field(default=650.0, gt=0.0)
    companion_radius_units: float = Field(default=0.16, gt=0.0)
    atmosphere_outer_radii: float = Field(default=2.75, gt=0.0)



class GreatRedSpotSpec(BaseModel):
    """The Great Red Spot, Measured Shrinking for 145 Years.

    Published widths: about 41,000 km in the late 1800s and just
    under 16,500 km in Hubble's 2014 observations (NASA/ESA);
    a 90-day oscillation, red-ellipse major axis 12,881 to
    14,233 km, December 2023 to March 2024 (Simon et al. 2024);
    depth 300 to 500 km from Juno gravity (Parisi et al. 2021).
    The bake draws a measurement chart at 1 unit per 5,000 km.
    """

    model_config = ConfigDict(extra="forbid")

    template: Literal["great_red_spot"] = "great_red_spot"
    width_1879_km: float = Field(default=41000.0, gt=0.0)
    width_2014_km: float = Field(default=16500.0, gt=0.0)
    jiggle_min_km: float = Field(default=12881.0, gt=0.0)
    jiggle_max_km: float = Field(default=14233.0, gt=0.0)
    earth_diameter_km: float = Field(default=12742.0, gt=0.0)
    depth_min_km: float = Field(default=300.0, gt=0.0)
    depth_max_km: float = Field(default=500.0, gt=0.0)


class SubjectsSpec(BaseModel):
    """Astronomical bodies tracked in the simulation."""

    sun_galactic: SunGalacticSpec = Field(default_factory=SunGalacticSpec)
    tracked_stars: list[str] = Field(default_factory=list)
    background_stars_mag_limit: float = 6.5
    planets: list[str] = Field(default_factory=list)
    epoch_jd: float = 2451545.0
    moons: dict[str, list[str]] = Field(default_factory=dict)
    compact_objects: list[CompactObjectSpec] = Field(default_factory=list)
    ladder: list[LadderRungSpec] = Field(default_factory=list)
    kepler_orbits: list[KeplerOrbitSpec] = Field(default_factory=list)
    visitors: list[HyperbolicVisitorSpec] = Field(default_factory=list)
    pole_stars: list[PoleStarSpec] = Field(default_factory=list)
    hvs_star: HvsStarSpec | None = None
    bh_swap: BlackHoleSwapSpec | None = None
    transit_system: TransitSystemSpec | None = None
    size_weight: SizeWeightSpec | None = None
    belt_rollup: BeltRollupSpec | None = None
    phobos_decay: PhobosDecaySpec | None = None
    pluto_charon: PlutoCharonSpec | None = None
    hill_spheres: HillSpheresSpec | None = None
    horizon_crossing: HorizonCrossingSpec | None = None
    eighty_jupiters: EightyJupitersSpec | None = None
    rogue_well: RogueWellSpec | None = None
    seasons: SeasonsSpec | None = None
    venus_days: VenusDaysSpec | None = None
    uranus_daylight: UranusDaylightSpec | None = None
    kamo_oalewa: KamoOalewaSpec | None = None
    hd20782b: Hd20782bSpec | None = None
    mars_flyby: MarsFlybySpec | None = None
    apophis_flyby: ApophisFlybySpec | None = None
    clipper_detour: ClipperDetourSpec | None = None
    yr4_moon_flyby: Yr4MoonFlybySpec | None = None
    jupiter_moon_cloud: JupiterMoonsSpec | None = None
    saturn_moons: SaturnMoonsSpec | None = None
    uranus_moons: UranusMoonsSpec | None = None
    io_eruptions: IoEruptionsSpec | None = None
    enceladus_phosphate: EnceladusPhosphateSpec | None = None
    ligeia_mare: LigeiaMareSpec | None = None
    stellar_kinematics: StellarKinematicsSpec | None = None
    well_comparison: WellComparisonSpec | None = None
    betelgeuse_companion: BetelgeuseCompanionSpec | None = None
    great_red_spot: GreatRedSpotSpec | None = None

    @model_validator(mode="after")
    def check_has_subjects(self) -> SubjectsSpec:
        if (
            not self.tracked_stars
            and not self.planets
            and not self.ladder
            and not self.kepler_orbits
            and not self.visitors
            and not self.pole_stars
            and self.hvs_star is None
            and self.transit_system is None
            and self.size_weight is None
            and self.belt_rollup is None
            and self.phobos_decay is None
            and self.pluto_charon is None
            and self.hill_spheres is None
            and self.horizon_crossing is None
            and self.eighty_jupiters is None
            and self.rogue_well is None
            and self.seasons is None
            and self.venus_days is None
            and self.uranus_daylight is None
            and self.kamo_oalewa is None
            and self.hd20782b is None
            and self.mars_flyby is None
            and self.apophis_flyby is None
            and self.clipper_detour is None
            and self.yr4_moon_flyby is None
            and self.jupiter_moon_cloud is None
            and self.saturn_moons is None
            and self.uranus_moons is None
            and self.io_eruptions is None
            and self.enceladus_phosphate is None
            and self.ligeia_mare is None
            and self.stellar_kinematics is None
            and self.well_comparison is None
            and self.betelgeuse_companion is None
            and self.great_red_spot is None
        ):
            raise ValueError(
                "subjects must declare tracked_stars, planets, a ladder, kepler_orbits, visitors, pole_stars, an hvs_star, a transit_system, a size_weight set, a belt_rollup set, a phobos_decay set, or a pluto_charon set, or a hill_spheres set, or a horizon_crossing set, or an eighty_jupiters set, or a rogue_well set, or a seasons set, or a venus_days set, or a uranus_daylight set, or a kamo_oalewa set, or an hd20782b set, or a jupiter_moon_cloud set, or a stellar_kinematics set, or a well_comparison set, or a mars_flyby set, or an apophis_flyby set, or a yr4_moon_flyby set, or a clipper_detour set, or a saturn_moons set, or an io_eruptions set, or an enceladus_phosphate set, or a ligeia_mare set, or a uranus_moons set, or a betelgeuse_companion set, or a great_red_spot set"
            )
        return self


class ScaleMapSpec(BaseModel):
    """Declared 3D display scale mapping parameters.

    Reader trace (Rig v5 Phase 2): inner_scale is read, not dead.
    sim_core/scale_maps.py solar_system_log_v1 and gravity_sheet_v1
    consume it, sim_core/gravity_sheet.py forwards spec inner_scale,
    and live specs (star-types-ladder, voyager-light-day-v3, and
    others) set it to 3.0. It stays in the schema.
    """

    model_config = ConfigDict(extra="allow")

    scheme: str
    galaxy_radius_units: float = Field(default=42.0, gt=0.0)
    galaxy_radius_kpc: float = Field(default=15.0, gt=0.0)
    local_bubble_exaggeration: float = Field(default=14.0, ge=1.0)
    local_bubble_radius_kpc: float = Field(default=0.5, gt=0.0)
    trail_thickness_units: float = Field(default=0.18, gt=0.0)
    inner_scale: float = Field(default=4.0, gt=0.0)
    log_base: float = Field(default=1.0, gt=0.0)
    units_per_phys: float = Field(default=1.0, gt=0.0)
    # Declared per-scheme parameters (cosmic_zoom_v1 and display
    # radii). Typed so they ride model_dump() instead of surviving
    # only through extra="allow".
    r_ref: float | None = Field(default=None, gt=0.0)
    log_field_radius_au: float | None = Field(default=None, gt=0.0)
    alpha: float | None = Field(default=None, gt=0.0)
    sphere_radius_units: float | None = Field(default=None, gt=0.0)
    r_min_clear: float | None = Field(default=None, gt=0.0)
    moon_offset_exaggeration: float | None = Field(default=None, ge=1.0)
    band_radius_units: float | None = Field(default=None, gt=0.0)
    # Rig v7 Phase 3 multiscale_handoff_v1 declarations: r_ref may
    # grow to r_ref_end across the origin handoff, the log field
    # scale runs log_field_start_au to log_field_end_au (log10 AU),
    # and handoff_u is the Sun-to-Galactic-centre blend window.
    r_ref_end: float | None = Field(default=None, gt=0.0)
    log_field_start_au: float | None = None
    log_field_end_au: float | None = None
    handoff_u: tuple[float, float] | None = None
    # Rig v6 Phase 6 P6.1/P6.2 declarations. Typed and validated;
    # the bake reads them for truth keys and actor records, the
    # runner reads them from the package scale_map block.
    phase6: Phase6ScaleMapSpec | None = None

    @field_validator("scheme")
    @classmethod
    def check_scheme(cls, v: str) -> str:
        if v not in AVAILABLE_SCALE_MAPS:
            raise ValueError(
                f"Unknown scale_map.scheme '{v}'. Available: {sorted(AVAILABLE_SCALE_MAPS)}"
            )
        return v


class CameraKeyframe(BaseModel):
    """Single spherical keyframe along the continuous camera spline."""

    t_sec: float = Field(ge=0.0)
    dist: float = Field(gt=0.0)
    elev_deg: float
    azim_deg: float
    target: str = Field(min_length=1)
    screen_uv: tuple[float, float] = (0.5, 0.5)
    # Render polish (Dec 17): per-keyframe animated FOV and
    # authored roll. Absent means the static camera FOV and no
    # roll, so legacy specs compile and render unchanged.
    fov_x_deg: float | None = Field(default=None, gt=5.0, lt=140.0)
    roll_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    # Hard cut: this keyframe opens a new shot at the same t_sec as the
    # keyframe before it. Needs format_trial.planned_cuts.
    cut: bool = False

    @field_validator("screen_uv")
    @classmethod
    def check_screen_uv(cls, v: tuple[float, float]) -> tuple[float, float]:
        u, v_coord = float(v[0]), float(v[1])
        if not (0.05 <= u <= 0.95 and 0.05 <= v_coord <= 0.95):
            raise ValueError(f"camera.keyframes.screen_uv must stay inside [0.05, 0.95], got {v}")
        return (u, v_coord)


class ShotSpec(BaseModel):
    """Declarative named camera shot (Rig v6 Phase 1).

    The author names the shot, the hero target, and how large the hero
    extent should be at frame 0 (fill_frac of frame width). Distance is
    solved, never authored. hero_radius_units is the hero extent radius
    in scene units, rings included. It may be omitted when the hero is a
    named actor body with radius_units, and FilmSpec resolves it then.
    duration_sec is filled from the film on load. Authors omit it.
    """

    preset: Literal[
        "periapsis_skim_to_system_reveal",
        "scale_engulf_pullback",
        "home_anchor_horizon_widening",
        "oblique_cutaway_orbit",
        "impact_corotating_lock",
        "top_down_to_side_tracking",
        "observer_sky_to_space_handoff",
        "oblique_to_polar_mandala",
        "vertical_stack_infographic",
        "group_stack_pullback_orbit",
        "hero_crop_pullback",
    ]
    hero: str = Field(min_length=1)
    secondary: str | None = None
    hero_radius_units: float | None = Field(default=None, gt=0.0)
    # Over 1.0 only passes the hero_crop_pullback band.
    fill_frac: float | None = Field(default=None, gt=0.0, le=1.25)
    zoom_ratio: float | None = Field(default=None, gt=1.0)
    zoom_curve: Literal[
        "log_exp_cruise", "periapsis_hyperbolic", "stepped_rung_log"
    ] | None = None
    orbit_deg: float | None = Field(default=None, gt=0.0, le=360.0)
    azim_start_deg: float | None = None
    elev_start_deg: float | None = None
    elev_end_deg: float | None = None
    handedness: Literal["left", "right"] = "left"
    rung_radii: list[float] = Field(default_factory=list)
    periapsis_u: float = Field(default=0.08, gt=0.0, lt=0.5)
    dwell_sec: float = Field(default=2.0, ge=1.5, le=2.5)
    top_down_reason: str | None = None
    # Rig v7 Phase 3: hero-to-secondary camera target handoff over
    # film fraction [u_start, u_end]. The shot compiler inserts
    # bounding keyframes so the rig blend runs exactly in that
    # window; secondary is required with it (checked in
    # shot_design.compile_shot and here).
    target_handoff_u: tuple[float, float] | None = None
    # Foreground edge rule (Rig v6): hero/awe presets
    # (periapsis_skim_to_system_reveal, home_anchor_horizon_widening,
    # observer_sky_to_space_handoff) must declare the foreground element
    # that crosses the frame edge, or state why there is none. Enforced
    # in sim_core.shot_design.compile_shot and Gate B0 check_shot_spec,
    # not here, so a tampered spec still loads far enough for the gate
    # to report the missing declaration.
    foreground_element: str | None = None
    foreground_none_reason: str | None = None
    # Render polish (Dec 17): animated FOV (both ends or neither),
    # authored roll, and group-span subjects as [x, y, radius]
    # triples in the target plane. Compiled in shot_design.
    fov_start_deg: float | None = Field(default=None, ge=10.0, le=90.0)
    fov_end_deg: float | None = Field(default=None, ge=10.0, le=90.0)
    roll_start_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    roll_end_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    group_subjects: list[tuple[float, float, float]] = Field(default_factory=list)
    # Explicit waiver for a group span that cannot fit the open
    # window (tall stack) or whose centroid shift clamps
    # screen_uv; counted in compile/Gate B0 metrics, never silent.
    group_framing_waiver_reason: str | None = None
    duration_sec: float | None = Field(default=None, gt=0.0)

    @field_validator("group_subjects")
    @classmethod
    def check_group_subjects(
        cls, v: list[tuple[float, float, float]]
    ) -> list[tuple[float, float, float]]:
        # A group span needs at least two subjects with positive
        # radii; one subject is a hero disc, and a zero/negative
        # radius silently shrinks the span the gate measures.
        if v and len(v) < 2:
            raise ValueError(
                "shot.group_subjects needs at least two subjects; "
                "one subject is hero_radius_units")
        for x, y, r in v:
            if not all(isinstance(c, (int, float))
                       and c == c and abs(c) != float("inf")
                       for c in (x, y, r)):
                raise ValueError(
                    "shot.group_subjects entries must be finite")
            if float(r) <= 0.0:
                raise ValueError(
                    "shot.group_subjects radius must be positive, "
                    f"got {r}")
        return v


class CameraSpec(BaseModel):
    """Camera rig and continuous shot keyframes.

    Portrait rule (Fix 5): the v1 specs were authored against Blender's AUTO
    fit at lens_mm = 30.0 on 1080x1920 frames (fov_x = 37.30 deg). With
    sensor_fit locked to HORIZONTAL, an untouched lens_mm = 30.0 would widen
    fov_x to 61.93 deg and shrink every subject 1.78x. Rig construction
    (blender_kit.camera_rigs.resolve_effective_lens_mm) therefore resolves the
    effective lens to 53.333 mm for portrait specs that do not set fov_x_deg
    or lens_mm explicitly; the resolved value is what the manifest records.

    Rig v6: an optional shot block compiles to keyframes at load. Raw
    keyframes stay valid on their own. When both are present the shot
    wins and replaces the keyframes, so a series base can carry raw
    keyframes and a film can override with a named shot.
    """

    rig: str = Field(min_length=1)
    keyframes: list[CameraKeyframe] = Field(default_factory=list)
    shot: ShotSpec | None = None
    # Explicit waiver for the Gate B0 generic raw-keyframe floors on
    # schema >= 3 films with no shot block (zoom, elevation, dex and
    # angular caps in verify.verify_visibility.check_shot_spec). When
    # set, the floors are reported as metrics with raw_waiver_count=1
    # instead of errors. Legacy v3 raw films carry this until re-shot
    # as named shots; new raw films must not use it to skip the floors.
    raw_keyframe_waiver_reason: str | None = None
    dist_interp: Literal["linear", "log"] = "linear"
    sensor_fit: Literal["HORIZONTAL", "VERTICAL", "AUTO"] = "HORIZONTAL"
    fov_x_deg: float | None = Field(default=None, gt=5.0, lt=140.0)
    lens_mm: float = Field(default=30.0, gt=5.0, le=500.0)
    # Opt-in EEVEE motion blur (Fix 13): off by default so Brief 45 films
    # re-render identically. When on, templates enable blur per frame only
    # while the camera's angular speed stays under max_ang_vel_deg_s.
    motion_blur: bool = False
    motion_blur_shutter: float = Field(default=0.35, gt=0.0, le=1.0)
    max_ang_vel_deg_s: float = Field(default=25.0, gt=0.0)

    def compile_shot(
        self, duration_sec: float, resolution: tuple[int, int] = (1080, 1920)
    ) -> None:
        """Compile the shot block into keyframes, lens, and rate caps."""
        if self.shot is None:
            return
        self.shot.duration_sec = float(duration_sec)
        lens_explicit = "lens_mm" in self.model_fields_set
        compiled = _compile_shot(
            self.shot.model_dump(),
            duration_sec=float(duration_sec),
            resolution=resolution,
            lens_mm=float(self.lens_mm) if lens_explicit else None,
            fov_x_deg=self.fov_x_deg,
        )
        self.keyframes = [CameraKeyframe(**kf) for kf in compiled.keyframes]
        self.dist_interp = "log"
        if not lens_explicit and self.fov_x_deg is None:
            # Preset lens is a real lens choice. Mark it explicit so the
            # portrait rule does not rescale it to preserve the v1 FOV.
            self.lens_mm = float(compiled.lens_mm)
            self.model_fields_set.add("lens_mm")
        if "max_ang_vel_deg_s" not in self.model_fields_set:
            self.max_ang_vel_deg_s = ANGULAR_CAP_DEG_S

    @model_validator(mode="after")
    def check_keyframes_sorted(self) -> CameraSpec:
        if self.shot is not None and self.shot.duration_sec is not None:
            self.compile_shot(self.shot.duration_sec)
        if self.shot is None and len(self.keyframes) < 2:
            raise ValueError("camera needs at least 2 keyframes or a shot block")
        for idx in range(len(self.keyframes) - 1):
            if self.keyframes[idx + 1].t_sec < self.keyframes[idx].t_sec:
                raise ValueError("camera.keyframes t_sec must be sorted ascending")
        return self


class HudCardRowSpec(BaseModel):
    """One row inside a declarative 2x data card (Play Regular + tabular numerals)."""

    label: str = Field(min_length=1)
    value: str | None = None
    truth_key: str | None = None
    index: int | None = None
    fmt: str = "{:.2f}"
    unit: str = ""
    color: str = "#FFD27D"

    @field_validator("color")
    @classmethod
    def check_color(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class HudCardStageSpec(BaseModel):
    """Optional time-windowed override for a multi-phase declarative data card."""

    t_start_sec: float = Field(default=0.0, ge=0.0)
    t_end_sec: float | None = None
    header: str = ""
    rows: list[HudCardRowSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    width_px: float | None = Field(default=None, gt=100.0)


class HudCardSpec(BaseModel):
    """Declarative 2x-supersampled HUD card rendered inside the parallel worker pool."""

    id: str = Field(min_length=1)
    preset: Literal["table", "comparison_pill", "stopwatch", "name_card", "hook_payoff_card", "beat_card", "reference_end_card"] = "table"
    anchor: Literal["top_left", "top_center", "top_right", "bottom_left", "bottom_center", "custom"] = "top_left"
    x0: float | None = None
    y0: float | None = None
    width_px: float = Field(default=520.0, gt=80.0, le=960.0)
    header: str = ""
    rows: list[HudCardRowSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    stages: list[HudCardStageSpec] = Field(default_factory=list)
    t_start_sec: float = Field(default=0.0, ge=0.0)
    t_end_sec: float | None = None
    fade_sec: float = Field(default=0.35, ge=0.0, le=5.0)
    # Rig v3 five_cards_v1 fields. u windows are fractions of duration.
    headline: list[str] = Field(default_factory=list)
    counter_key: str | None = None
    counter_label: str = ""
    counter_unit: str = ""
    counter_unit_key: str | None = None
    counter_fmt: str = "{}"
    counter_index: int | None = Field(default=None, ge=0)
    # Rig v6 Phase 4 date counter: counter_kind "date" reads the
    # counter_key truth array as Julian dates and renders each frame
    # with counter_date_format (strftime), so a seasonal film shows
    # "DEC 04" ticking to "DEC 20" instead of a raw JD number.
    counter_kind: Literal["number", "date"] = "number"
    counter_date_format: str = "%b %d"

    @model_validator(mode="after")
    def check_date_counter(self) -> HudCardSpec:
        if self.counter_kind == "date":
            if not self.counter_key:
                raise ValueError(
                    "counter_kind 'date' needs counter_key naming the "
                    "per-frame Julian-date truth array")
            fmt = self.counter_date_format or ""
            if "%d" not in fmt or not any(t in fmt for t in ("%b", "%B", "%m")):
                raise ValueError(
                    "counter_date_format must carry a month and day, "
                    f"e.g. '%b %d', got {fmt!r}")
        return self
    takeaway: str = ""
    u_start: float | None = Field(default=None, ge=0.0, le=1.0)
    u_end: float | None = Field(default=None, ge=0.0, le=1.0)
    # Rig v8 W1.3 dynamic ladder-card sync: bind card window and/or header
    # to the active rung from truth_summary.json / truth_frames.npz.
    rung_name: str | None = None
    sync_active_rung: bool = False


class SparklineSpec(BaseModel):
    """Optional sparkline block inside a five-card film (Rig v5).

    Lives inside an existing beat card, not as a sixth card. The truth
    key names a per-frame truth array; card_index picks the host card.
    """

    truth_key: str = Field(min_length=1)
    card_index: int = Field(ge=0, le=4)
    height_px: int = Field(default=96, ge=32, le=240)


class StackedRowSpec(BaseModel):
    """One row of the stacked_infographic_v1 persistent HUD (Rig v7 P4).

    Nine rows, Sun through Neptune, each locked by a leader tick to
    its body's screen anchor. fact is the one checkable line beside
    the body; truth_key optionally names a summary value the fact
    must agree with (checked at composite time).
    """

    body: str = Field(min_length=1)
    fact: str = Field(min_length=1)
    truth_key: str | None = None


class MinimalBeatSpec(BaseModel):
    """Borderless kinetic text beat for hud.format: minimal_narrated_v1 (Rig v8 W1.3)."""

    id: str = Field(min_length=1)
    marker: str = ""
    text: str = ""
    u_start: float | None = Field(default=None, ge=0.0, le=1.0)
    u_end: float | None = Field(default=None, ge=0.0, le=1.0)
    duration_sec: float = Field(default=4.0, gt=0.0, le=30.0)
    is_reveal: bool = False
    position: Literal["top", "lower_third"] = "top"
    sync_active_rung: bool = False


class MinimalCounterSpec(BaseModel):
    """Borderless bottom-left tabular live counter for minimal_narrated_v1.

    Always requires and prints counter_label + formatted value + unit.
    """

    counter_key: str = Field(min_length=1)
    counter_label: str = Field(min_length=1)
    counter_unit: str = ""
    counter_unit_key: str | None = None
    counter_fmt: str = "{:,.0f}"
    counter_index: int | None = Field(default=None, ge=0)
    u_start: float = Field(default=0.0, ge=0.0, le=1.0)
    u_end: float = Field(default=1.0, ge=0.0, le=1.0)


class NarrationSpec(BaseModel):
    """Spoken narration track + authored beat markers (Rig v8 W1.3)."""

    audio_path: str | None = None
    beats_path: str | None = None
    script: str = ""
    voice: str = "en-US-AndrewMultilingualNeural"
    markers: dict[str, str] = Field(default_factory=dict)
    music_duck_db: float = Field(default=-14.0, ge=-30.0, le=-6.0)


class HudSpec(BaseModel):
    """2D vector HUD layout and numeric display configuration."""

    mode: Literal["full", "minimal_readout", "none"] = "full"
    star_label_mode: str = "right_column_docked"
    max_visible_labels: int = Field(default=14, ge=1, le=20)
    distance_unit: str = "ly"
    distance_decimals: int = Field(default=1, ge=0, le=3)
    name_cards: bool = False
    cards: list[HudCardSpec] = Field(default_factory=list)
    # Rig v3: five_cards_v1 sparse timed-text format (Dec 15 house format).
    # Rig v7 Phase 4: stacked_infographic_v1, nine persistent rows.
    # Rig v8 W1.3: minimal_narrated_v1 borderless narrated HUD (zero panels).
    format: Literal[
        "legacy",
        "five_cards_v1",
        "stacked_infographic_v1",
        "minimal_narrated_v1",
    ] = "legacy"
    stacked_rows: list[StackedRowSpec] = Field(default_factory=list)
    minimal_beats: list[MinimalBeatSpec] = Field(default_factory=list)
    live_counter: MinimalCounterSpec | None = None
    max_callouts: int = Field(default=3, ge=0, le=3)
    # A soft ring opens round a body as its name tag arrives, and its line grows out.
    tag_ring: bool = False
    narration_beats_path: str | None = None
    min_card_gap_sec: float = Field(default=1.8, ge=0.0, le=10.0)
    home_pin: dict[str, Any] = Field(default_factory=dict)
    show_labels: bool = True
    sparkline: SparklineSpec | None = None
    # Rig v7 Phase 3: auto_scale Star Clock (YR/KYR/MYR/BILLION YR
    # with a live rate label) for log-time films. standard keeps
    # the house clock byte-identical.
    clock_format: Literal["standard", "auto_scale"] = "standard"


class SwellSpec(BaseModel):
    """Slow-swell score parameters (Rig v4 F2.2, wired in Rig v5).

    Absent means the film keeps the current score behaviour exactly.
    Present means score_gen applies the envelope, filter sweep, and
    loop-tail fold from audio_kit/slow_swell.py.
    """

    texture: Literal["cathedral_swell_pad", "glass_choir_drone"] = "cathedral_swell_pad"
    pulse_tick: bool = False
    cutoff_start_hz: float = Field(default=420.0, gt=0.0)
    cutoff_peak_hz: float = Field(default=3800.0, gt=0.0)
    reverb_decay_sec: float = Field(default=3.0, gt=0.0)
    target_lufs: float = -16.0
    peak_u: float = Field(default=0.82, gt=0.0, lt=1.0)


class ScoreSpec(BaseModel):
    """Original instrumental score configuration."""

    style: Literal[
        "minimalist_piano_organ",
        "sparse_felt_fifths",
        "orbital_triple_6_8",
        "harmonic_celesta_glass",
        "pedal_drone_swell",
        "pericenter_ostinato",
    ] = "minimalist_piano_organ"
    key: Literal[
        "D_minor",
        "A_minor",
        "C_minor",
        "E_minor",
        "F_minor",
        "G_minor",
        "B_minor",
        "D_dorian",
    ] = "D_minor"
    bpm: int = Field(default=72, ge=30, le=200)
    pulse_tick: bool = True
    seed: int | None = None
    intensity_build: bool = False
    # Phase 3 D1 options; all default to the pre-D1 behaviour.
    sync_events: bool = False
    event_times_sec: list[float] = Field(default_factory=list)
    reverb: bool = False
    warmth: bool = False
    loop_turnaround: bool = False
    swell: SwellSpec | None = None
    # Rig v6 Phase 6 sonification stem (audio_kit.sonification).
    sonification: SonificationSpec | None = None


class LookSpec(BaseModel):
    """House look profile and shader style configuration (Option 3B default).

    Rig v6 Phase 1 look defaults: HYG starfield on for space films,
    ambient emission down to 0.01 so the terminator carries the shape,
    two-tier bloom (tight core + wide halo), and a slight vignette.
    ``bloom_threshold`` / ``bloom_strength`` stay as legacy aliases for
    the core tier so pre-v6 specs keep their authored values.
    """

    # Extra keys fail loud: a look declaration the schema does not
    # know is a declaration nothing draws (the Phase 6 look.phase6_*
    # drop). Every key live specs and series bases declare is typed
    # above/below, so this is safe.
    model_config = ConfigDict(extra="forbid")

    surface_style: Literal["observatory_physical", "schematic_matte"] = "observatory_physical"
    starfield: bool = True
    ambient_emission: float = Field(default=0.01, ge=0.0, le=0.01)
    bloom_threshold: float = Field(default=0.7, gt=0.0)
    bloom_strength: float = Field(default=0.5, ge=0.0)
    bloom_core_threshold: float = Field(default=0.7, gt=0.0)
    bloom_core_strength: float = Field(default=0.5, ge=0.0)
    bloom_halo_threshold: float = Field(default=0.9, gt=0.0)
    bloom_halo_strength: float = Field(default=0.35, ge=0.0)
    vignette_strength: float = Field(default=0.15, ge=0.0, le=0.6)
    # Rig v6 Phase 2, all opt-in so existing films render unchanged.
    # Milky Way band (D2): off by default, peak luma hard-capped.
    milky_way_band: bool = False
    milky_way_band_peak_luma: float = Field(
        default=0.04, gt=0.0, le=MILKY_WAY_BAND_PEAK_LUMA_MAX)
    milky_way_band_width_deg: float = Field(default=12.0, gt=0.0, le=45.0)
    # Star glare: streaks applied to the 3D base before the HUD
    # (hud_overlay.composite), awe films only. FilmSpec enforces the
    # awe declaration; the parameters only shape the streaks.
    star_glare: bool = False
    star_glare_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    star_glare_strength: float = Field(default=0.35, ge=0.0, le=2.0)
    star_glare_length_px: float = Field(default=64.0, gt=0.0, le=512.0)
    # Black-hole jets / dust torus (D6): names of pinned active
    # objects only (M87*, TON 618), citation required for jets.
    # Declared here, not on the actor, so the declaration rides the
    # scene package look block to blender_kit.scene_runner.
    black_hole_jets: list[str] = Field(default_factory=list)
    black_hole_dust_torus: list[str] = Field(default_factory=list)
    black_hole_jets_citation: str = ""
    # Rig v6 Phase 3 hero-world features, all opt-in. Actor-level
    # declarations sync into these fields at load (see FilmSpec);
    # declaring here directly is equivalent.
    hero_world_texture: bool = False
    dem_slope_gain: float = Field(default=1.0, gt=0.0, le=DEM_SLOPE_GAIN_MAX)
    solid_cutaway_walls: bool = False
    aurora_ovals: bool = False
    dipole_loops: bool = False
    magnetopause_bow_edge: bool = False
    solar_wind_streaks: bool = False
    eclipse_umbra_track: bool = False
    # Rig v6 Phase 4, opt-in. earth_night_lights declares the Earth
    # night-side city-lights map as a story element (the runner
    # fails loud if no Earth body is drawn or the surface style
    # would disable it). pulsar_beams draws the two emission cones
    # on a body named as a pulsar; citation required (D6).
    earth_night_lights: bool = False
    pulsar_beams: bool = False
    pulsar_beams_citation: str = ""
    # Rig v6 Phase 6 black-hole look (P6.3, T6.2/T6.3): MRI disc
    # strands, assumed/measured spin, Einstein lensing halo,
    # geodesic winding orders and subring count, field-width
    # readout range. Consumed by morphology.build_black_hole via
    # the runner; defaults off so existing films render unchanged.
    phase6_disc_strands: Literal["mri_filaments"] | None = None
    phase6_spin_a_star: float | None = Field(default=None, ge=-1.0, le=1.0)
    phase6_spin_status: Literal["assumed_model", "measured"] | None = None
    phase6_lensing_halo: bool = False
    phase6_geodesic_orders: list[int] = Field(default_factory=list)
    phase6_subring_orders_declared: int | None = Field(
        default=None, ge=0, le=6)
    phase6_field_width_start_rs: float | None = Field(default=None, gt=0.0)
    phase6_field_width_end_rs: float | None = Field(default=None, gt=0.0)
    # Rig v8 Phase 5 (M1.1): MLX GPU 3D Kerr geodesic raytracer and
    # true-scale comparison ring (34.8:1 TON 618 r_s vs Neptune orbit).
    kerr_raytracer: Literal["mlx", "blender"] | None = None
    # "photoreal" draws granulation, spots, prominences and a streaming
    # corona on any body named Sun (blender_kit.real_sun). Films opt in.
    sun_style: Literal["classic", "photoreal"] = "classic"
    # Cycles Metal + OpenVDB hero route (blender_kit.volume_builders).
    # volume_builders None follows the engine: on for cycles_metal.
    render_engine: Literal["eevee", "cycles_metal"] = "eevee"
    volume_builders: bool | None = None
    cycles_samples: int = Field(default=12, ge=1, le=512)
    volume_step_rate: float = Field(default=1.8, gt=0.0, le=10.0)
    comparison_ring: Literal["ton618_neptune_true_scale"] | None = None
    # Rig v6 Phase 6 pulsar magnetosphere look (P6.6, T6.6):
    # oblique rotator declaration consumed by
    # morphology.build_pulsar_magnetosphere via the runner.
    phase6_pulsar_magnetosphere: bool = False
    phase6_alpha_mag_deg: float | None = Field(
        default=None, gt=0.0, lt=90.0)
    phase6_period_s: float | None = Field(default=None, gt=0.0)
    phase6_spin_mode: Literal["true", "damped_visual"] | None = None
    phase6_visual_rev_per_sec: float | None = Field(default=None, gt=0.0)
    phase6_display_r_lc_star_radii: float | None = Field(
        default=None, gt=0.0)
    phase6_beam_half_angle_deg: float | None = Field(
        default=None, gt=0.0, lt=90.0)
    phase6_closed_loops: int | None = Field(default=None, ge=0)
    phase6_open_lines: int | None = Field(default=None, ge=0)
    phase6_multi_angle_arcs: bool = False
    # Honest carrier state a spec may state while wiring lands.
    phase6_wiring_status: str | None = None
    phase6_drawn_by_current_actor: bool | None = None
    phase6_builder: str | None = None
    # Series-base palette declarations (series/*.yaml look blocks).
    # Wired (closure round 4): background syncs to bg_hex below,
    # home_pin_color/home_ghost_color colour the HUD home pin,
    # trail_color colours runner trails. palette names the house
    # palette only; any other value fails loud instead of
    # silently rendering observatory_dark.
    palette: Literal["observatory_dark"] | None = None
    background: str | None = None
    home_pin_color: str | None = None
    home_ghost_color: str | None = None
    trail_color: str | None = None
    bg_hex: str = "#05070B"
    # Explicit visual-craft occupancy waiver (line-art orbit systems
    # cannot meet the hero-disc floor); counted in gate metrics.
    occupancy_waiver_reason: str | None = None
    # Adaptive gradient-only TPDF dither amplitude at master encode, in 8-bit LSB.
    # Rig v8 W1.4 / Carbon P0-7: default 1.5 LSB; legacy specs declaring >1.5
    # remain loadable for schema compatibility and are clamped to 1.5 LSB at
    # encode time by hud_overlay.composite._spec_dither_amplitude.
    dither_amplitude_lsb: float = Field(default=1.5, ge=0.0, le=6.0)
    # Render polish final grade (Dec 17), applied in float in
    # hud_overlay.composite before dither on every composite path
    # (five-card, legacy, no-HUD). Defaults are identity, so
    # existing films composite unchanged. Occupancy guard: shadow
    # lift caps at the house ambient cap and the combined grade
    # may not lift the background over the 10/255 occupancy
    # floor (sim_core.grade_guard, mirrored in verify_claims).
    grade_shadow_lift: float = Field(default=0.0, ge=0.0, le=0.01)
    grade_gamma: float = Field(default=1.0, gt=0.5, lt=2.0)
    grade_gain: float = Field(default=1.0, gt=0.5, lt=2.0)
    grade_saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    # Soft volumetric glow sprites (render_polish helpers) have
    # no composite/scene consumer yet, so a nonzero declaration
    # fails loud below instead of silently doing nothing
    # (phantom-field rule). The field stays so the error can
    # name it; remove the declaration from the spec.
    volumetric_glow_strength: float = Field(default=0.0, ge=0.0, le=2.0)
    # Rig v7 Phase 1: HDR accretion-disc emission for active black
    # holes (dormant Gaia holes stay at the runner's 0.06). The
    # Dec 17 TON 618 master rendered at a hardcoded 0.35 and read
    # dim grey-amber; 1.1 is the house active-disc strength and the
    # calibrator may move it inside [0.4, 1.6] against V5.
    disc_strength: float = Field(default=1.1, ge=0.4, le=1.6)
    # Multiplier on translucent cosmic-shell core emission for
    # wordless hybrid-guide passes (Fermi lobes must carry interior
    # signal a restyle model can build on). 1.0 is the master look;
    # values above 1 are a guide-pass declaration, not a way to buy
    # master occupancy, so the cap stays tight.
    hybrid_guide_boost: float = Field(default=1.0, ge=1.0, le=2.5)

    @model_validator(mode="after")
    def sync_legacy_bloom_alias(self) -> LookSpec:
        # A spec that authored only the legacy single-tier fields gets
        # those values on the core tier; a spec that authored the core
        # tier explicitly wins and the legacy fields mirror it.
        fields = self.model_fields_set
        if "bloom_core_threshold" in fields:
            self.bloom_threshold = self.bloom_core_threshold
        elif "bloom_threshold" in fields:
            self.bloom_core_threshold = self.bloom_threshold
        if "bloom_core_strength" in fields:
            self.bloom_strength = self.bloom_core_strength
        elif "bloom_strength" in fields:
            self.bloom_core_strength = self.bloom_strength
        # Phase 1 look contract is a cap, not a suggestion: bloom
        # thresholds below the house tiers or strengths above them
        # buy occupancy the geometry did not earn (9cb759c lowered
        # six proof specs to 0.3/0.4 to clear the occupancy floor).
        if self.bloom_core_threshold < 0.7 or self.bloom_threshold < 0.7:
            raise ValueError(
                "look bloom core threshold below house 0.7; "
                "occupancy is not bought with bloom")
        if self.bloom_halo_threshold < 0.9:
            raise ValueError(
                "look bloom halo threshold below house 0.9; "
                "occupancy is not bought with bloom")
        if self.bloom_core_strength > 0.5 or self.bloom_strength > 0.5:
            raise ValueError("look bloom core strength above house 0.5")
        if self.bloom_halo_strength > 0.35:
            raise ValueError("look bloom halo strength above house 0.35")
        # Series background is the world bg: sync it onto bg_hex
        # (the runner consumer) or refuse a contradiction.
        if self.background is not None:
            if "bg_hex" in fields and \
                    self.bg_hex.lower() != self.background.lower():
                raise ValueError(
                    "look.background and look.bg_hex disagree: "
                    f"{self.background!r} vs {self.bg_hex!r}")
            self.bg_hex = self.background
        for _field in ("home_pin_color", "home_ghost_color",
                       "trail_color", "background"):
            _val = getattr(self, _field)
            if _val is not None and not _HEX_COLOR_RE.match(str(_val)):
                raise ValueError(
                    f"look.{_field} must be #RRGGBB, got {_val!r}")
        # Grade occupancy guard: the combined grade may not lift
        # the background over the 10/255 occupancy floor.
        _grade_err = grade_occupancy_error(
            self.bg_hex, self.grade_shadow_lift, self.grade_gamma,
            self.grade_gain, self.grade_saturation)
        if _grade_err:
            raise ValueError(_grade_err)
        if self.volumetric_glow_strength > 0.0:
            raise ValueError(
                "look.volumetric_glow_strength has no composite "
                "or scene consumer; remove the declaration "
                "(render_polish glow helpers are library-only "
                "until a consumer wires centre/radius/colour)")
        # Phantom fields: validated-but-unwired declarations fail
        # loud instead of silently doing nothing (ARCH-06).
        if self.phase6_field_width_start_rs is not None or \
                self.phase6_field_width_end_rs is not None:
            raise ValueError(
                "look.phase6_field_width_* has no camera consumer; "
                "declare the shot zoom instead")
        if self.phase6_builder is not None:
            raise ValueError(
                "look.phase6_builder has no runner consumer; the "
                "actor kind selects the builder, remove it")
        if self.phase6_wiring_status is not None or \
                self.phase6_drawn_by_current_actor is not None:
            raise ValueError(
                "look.phase6_wiring_status / "
                "phase6_drawn_by_current_actor are scaffolding, "
                "not declarations; remove them")
        # Rig v6 Phase 2 guards (also mirrored in verify_claims for
        # raw specs and in scene_runner for hand-edited packages).
        self.black_hole_jets = check_active_jet_names(
            self.black_hole_jets, "black_hole_jets")
        self.black_hole_dust_torus = check_active_jet_names(
            self.black_hole_dust_torus, "black_hole_dust_torus")
        if self.black_hole_jets and not self.black_hole_jets_citation.strip():
            raise ValueError(
                "look.black_hole_jets needs look.black_hole_jets_citation: "
                "jets are cited active-AGN physics, not decoration (D6)")
        if self.pulsar_beams and not self.pulsar_beams_citation.strip():
            raise ValueError(
                "look.pulsar_beams needs look.pulsar_beams_citation: "
                "beams are cited pulsar physics, not decoration (D6)")
        # Rig v6 Phase 6 guards (T6.2/T6.3/T6.6), mirrored raw in
        # verify_claims.check_phase6_guards and in the runner.
        if self.phase6_disc_strands is not None:
            if self.phase6_spin_a_star is None or \
                    self.phase6_spin_status is None:
                raise ValueError(
                    "look.phase6_disc_strands needs "
                    "phase6_spin_a_star and phase6_spin_status: an "
                    "animated disc declares its spin (T6.2)")
        if (self.phase6_spin_a_star is None) != \
                (self.phase6_spin_status is None):
            raise ValueError(
                "look.phase6_spin_a_star and phase6_spin_status "
                "declare together (T6.2)")
        orders = self.phase6_geodesic_orders
        if orders:
            if sorted(set(orders)) != sorted(orders) or \
                    any(o < 0 or o > 3 for o in orders):
                raise ValueError(
                    "look.phase6_geodesic_orders must be unique "
                    f"winding orders in 0..3, got {orders}")
            if self.phase6_spin_a_star is None:
                raise ValueError(
                    "look.phase6_geodesic_orders needs the declared "
                    "spin (phase6_spin_a_star/status, T6.2/T6.3)")
        fw_start, fw_end = (self.phase6_field_width_start_rs,
                            self.phase6_field_width_end_rs)
        if (fw_start is None) != (fw_end is None):
            raise ValueError(
                "look.phase6_field_width_start_rs and "
                "phase6_field_width_end_rs declare together")
        if fw_start is not None and fw_end is not None and \
                not fw_start > fw_end:
            raise ValueError(
                "look.phase6_field_width_start_rs must exceed "
                "phase6_field_width_end_rs (the shot zooms in)")
        if self.phase6_pulsar_magnetosphere:
            if self.phase6_period_s is None:
                raise ValueError(
                    "look.phase6_pulsar_magnetosphere needs "
                    "phase6_period_s (T6.6)")
            true_hz = 1.0 / float(self.phase6_period_s)
            visual = self.phase6_visual_rev_per_sec
            if true_hz > 5.0:
                if self.phase6_spin_mode != "damped_visual" or \
                        visual is None or visual >= true_hz:
                    raise ValueError(
                        f"pulsar spin {true_hz:g} Hz above 5 Hz must "
                        "declare phase6_spin_mode damped_visual with "
                        "a slower phase6_visual_rev_per_sec (T6.6)")
            if visual is not None and visual > 5.0:
                raise ValueError(
                    "look.phase6_visual_rev_per_sec exceeds fps/6 "
                    "at 30 fps; the sweep would strobe (T6.6)")
            if self.phase6_closed_loops is not None and \
                    self.phase6_closed_loops != PHASE6_PULSAR_CLOSED_LOOPS:
                raise ValueError(
                    "look.phase6_closed_loops must be "
                    f"{PHASE6_PULSAR_CLOSED_LOOPS}, the count "
                    "morphology.build_pulsar_magnetosphere draws")
            if self.phase6_open_lines is not None and \
                    self.phase6_open_lines != PHASE6_PULSAR_OPEN_LINES:
                raise ValueError(
                    "look.phase6_open_lines must be "
                    f"{PHASE6_PULSAR_OPEN_LINES}, the count "
                    "morphology.build_pulsar_magnetosphere draws")
        return self

    @field_validator("bg_hex")
    @classmethod
    def check_bg_hex(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class FrameSpec(BaseModel):
    """Reference frame and spin-display policy (Option 2B co-rotating badge & spin damping)."""

    kind: Literal["inertial", "corotating"] = "inertial"
    coord_frame: Literal["icrf", "ecliptic"] = "icrf"
    primary: str = "Sun"
    secondary: str = "Earth"
    origin_mode: Literal["primary", "secondary", "barycenter"] = "primary"
    blend_start_sec: float | None = Field(default=None, ge=0.0)
    blend_end_sec: float | None = Field(default=None, ge=0.0)
    badge_text: str | None = None
    spin_mode: Literal["true", "damped_visual"] = "true"
    damped_spin_rev_per_sec: float = Field(default=0.15, gt=0.0, le=2.0)

    @model_validator(mode="after")
    def validate_frame_spec(self) -> FrameSpec:
        if self.blend_start_sec is not None and self.blend_end_sec is not None:
            if self.blend_end_sec < self.blend_start_sec:
                raise ValueError("frame.blend_end_sec must be >= frame.blend_start_sec")
        if self.kind == "corotating" and self.badge_text is None:
            self.badge_text = f"FRAME: {self.secondary.strip().upper()} CO-ROTATING"
        return self


class TimelineSpec(BaseModel):
    """Explicit timeline kind replacing fake rate_yr_per_sec workarounds on v2 specs."""

    kind: Literal[
        "integrated_clock",
        "calendar_utc",
        "parameter_sweep",
        "static_comparison",
    ] = "integrated_clock"
    start_yr: float = 0.0
    clock_schedule: list[ClockKnot] = Field(default_factory=list)
    start_utc: str | None = None
    end_utc: str | None = None
    param_name: str | None = None
    param_start: float | None = None
    param_end: float | None = None
    label: str = ""

    @model_validator(mode="after")
    def validate_timeline(self) -> TimelineSpec:
        if self.kind == "integrated_clock" and self.clock_schedule:
            if self.clock_schedule[0].t_sec > 0.0:
                raise ValueError("timeline.clock_schedule must start at t_sec = 0.0")
            for idx in range(len(self.clock_schedule) - 1):
                if self.clock_schedule[idx + 1].t_sec < self.clock_schedule[idx].t_sec:
                    raise ValueError("timeline.clock_schedule t_sec must be sorted ascending")
        return self


class EphemerisBodiesActorSpec(BaseModel):
    """JPL DE421/DE440s ephemeris-driven bodies."""

    kind: Literal["ephemeris_bodies"]
    id: str = Field(min_length=1)
    bodies: list[str] = Field(min_length=1)
    kernel: Literal["de421", "de440s"] = "de440s"
    epoch_jd: float = 2451545.0
    orientation: Literal["static", "iau_2018"] = "static"
    spin_mode: Literal["true", "damped_visual"] | None = None
    # Rig v6 Phase 6 P6.2: comparative_lineup stages the bodies in
    # the spin-race lineup (script_shapes.comparative_lineup rows
    # baked as truth, phase6_builders.build_comparative_lineup in
    # the runner) instead of heliocentric ephemeris positions.
    # Rig v7 Phase 4: vertical_solar_stack stages Sun through
    # Neptune down the left column for stacked_infographic_v1.
    layout_mode: Literal["comparative_lineup", "vertical_solar_stack"] | None = None
    trails: bool = True
    trail_px: float = Field(default=3.2, gt=0.0, le=20.0)
    radii_units: dict[str, float] = Field(default_factory=dict)
    colors: dict[str, str] = Field(default_factory=dict)
    # Rig v7 Phase 3 relative-frame trail: every other body also
    # trails r_body(t) - r_frame(t) at trail_frame_scale display
    # scale (Venus from Earth draws the five-loop rosette).
    trail_frame_body: str | None = None
    trail_frame_scale: float = Field(default=1.0, gt=0.0)


class KeplerBodiesActorSpec(BaseModel):
    """Keplerian bodies defined by explicit elements or catalogue lookup."""

    kind: Literal["kepler_bodies"]
    id: str = Field(min_length=1)
    bodies: list[dict[str, Any]] = Field(min_length=1)
    epoch_jd: float = 2451545.0
    trails: bool = True
    trail_px: float = Field(default=3.0, gt=0.0, le=20.0)
    trail_frame_body: str | None = None
    trail_frame_scale: float = Field(default=1.0, gt=0.0)


class PulsarPerturberSpec(BaseModel):
    """Declarative pulsar perturber inside an nbody_group (Phase 4).

    Heliocentric state at the actor epoch; the bake appends it as a
    real integrated body. The flyby is invented, so hypothetical
    must be true and card1_text must say so: there is no declaration
    for a real catalogue pulsar approaching the Solar System. The
    physics and ATNF pin live in sim_core.pulsar_perturber.
    """

    name: str = Field(default="Pulsar", min_length=1)
    mass_msun: float = Field(ge=0.5, le=3.0)
    pos_au: tuple[float, float, float]
    vel_au_yr: tuple[float, float, float]
    hypothetical: Literal[True] = True
    card1_text: str = Field(min_length=1)
    tracked_bodies: list[str] = Field(min_length=1)
    radius_units: float = Field(default=0.30, gt=0.0)
    color_hex: str = "#A8E6CF"

    @model_validator(mode="after")
    def validate_perturber(self) -> PulsarPerturberSpec:
        import math as _math

        for field_name, vec in (("pos_au", self.pos_au),
                                ("vel_au_yr", self.vel_au_yr)):
            if not all(_math.isfinite(v) for v in vec):
                raise ValueError(f"perturber {field_name} must be finite")
            if _math.sqrt(sum(v * v for v in vec)) <= 0.0:
                raise ValueError(f"perturber {field_name} must be non-zero")
        if not re.search(r"\bhypothetical\b", self.card1_text,
                         re.IGNORECASE):
            raise ValueError(
                "perturber card1_text must contain the word "
                "'Hypothetical' (Rig v6 Phase 4: hypothetical stated "
                "on Card 1)")
        tracked = [str(b).strip() for b in self.tracked_bodies]
        if any(not b for b in tracked):
            raise ValueError("perturber tracked_bodies must not be blank")
        lowered = [b.lower() for b in tracked]
        if len(set(lowered)) != len(lowered):
            raise ValueError("perturber tracked_bodies must be unique")
        if "sun" in lowered or self.name.strip().lower() in lowered:
            raise ValueError(
                "perturber tracked_bodies must not include the Sun or "
                "the perturber itself")
        self.tracked_bodies = tracked
        if not _HEX_COLOR_RE.match(self.color_hex):
            raise ValueError(f"Invalid hex color '{self.color_hex}'")
        return self


class NBodyGroupActorSpec(BaseModel):
    """Self-consistent N-body integrated solar/planetary/small-body group."""

    kind: Literal["nbody_group"]
    id: str = Field(min_length=1)
    bodies: list[str] = Field(default_factory=list)
    kernel: Literal["de421", "de440s"] = "de440s"
    epoch_jd: float = 2451545.0
    method: Literal[
        "verlet",
        "yoshida4",
        "ias15",
        "dop853",
        "rebound",
        "rebound_ias15",
        "mercurius",
        "whfast",
    ] = "yoshida4"
    max_dt_yr: float = Field(default=1.0 / 365.25, gt=0.0)
    rtol: float = Field(default=1e-12, gt=0.0)
    atol: float = Field(default=1e-14, gt=0.0)
    primary_physics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    trails: bool = True
    extra_bodies: list[dict[str, Any]] = Field(default_factory=list)
    # Rig v6 Phase 4 part A: absent means the group integrates exactly
    # as before. Present appends the perturber and records escape
    # truth (eccentricity series, live/cumulative escape counters).
    perturber: PulsarPerturberSpec | None = None
    # Rig v6 Phase 6 P6.4: ensemble declaration. Present means the
    # group is the selected seed of a committed ensemble ledger:
    # extra_bodies carry the masses, the bake seeds initial
    # conditions from sim_core.ensemble and records the base rate
    # (T6.4). No Sun is prepended for an ensemble group.
    ensemble: EnsembleSpec | None = None


class ParticleSwarmActorSpec(BaseModel):
    """Seeded particle ensemble around a parent body (Option 1B)."""

    kind: Literal["particle_swarm"]
    id: str = Field(min_length=1)
    count: int = Field(default=500, ge=1, le=200000)
    seed: int = 42
    parent_body: str = "Sun"
    secondary_body: str | None = None
    massive_bodies: list[str] = Field(default_factory=list)
    distribution: Literal[
        "roche_ellipsoid",
        "tidal_envelope",
        "resonant_belt",
        "lagrange",
        "shell",
        "ring",
        # Rig v6 Phase 4: debris stream along the parent body's
        # orbit (Geminids/Perseids/Quadrantids seasonal template).
        "meteor_stream",
    ] = "ring"
    inner_radius_units: float = Field(default=1.0, gt=0.0)
    outer_radius_units: float = Field(default=2.0, gt=0.0)
    color_hex: str = "#FFD27D"
    point_radius: float = Field(default=0.035, gt=0.0)
    emission_strength: float = Field(default=2.0, ge=0.0)
    radius_au: float = Field(default=0.05, gt=0.0)
    stretch: float = Field(default=4.0, gt=0.0)
    dispersion: float = Field(default=0.02, ge=0.0)
    a_center_au: float | None = Field(default=None, gt=0.0)
    a_rel_width: float = Field(default=0.05, ge=0.0)
    e_min: float | None = Field(default=None, ge=0.0, lt=1.0)
    e_max: float | None = Field(default=None, ge=0.0, lt=1.0)
    incl_max_deg: float = Field(default=8.0, ge=0.0, le=180.0)
    q_min_au: float | None = Field(default=None, gt=0.0)
    q_max_au: float | None = Field(default=None, gt=0.0)
    lagrange_side: Literal[1, -1] = 1
    spread_frac: float = Field(default=0.03, gt=0.0)
    softening_au: float = Field(default=0.0, ge=0.0)
    substeps_per_interval: int = Field(default=8, ge=1, le=256)
    method: Literal["ias15", "dop853"] = "dop853"
    pos_dtype: Literal["float16", "float32"] = "float32"
    # Rig v6 Phase 4 seasonal declaration. Required exactly when
    # distribution is meteor_stream: the stream's published shower
    # numbers travel with the actor, not in card text alone.
    meteor_stream: MeteorStreamSpec | None = None
    # Rig v6 Phase 6 P6.4 declarations: horizon capture sink with
    # dual counters (T6.5), and the Roche-breach tidal stream
    # trigger with t^-5/3 fallback. The bake computes both from
    # sim_core.capture / sim_core.tidal_disruption.
    capture: CaptureSpec | None = None
    tidal_disruption: TidalDisruptionSpec | None = None

    @model_validator(mode="after")
    def check_meteor_stream_declaration(self) -> ParticleSwarmActorSpec:
        if self.distribution == "meteor_stream" and self.meteor_stream is None:
            raise ValueError(
                f"particle_swarm[{self.id}] distribution meteor_stream "
                "needs a meteor_stream declaration (shower, parent, "
                "peak, ZHR, speed, radiant, citation)")
        if self.meteor_stream is not None and \
                self.distribution != "meteor_stream":
            raise ValueError(
                f"particle_swarm[{self.id}] declares meteor_stream "
                f"but distribution is {self.distribution!r}; the "
                "declaration and the drawn stream must agree")
        if self.distribution == "ring" and (
                self.capture is not None
                or self.tidal_disruption is not None):
            raise ValueError(
                f"particle_swarm[{self.id}] distribution ring is not "
                "integrated, so capture / tidal_disruption would be "
                "recorded but never simulated; use another distribution")
        if self.capture is not None:
            if list(self.capture.counter_keys) != \
                    ["swallowed_count", "survived_count"]:
                raise ValueError(
                    f"particle_swarm[{self.id}] capture.counter_keys "
                    "must be [swallowed_count, survived_count] "
                    "(T6.5 dual counters)")
        if self.tidal_disruption is not None:
            td = self.tidal_disruption
            if abs(float(td.fallback_exponent) - (-5.0 / 3.0)) > 1e-3:
                raise ValueError(
                    f"particle_swarm[{self.id}] "
                    "tidal_disruption.fallback_exponent must be "
                    f"-5/3, got {td.fallback_exponent:g}")
            if td.visible_before_breach:
                raise ValueError(
                    f"particle_swarm[{self.id}] tidal stream must "
                    "not be visible before breach; it spawns at "
                    "t_breach")
            if td.count is not None and td.count != self.count:
                raise ValueError(
                    f"particle_swarm[{self.id}] "
                    f"tidal_disruption.count {td.count} disagrees "
                    f"with swarm count {self.count}")
            if td.seed is not None and td.seed != self.seed:
                raise ValueError(
                    f"particle_swarm[{self.id}] "
                    f"tidal_disruption.seed {td.seed} disagrees "
                    f"with swarm seed {self.seed}")
        return self


class SpacecraftSpec(BaseModel):
    """One pinned escape-state spacecraft in a star_field_6d actor.

    pinned_path is relative to the data directory, e.g.
    horizons_pinned/voyager1_escape.json. The record must carry a
    citation; sim_core.galactic_probes validates it at bake time.
    """

    name: str = Field(min_length=1)
    pinned_path: str = Field(min_length=1)
    radius_units: float = Field(default=0.16, gt=0.0)
    color_hex: str = "#FFD166"


class StarField6DActorSpec(BaseModel):
    """HYG v4.4 / Gaia DR3 6D stellar neighborhood and binary star actor."""

    kind: Literal["star_field_6d"]
    id: str = Field(min_length=1)
    tracked_stars: list[str] = Field(default_factory=list)
    r0_kpc: float = Field(default=8.178, gt=0.0)
    mag_limit: float = 6.5
    max_bg_stars: int = Field(default=900, ge=0, le=50000)
    source: Literal["hyg", "gaia_dr3"] = "hyg"
    binaries: list[str] = Field(default_factory=list)
    # Rig v7 Phase 3: pinned spacecraft integrated with the stars
    # in the Galactic potential (adaptive substepping), plus the
    # display declarations the runner needs for the combined body
    # list. Empty spacecraft keeps the legacy star-only bake.
    spacecraft: list[SpacecraftSpec] = Field(default_factory=list)
    radii_units: dict[str, float] = Field(default_factory=dict)
    colors: dict[str, str] = Field(default_factory=dict)
    trails: bool = True
    trail_px: float = Field(default=2.6, gt=0.0, le=20.0)
    encounter_span_yr: float = Field(default=120000.0, gt=0.0)


class PotentialSheetActorSpec(BaseModel):
    """Composable gravity potential sheet layer."""

    kind: Literal["potential_sheet"]
    id: str = Field(min_length=1)
    palette: Literal["matte_grey", "observatory_dark", "neon"] = "matte_grey"
    grid_lines: bool = True
    contour_lines: bool = True
    grid_res: int = Field(default=384, ge=64, le=640)
    half_extent_units: float = Field(default=95.0, gt=5.0)
    wells: list[dict[str, Any]] = Field(default_factory=list)


class ReferenceGeometryActorSpec(BaseModel):
    """Schematic Geometry-Nodes reference rings, Hill spheres, sectors, and struts."""

    kind: Literal["reference_geometry"]
    id: str = Field(min_length=1)
    geom_type: Literal[
        "circle",
        "dashed_circle",
        "ring_plane",
        "hill_sphere",
        "swept_sector",
        "connector_strut",
        "slope_tangent",
        "synodic_chord_web",
    ]
    center_body: str | None = None
    target_body: str | None = None
    radius_units: float = Field(default=1.0, gt=0.0)
    color_hex: str = "#4CC9F0"
    alpha: float = Field(default=0.35, ge=0.0, le=1.0)
    dash_length: float = Field(default=0.5, gt=0.0)
    gap_length: float = Field(default=0.35, gt=0.0)
    angle_start_deg: float = 0.0
    angle_end_deg: float = 90.0
    label: str = ""
    # Rig v7 Phase 3 synodic_chord_web: stamp a persistent
    # center_body-to-target_body chord every chord_interval_days.
    # kernel/epoch_jd let the bake scan the ephemeris daily for
    # exact inferior-conjunction minima; without them conjunctions
    # resolve on the frame grid.
    chord_interval_days: float = Field(default=6.0, gt=0.0)
    kernel: Literal["de421", "de440s"] | None = None
    epoch_jd: float | None = None


class BodyVectorsActorSpec(BaseModel):
    """3D body vector arrows (spin poles, meridians, subsolar vectors, sight lines)."""

    kind: Literal["body_vectors"]
    id: str = Field(min_length=1)
    body: str = Field(min_length=1)
    vector_kind: Literal["spin_pole", "meridian", "subsolar", "sight_line", "velocity", "custom"] = "spin_pole"
    length_units: float = Field(default=1.5, gt=0.0)
    color_hex: str = "#4CC9F0"
    target_body: str | None = None
    custom_vec: tuple[float, float, float] | None = None
    label: str = ""


class ClaimSpec(BaseModel):
    """One packaging claim checked against baked truth by Gate A2."""

    label: str = Field(min_length=1)
    truth_key: str = Field(min_length=1)
    expected: float
    tol: float = Field(default=0.0, ge=0.0)
    text: str = ""


class PackagingSpec(BaseModel):
    """Title and claim packaging (Rig v3, D10)."""

    title: str = ""
    topic_class: str = ""
    # Rig v6 Phase 2: an awe film is declared, not inferred. It is
    # the only class allowed look.star_glare.
    awe_film: bool = False
    # YouTube "altered or synthetic" disclosure. None keeps it on;
    # false is an explicit human decision for a rig-only film.
    youtube_ai_synthetic_scene: bool | None = None
    is_news_peg: bool = False
    peg_lag_hours: float | None = None
    series_id: str = ""
    claims: list[ClaimSpec] = Field(default_factory=list)
    # Rig v6 Phase 1 script contract (hard gate in verify_claims
    # for opted-in and camera.shot films).
    script_contract: Literal["", "v6"] = ""
    hero_object: str = ""
    hero_number: float | list[float] | None = None
    comparison: bool = False
    time_compression: dict[str, Any] = Field(default_factory=dict)
    # Rig v6 Phase 4 hypothetical declaration. True means the film
    # stages an invented encounter: Card 1 must carry the word
    # "Hypothetical" (Gate A2 guard), and hypothetical_basis states
    # in one place what is invented and what is typical/measured.
    hypothetical: bool = False
    hypothetical_basis: str = ""
    # Rig v6 Phase 6 P6.2: script shape, caption essay (T6.7) and
    # calendar peg declarations. The spin-race proof carries its
    # shape under scale_map.phase6 today; packaging is the
    # canonical home and both are validated the same way.
    script_shape: ScriptShapeSpec | None = None
    caption_essay: CaptionEssaySpec | None = None
    calendar_peg: CalendarPegSpec | None = None


class HookOpeningSpec(BaseModel):
    """Hook-first opening construction (Rig v3 D1; Rig v8 W1.3 unresolved_question)."""

    mode: Literal["none", "payoff_frame_zero", "unresolved_question"] = "none"
    trail_preroll_yr: float = Field(default=0.0, ge=0.0)
    trail_preroll_sec: float = Field(default=0.0, ge=0.0)
    # Rig v8 W1.3 unresolved_question fields: Frame-0 asks an unresolved
    # question and withholds the answer/payoff until u >= reveal_u (>= 0.55).
    question: str = ""
    answer: str = ""
    reveal_u: float = Field(default=0.55, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_unresolved_question(self) -> HookOpeningSpec:
        if self.mode == "unresolved_question":
            q = (self.question or "").strip()
            a = (self.answer or "").strip()
            if not q:
                raise ValueError(
                    "hook_opening.mode 'unresolved_question' requires non-empty "
                    "hook_opening.question for frame 0"
                )
            if not a:
                raise ValueError(
                    "hook_opening.mode 'unresolved_question' requires non-empty "
                    "hook_opening.answer (withheld until reveal_u >= 0.55)"
                )
            if float(self.reveal_u) < 0.55 - 1e-9:
                raise ValueError(
                    f"hook_opening.reveal_u must be >= 0.55 for unresolved_question, "
                    f"got {self.reveal_u}"
                )
            if a.lower() in q.lower():
                raise ValueError(
                    "hook_opening.question must not spoil hook_opening.answer at frame 0"
                )
        return self


class LoopSpec(BaseModel):
    """Seamless periodic loop request (Rig v3 Phase 2)."""

    seamless: bool = False


class TrajectoryBodiesActorSpec(BaseModel):
    """Universal conic and pinned Horizons trajectory bodies (Phase 5)."""

    kind: Literal["trajectory_bodies"]
    id: str = Field(min_length=1)
    bodies: list[dict[str, Any]] = Field(min_length=1)
    trails: bool = True
    trail_px: float = Field(default=3.0, gt=0.0, le=20.0)


class CurveCloudActorSpec(BaseModel):
    """Instanced multi-ring and data-curve actor (Phase 5)."""

    kind: Literal["curve_cloud"]
    id: str = Field(min_length=1)
    curves: list[dict[str, Any]] = Field(min_length=1)
    color_hex: str = "#4CC9F0"


class FovFrameActorSpec(BaseModel):
    """Credited telescope image at true angular field of view (Phase 5)."""

    kind: Literal["fov_frame"]
    id: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    fov_deg: float = Field(gt=0.0, le=180.0)
    agency: str = Field(min_length=1)
    instrument: str = Field(min_length=1)
    credit: str = Field(min_length=1)


class ElectronOrbitalActorSpec(BaseModel):
    """Hydrogen orbital cloud, morphing through (n, l, m) states."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["electron_orbital"]
    id: str = Field(min_length=1)
    states: list[tuple[int, int, int]] = Field(min_length=1, max_length=8)
    radius_units: float = Field(default=3.0, gt=0.0)
    # Share of the film spent morphing between states.
    morph_frac: float = Field(default=0.45, gt=0.0, lt=1.0)
    resolution: int = Field(default=96, ge=32, le=192)
    emission_gain: float = Field(default=1.0, gt=0.0, le=50.0)
    # Lobe colours for the two signs of the wavefunction.
    color_positive: str = Field(default="#FFB45E", pattern=r"^#[0-9A-Fa-f]{6}$")
    color_negative: str = Field(default="#4CC9F0", pattern=r"^#[0-9A-Fa-f]{6}$")

    @field_validator("states")
    @classmethod
    def _valid_states(cls, v: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        from sim_core.orbitals import check_state

        return [check_state(state) for state in v]


class KerrFallSpec(BaseModel):
    """Free fall into the hole, taking over from the authored keyframes."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(gt=0.0)
    # Seconds for the inward speed to ramp from hovering to free fall.
    ease_sec: float = Field(default=3.0, ge=0.5, le=10.0)
    # Stop just outside the horizon, as a multiple of its radius.
    stop_horizon_factor: float = Field(default=1.03, ge=1.02, le=3.0)
    fade_out_sec: float = Field(default=0.6, ge=0.0, le=3.0)


class KerrBlackHoleActorSpec(BaseModel):
    """Ray-traced spinning black hole seen by an exact local observer.

    Camera keyframe ``dist`` is in gravitational radii and needs
    ``fov_x_deg`` on every keyframe. Mass comes from the pinned catalogue.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["kerr_black_hole"]
    id: str = Field(min_length=1)
    name: str = "TON 618"
    spin_a_star: float = Field(ge=0.0, le=0.998)
    spin_status: Literal["assumed_model", "measured"]
    disk_outer_rg: float = Field(default=24.0, gt=6.0, le=60.0)
    disk_exposure: float = Field(default=1.3, gt=0.0, le=10.0)
    star_exposure: float = Field(default=2.5, ge=0.0, le=20.0)
    disk_coherence_m: float = Field(default=60.0, ge=10.0, le=500.0)
    bloom: float = Field(default=0.16, ge=0.0, le=1.0)
    # Shutter samples per frame: anti-aliasing and motion blur together.
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)
    fall: KerrFallSpec | None = None


class ZoomLadderActorSpec(BaseModel):
    """One zoom from Earth out to a black hole, all at one true scale.

    Camera keyframe ``dist`` is the width of the screen in kilometres,
    measured through the centre of the picture. Every object is drawn from
    that one number, so sizes and the on-screen counter cannot disagree.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["zoom_ladder"]
    id: str = Field(min_length=1)
    black_hole: str = "TON 618"
    spin_a_star: float = Field(ge=0.0, le=0.998)
    spin_status: Literal["assumed_model", "measured"]
    # Date of the planet positions.
    epoch_jd: float = 2461397.5
    # The view re-centres from Earth to the Sun between these screen widths.
    recentre_km: tuple[float, float] = (2.0e7, 2.0e9)
    # Decorative stars thin out as the screen passes this width.
    stars_end_km: float = Field(default=6.0e10, gt=0.0)
    star_streaks: bool = True
    disk_outer_rg: float = Field(default=18.0, gt=6.0, le=60.0)
    disk_exposure: float = Field(default=1.3, gt=0.0, le=10.0)
    star_exposure: float = Field(default=2.5, ge=0.0, le=20.0)
    disk_coherence_m: float = Field(default=60.0, ge=10.0, le=500.0)
    # Disc time in units of GM/c^3 per film second.
    disk_m_per_sec: float = Field(default=6.0, ge=0.0, le=60.0)
    bloom: float = Field(default=0.16, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)


class SunVoyageActorSpec(BaseModel):
    """The Sun and its planets travelling around a particle Milky Way.

    The lap time, direction, wave period and planet plane are real. Sizes,
    planet orbits and wave height are enlarged, and the bake discloses that.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["sun_voyage"]
    id: str = Field(min_length=1)
    # (seconds, scene units per second) of the Sun along its path.
    speed_keys: list[tuple[float, float]] = Field(min_length=2)
    # How many times taller than life the Sun's rise and fall is drawn.
    wave_gain: float = Field(default=9.0, ge=1.0, le=20.0)
    star_count: int = Field(default=1_500_000, ge=10_000, le=6_000_000)
    # Length of trail that already exists at the first frame, scene units.
    preroll: float = Field(default=420.0, ge=0.0, le=3000.0)
    curtain: float = Field(default=1.0, ge=0.0, le=2.0)
    label_max_dist: float = Field(default=60.0, gt=0.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _speeds(self) -> "SunVoyageActorSpec":
        times = [k[0] for k in self.speed_keys]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("speed_keys times must ascend")
        if any(k[1] <= 0.0 for k in self.speed_keys):
            raise ValueError("speed_keys speeds must be positive")
        return self


class SantaSledActorSpec(BaseModel):
    """Santa's sled riding around a snowman at the centre of the galaxy.

    The sled, reindeer and snowman are imagined. The lap time, the order of the
    planets and the size of the Fermi bubbles are real. Camera targets are
    ``Sun``, ``Sled`` and ``Galactic centre``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["santa_sled"]
    id: str = Field(min_length=1)
    # (seconds, scene units per second) of the sled along its path.
    speed_keys: list[tuple[float, float]] = Field(min_length=2)
    # (seconds, size): the sled grows as the camera pulls back.
    scale_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    # (seconds, 0 to 1): 0 is the snowman, 1 the two real lobes.
    melt_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    # (seconds, 0 to 1): 1 is the real Sun and planets, 0 the sled and reindeer.
    real_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    # (seconds, 0 to 1): how far the snowman is still below the star snow.
    hide_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    wave_gain: float = Field(default=2.0, ge=1.0, le=20.0)
    star_count: int = Field(default=3_000_000, ge=10_000, le=6_000_000)
    preroll: float = Field(default=900.0, ge=0.0, le=3000.0)
    # Height of the snowman against the real bubbles. He grows to them as he melts.
    snowman_size: float = Field(default=1.0, gt=0.2, le=1.0)
    snow_reach: float = Field(default=34.0, gt=0.0, le=300.0)
    # How much sooner the snow goes dark on the side toward the camera.
    snow_front: float = Field(default=1.0, ge=1.0, le=20.0)
    lamp: float = Field(default=1.0, ge=0.0, le=10.0)
    sky_light: float = Field(default=0.55, ge=0.0, le=10.0)
    bubble_glow: float = Field(default=1.0, ge=0.0, le=10.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.3, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "SantaSledActorSpec":
        for name in ("speed_keys", "scale_keys", "melt_keys", "real_keys", "hide_keys"):
            keys = getattr(self, name)
            if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
                raise ValueError(f"{name} times must ascend")
        if any(k[1] <= 0.0 for k in [*self.speed_keys, *self.scale_keys]):
            raise ValueError("speed_keys and scale_keys values must be positive")
        if any(not 0.0 <= k[1] <= 1.0 for k in [
                *self.melt_keys, *self.real_keys, *self.hide_keys]):
            raise ValueError("melt_keys, real_keys and hide_keys values must be between 0 and 1")
        return self


class WellGridActorSpec(BaseModel):
    """Planets, stars and black holes resting in one stretched grid.

    The bodies, their order and their places are fixed in sim_core.well_grid.
    Camera targets are body names, or ``Grid`` for the whole sheet.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["well_grid"]
    id: str = Field(min_length=1)
    spin_a_star: float = Field(ge=0.0, le=0.998)
    spin_status: Literal["assumed_model", "measured"]
    disk_exposure: float = Field(default=1.3, gt=0.0, le=10.0)
    # Disc time in units of GM/c^3 per film second.
    disk_m_per_sec: float = Field(default=8.0, ge=0.0, le=60.0)
    spark_count: int = Field(default=60_000, ge=0, le=1_000_000)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.4, ge=0.0, le=1.0)


class KitOrbit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    around: str = Field(min_length=1)
    # Name of a real moon of Saturn: its orbit then comes from NASA/JPL's table.
    real: str = ""
    # Half the long axis when the orbit is an oval, and film seconds for one lap.
    radius: float | None = Field(default=None, gt=0.0)
    period_sec: float | None = Field(default=None, gt=0.5)
    phase_deg: float = 0.0
    tilt_deg: float = 0.0
    eccentricity: float = Field(default=0.0, ge=0.0, le=0.97)  # 0 is a circle
    near_deg: float = 0.0  # direction of the closest point, measured along the orbit
    turn_deg: float = 0.0  # turns the whole tilted orbit about the upright axis
    backward: bool = False

    @model_validator(mode="after")
    def _made_up_or_real(self) -> "KitOrbit":
        if bool(self.real) == bool(self.radius or self.period_sec) \
                or bool(self.radius) != bool(self.period_sec):
            raise ValueError("an orbit needs radius and period_sec, or the name of a real moon")
        return self


class KitTag(BaseModel):
    """A name that follows a body. At most three can show at once."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(default="", max_length=24)  # the body's name when empty
    note: str = Field(default="", max_length=32)  # a small second line
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)


class KitBelt(BaseModel):
    """A sparkling ring of dust and rock around one body, such as an asteroid belt."""

    model_config = ConfigDict(extra="forbid")

    around: str = Field(min_length=1)
    radius: tuple[float, float]
    thickness: float = Field(default=0.02, ge=0.0, le=0.5)  # share of the radius
    count: int = Field(default=60_000, ge=1000, le=400_000)
    period_sec: float = Field(default=60.0, gt=0.5)  # one lap at the inner edge
    tilt_deg: float = 0.0
    turn_deg: float = 0.0
    colour: tuple[float, float, float] = (1.0, 0.82, 0.58)
    brightness: float = Field(default=1.0, gt=0.0, le=10.0)

    @model_validator(mode="after")
    def _range(self) -> "KitBelt":
        if not 0.0 < self.radius[0] < self.radius[1]:
            raise ValueError("a belt's radius must go from small to large")
        return self


class KitSwarm(BaseModel):
    """Hundreds of small bodies around one body, each with its own trail.

    Their orbits are made up, within the ranges given, and the film says so.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    around: str = Field(min_length=1)
    # Every real moon of Saturn in this group, on its NASA/JPL orbit, instead of made-up ones.
    real: Literal["", "inner", "forward", "backward"] = ""
    count: int = Field(default=1, ge=1, le=600)
    radius: tuple[float, float] = (1.0, 1.0)
    period_sec: float = Field(default=0.0, ge=0.0)  # one lap at the inner edge; further is slower
    eccentricity: tuple[float, float] = (0.0, 0.0)
    tilt_deg: tuple[float, float] = (0.0, 5.0)
    backward_share: float = Field(default=0.0, ge=0.0, le=1.0)
    trail_sec: float = Field(default=4.0, ge=0.0, le=60.0)
    trail_laps: float = Field(default=0.3, ge=0.0, le=1.0)  # used instead for real orbits
    colour: tuple[float, float, float] = (0.75, 0.82, 1.0)
    brightness: float = Field(default=1.0, gt=0.0, le=5.0)
    show_sec: float = Field(default=0.0, ge=0.0)  # fades in from here
    seed: int = 1

    @model_validator(mode="after")
    def _ranges(self) -> "KitSwarm":
        if self.real:
            if self.model_fields_set & {"count", "radius", "period_sec", "eccentricity",
                                        "tilt_deg", "backward_share", "seed", "trail_sec"}:
                raise ValueError(f"{self.name}: real moons bring their own orbits; keep only "
                                 "name, around, real, trail_laps, colour, brightness, show_sec")
            return self
        if self.period_sec <= 0.5 or not {"count", "radius"} <= self.model_fields_set:
            raise ValueError(f"{self.name}: needs count, radius and period_sec above 0.5")
        for name in ("radius", "eccentricity", "tilt_deg"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{self.name}: {name} must go from small to large")
        if self.radius[0] <= 0.0 or not 0.0 <= self.eccentricity[0] <= self.eccentricity[1] <= 0.9:
            raise ValueError(f"{self.name}: radius must be above 0 and eccentricity 0 to 0.9")
        return self


class KitBody(BaseModel):
    """One ready-made body. Real values need a source."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    look: Literal["sun", "white_dwarf", "red_giant", "black_hole", "mercury", "venus",
                  "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "moon", "io",
                  "europa", "ganymede", "callisto", "enceladus", "titan", "point", "voyager"]
    colour: tuple[float, float, float] = (1.0, 1.0, 1.0)  # for look: point
    min_px: float = Field(default=0.0, ge=0.0, le=40.0)  # never drawn smaller, at 1080 wide
    radius: float = Field(gt=0.0)  # scene units; the horizon for a black hole
    at: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drift: tuple[float, float, float] = (0.0, 0.0, 0.0)  # scene units per second
    orbit: KitOrbit | None = None
    # With a galaxy: [kpc from its centre, degrees ahead of today's Sun]. The Sun is [8.277, 0].
    rides: tuple[float, float] | None = None
    # With dates: the name of a body in NASA/JPL's table of real places, such as Voyager 1.
    path: str = ""
    # With dates: [light-years from the Sun, ecliptic longitude, latitude] of a still star.
    sky: tuple[float, float, float] | None = None
    link: str = ""  # a dashed line to this body, to show the gap between the two
    trail_years: float = Field(default=0.0, ge=0.0, le=200.0)  # trail of a body with a path
    # look: voyager only. [[film second, pixels], ...]: radius of its dish on screen.
    show_px: list[tuple[float, float]] = Field(default_factory=list)
    trail_sec: float = Field(default=0.0, ge=0.0, le=60.0)
    ahead_sec: float = Field(default=0.0, ge=0.0, le=60.0)  # dashed path still to come
    trail_laps: float = Field(default=0.0, ge=0.0, le=1.0)  # the same two for real orbits
    ahead_laps: float = Field(default=0.0, ge=0.0, le=1.0)
    show_sec: float = Field(default=0.0, ge=0.0)  # it fades in from here
    hide_sec: float | None = Field(default=None, gt=0.0)  # and is gone by here
    tag: KitTag | None = None
    # Lean and turn of the planet and its rings, in the same angles as an orbit.
    axis_deg: tuple[float, float] | None = None
    well_depth: float = Field(default=1.0, ge=0.0, le=30.0)
    minor: bool = False  # allowed to stay small on screen
    real_radius_km: float | None = Field(default=None, gt=0.0)
    real_mass_suns: float | None = Field(default=None, gt=0.0)
    source: str = ""

    @model_validator(mode="after")
    def _sourced(self) -> "KitBody":
        if (self.real_radius_km or self.real_mass_suns) and not self.source.strip():
            raise ValueError(f"{self.name}: real values need a source")
        if self.tag and any(c.isdigit() for c in self.tag.note) and not self.source.strip():
            raise ValueError(f"{self.name}: a number in its tag needs a source")
        if self.tag and self.tag.end_sec is not None \
                and self.tag.end_sec <= self.tag.start_sec:
            raise ValueError(f"{self.name}: its tag ends before it starts")
        if self.sky and not self.source.strip():
            raise ValueError(f"{self.name}: its real distance needs a source")
        if bool(self.show_px) != (self.look == "voyager"):
            raise ValueError(f"{self.name}: show_px goes with look: voyager, and it needs one")
        if any(b[0] <= a[0] for a, b in zip(self.show_px, self.show_px[1:])) \
                or any(not 0.0 <= v <= 260.0 for _t, v in self.show_px):
            raise ValueError(f"{self.name}: show_px needs rising seconds and 0 to 260 pixels")
        return self


class KitShell(BaseModel):
    """A see-through bubble (``glow``) or a thick cloud of icy specks (``grains``)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    around: str = Field(min_length=1)
    look: Literal["glow", "grains"] = "glow"
    radius: tuple[float, float]  # AU when the scene has dates; a glow uses the outer one
    colour: tuple[float, float, float] = (0.25, 0.62, 1.0)
    brightness: float = Field(default=1.0, gt=0.0, le=10.0)
    count: int = Field(default=30_000, ge=1000, le=200_000)  # grains
    show_sec: float = Field(default=0.0, ge=0.0)
    hide_sec: float | None = Field(default=None, gt=0.0)
    pierced_by: str = ""  # a body with a path: the shell lights up where it breaks through

    @model_validator(mode="after")
    def _range(self) -> "KitShell":
        if not 0.0 < self.radius[0] <= self.radius[1]:
            raise ValueError(f"{self.name}: radius must go from small to large")
        return self


class KitGalaxy(BaseModel):
    """The Milky Way as a real object to fly around, with its measured warp and wave.

    One unit is 15 parsecs. Bodies take part with ``rides``.
    """

    model_config = ConfigDict(extra="forbid")

    warp: bool = True
    wave: bool = True
    height_gain: float = Field(default=5.0, ge=1.0, le=10.0)  # heights drawn this much taller
    # [start, end] seconds: open at true height, then stretch to height_gain. Guide lines
    # appear with the stretch.
    stretch_sec: tuple[float, float] | None = None
    tint_sec: tuple[float, float] | None = None  # crests and dips take their colours here
    myr_per_sec: float = Field(default=12.0, ge=0.0, le=100.0)  # million years a second
    lines: float = Field(default=0.5, ge=0.0, le=1.0)  # rings and spokes that show the shape
    tint: float = Field(default=0.6, ge=0.0, le=1.0)  # crests warm and bright, dips blue and dim
    star_count: int = Field(default=1_200_000, ge=100_000, le=3_000_000)
    brightness: float = Field(default=1.0, gt=0.0, le=5.0)


class KitSplit(BaseModel):
    """A second picture that slides in and shares the frame with the first."""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)  # to the end of the film when empty
    slide_sec: float = Field(default=1.2, ge=0.4, le=4.0)
    put: Literal["top", "bottom"] = "bottom"  # where the second picture goes
    then: Literal["first", "second"] = "first"  # which one fills the frame after end_sec
    labels: tuple[str, str] = ("", "")  # first picture, second picture
    keyframes: list[CameraKeyframe] = Field(min_length=2)  # the second picture's camera
    scene: dict[str, Any] = Field(default_factory=dict)  # what differs in the second picture

    @model_validator(mode="after")
    def _times(self) -> "KitSplit":
        if self.end_sec is not None and self.end_sec < self.start_sec + 2.0 * self.slide_sec + 1.5:
            raise ValueError("split: end_sec is too soon to see both pictures")
        if self.then == "second" and self.end_sec is None:
            raise ValueError("split: then: second needs an end_sec")
        if any(len(v) > 28 for v in self.labels):
            raise ValueError("split: labels must be 28 letters or fewer")
        if "split" in self.scene or "kind" in self.scene:
            raise ValueError("split: scene cannot hold another split or a kind")
        return self


class KitSceneActorSpec(BaseModel):
    """A scene built from ready-made parts. See VISUAL-KIT.md.

    Camera targets are body names or keys of ``points``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["kit_scene"]
    id: str = Field(min_length=1)
    bodies: list[KitBody] = Field(min_length=1, max_length=16)
    points: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    swarms: list[KitSwarm] = Field(default_factory=list, max_length=6)
    belts: list[KitBelt] = Field(default_factory=list, max_length=4)
    shells: list[KitShell] = Field(default_factory=list, max_length=4)
    # Real dates: [[film second, year], ...], for bodies with a path. Then the Sun sits at
    # the middle and every distance is real, units_per_au scene units to one AU.
    dates: list[tuple[float, float]] = Field(default_factory=list)
    units_per_au: float = Field(default=10.0, gt=0.0, le=1000.0)
    galaxy: KitGalaxy | None = None
    # Real orbits only: [film second, days that pass per second]. Smooth in between.
    clock: list[tuple[float, float]] = Field(default_factory=list)
    grid: bool = False
    # Draw trails as someone riding on this body would see them.
    trails_from: str = ""
    split: KitSplit | None = None
    backdrop: Literal["stars", "galaxy", "milky_way"] = "stars"
    # Direction of the band's bright centre around the scene, and its slant.
    milky_way_deg: tuple[float, float] = (330.0, 58.0)
    milky_way_level: float = Field(default=0.26, ge=0.0, le=2.0)
    studio_light: bool = False  # light planets from the upper left, not from a star
    spin_a_star: float = Field(default=0.6, ge=0.0, le=0.998)
    spin_status: Literal["assumed_model"] = "assumed_model"
    disk_exposure: float = Field(default=0.85, gt=0.0, le=10.0)
    disk_m_per_sec: float = Field(default=8.0, ge=0.0, le=60.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _links(self) -> "KitSceneActorSpec":
        names = [b.name.lower() for b in self.bodies]
        if len(set(names)) != len(names):
            raise ValueError("body names must be different")
        orbits = {b.name.lower(): b.orbit.around.lower() for b in self.bodies if b.orbit}
        for start, at in orbits.items():
            seen = {start}
            while True:
                if at not in names:
                    raise ValueError(f"{start} orbits {at}, which is not a body")
                if at in seen:
                    raise ValueError(f"{start} ends up orbiting itself")
                seen.add(at)
                if at not in orbits:
                    break
                at = orbits[at]
        if self.trails_from and (self.trails_from.lower() not in names or self.grid or self.clock):
            raise ValueError("trails_from must name a body, without grid or clock")
        self._dated(names)
        for b in self.bodies:
            if b.link and b.link.lower() not in names:
                raise ValueError(f"{b.name}: link must name a body")
        if self.split:
            self.second()  # its mistakes should show up now, not while drawing
        for s in self.swarms:
            if s.around.lower() not in names:
                raise ValueError(f"{s.name} circles {s.around}, which is not a body")
        for s in self.belts:
            if s.around.lower() not in names:
                raise ValueError(f"a belt circles {s.around}, which is not a body")
        if self.grid and (self.swarms or self.belts):
            raise ValueError("swarms and belts cannot be used on the grid")
        if self.grid and any(b.orbit and b.orbit.tilt_deg for b in self.bodies):
            raise ValueError("orbits on the grid must be flat (tilt_deg: 0)")
        if self.galaxy and (self.grid or self.backdrop == "galaxy"):
            raise ValueError("a galaxy to fly around cannot be used with grid or backdrop: galaxy")
        for b in self.bodies:
            if b.rides and (not self.galaxy or b.orbit or any(b.drift)):
                raise ValueError(f"{b.name}: rides needs a galaxy, and no orbit or drift")
            if b.rides and not 0.5 <= b.rides[0] <= 16.0:
                raise ValueError(f"{b.name}: rides must be 0.5 to 16 kpc from the centre")
        for span in (self.galaxy.stretch_sec, self.galaxy.tint_sec) if self.galaxy else ():
            if span and not 0.0 <= span[0] < span[1]:
                raise ValueError("galaxy: stretch_sec and tint_sec must be [start, later end]")
        homes = {s.around.lower() for s in self.swarms if s.real} | {
            b.orbit.around.lower() for b in self.bodies if b.orbit and b.orbit.real}
        if homes:
            home = next(b for b in self.bodies if b.name.lower() in homes)
            if len(homes) > 1 or not home.real_radius_km or home.orbit or any(home.drift):
                raise ValueError("real moons need one still planet with real_radius_km")
            if self.grid or len(self.clock) < 2 or any(d <= 0.0 for _t, d in self.clock) or any(
                    b[0] <= a[0] for a, b in zip(self.clock, self.clock[1:])):
                raise ValueError("real moons need a clock: rising [film second, days per second]")
        elif self.clock:
            raise ValueError("clock only works with real orbits")
        for b in self.bodies:
            if (b.trail_laps or b.ahead_laps) and not (b.orbit and b.orbit.real):
                raise ValueError(f"{b.name}: use trail_sec and ahead_sec, not laps")
            if (b.trail_sec or b.ahead_sec) and b.orbit and b.orbit.real:
                raise ValueError(f"{b.name}: use trail_laps and ahead_laps with a real orbit")
        return self

    def _dated(self, names: list[str]) -> None:
        from sim_core import solar_paths as sp

        for s in self.shells:
            if s.around.lower() not in names:
                raise ValueError(f"{s.name} is around {s.around}, which is not a body")
            if s.pierced_by and s.pierced_by.lower() not in [
                    b.name.lower() for b in self.bodies if b.path]:
                raise ValueError(f"{s.name}: pierced_by must name a body with a path")
        real = [b for b in self.bodies if b.path or b.sky]
        if not self.dates:
            if real:
                raise ValueError(f"{real[0].name}: path and sky need dates")
            return
        if len(self.dates) < 2 or any(
                b[0] <= a[0] or b[1] < a[1] for a, b in zip(self.dates, self.dates[1:])):
            raise ValueError("dates must rise: [[film second, year], ...]")
        if self.grid or self.clock or self.galaxy or self.swarms:
            raise ValueError("dates cannot be used with grid, clock, galaxy or swarms")
        for b in self.bodies:
            if b.orbit or b.rides or any(b.drift) or b.trail_sec or b.ahead_sec:
                raise ValueError(f"{b.name}: with dates, use path, sky or a still place")
            if b.path and b.sky:
                raise ValueError(f"{b.name}: use path or sky, not both")
            if b.path:
                if sp.known(b.path) is None:
                    raise ValueError(f"{b.path} is not in the table of real places: "
                                     + ", ".join(sp.table()["bodies"]))
                lo, hi = sp.span_years(b.path)
                if self.dates[0][1] < lo or self.dates[-1][1] > hi:
                    raise ValueError(f"{b.path}: real places run from {lo:.2f} to {hi:.2f}")

    def second(self) -> "KitSceneActorSpec":
        """The scene of the second picture: this one, with its own changes."""
        d = self.model_dump(mode="json", exclude={"split", "trails_from"})
        return KitSceneActorSpec.model_validate({**d, **self.split.scene})


class GalaxyMergerActorSpec(BaseModel):
    """The Milky Way and Andromeda falling together, as simulated test stars.

    Masses, tilts and the starting motion are fixed in sim_core.galaxy_merger.
    Camera targets are ``Sun``, ``Milky Way``, ``Andromeda`` and ``Midpoint``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["galaxy_merger"]
    id: str = Field(min_length=1)
    # (film seconds, billions of years from today).
    clock_keys: list[tuple[float, float]] = Field(min_length=2)
    star_count: int = Field(default=2_800_000, ge=20_000, le=6_000_000)
    # Fastest disc spin shown before the galaxies meet, million years a second.
    spin_cap: float = Field(default=60.0, gt=0.0, le=500.0)
    # (film seconds, value): Sun trail length in million years, size of the
    # Sun's marker, and brightness of the galaxies.
    trail_keys: list[tuple[float, float]] = Field(default=[(0.0, 120.0)], min_length=1)
    sun_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    exposure_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    # Colour strength of the galaxies; 1 leaves the star colours as they add up.
    colour: float = Field(default=1.0, ge=0.0, le=3.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "GalaxyMergerActorSpec":
        for name in ("clock_keys", "trail_keys", "sun_keys", "exposure_keys"):
            times = [k[0] for k in getattr(self, name)]
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError(f"{name} times must ascend")
        gyr = [k[1] for k in self.clock_keys]
        if gyr[0] != 0.0 or any(b <= a for a, b in zip(gyr, gyr[1:])):
            raise ValueError("clock_keys must start today (0) and always move forward")
        if not 6.5 <= gyr[-1] <= 8.5:
            raise ValueError("clock_keys must end after the merger, by 8.5 billion years")
        return self


class StarOrbitsActorSpec(BaseModel):
    """Stars on their measured orbits around Sagittarius A*, one unit per AU.

    The orbits are fixed in sim_core.star_orbits. Camera targets are
    ``Centre``, any star name such as ``S2``, and ``S2 pass``, a point
    between S2 and the centre.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["star_orbits"]
    id: str = Field(min_length=1)
    # (film seconds, years per film second), and when S2's closest pass lands.
    rate_keys: list[tuple[float, float]] = Field(min_length=2)
    closest_sec: float = Field(gt=0.0)
    # (film seconds, value): share of a lap each trail covers, then brightness
    # of the other trails, the other stars, S2 with its trail, the black hole
    # and the decorative specks.
    trail_keys: list[tuple[float, float]] = Field(min_length=1)
    hero_trail_keys: list[tuple[float, float]] = Field(min_length=1)
    others_keys: list[tuple[float, float]] = Field(min_length=1)
    star_keys: list[tuple[float, float]] = Field(min_length=1)
    hero_keys: list[tuple[float, float]] = Field(min_length=1)
    hole_keys: list[tuple[float, float]] = Field(min_length=1)
    speck_keys: list[tuple[float, float]] = Field(min_length=1)
    speck_count: int = Field(default=2600, ge=0, le=20_000)
    spin_a_star: float = Field(default=0.6, ge=0.0, le=0.99)
    spin_status: Literal["assumed_model", "measured"] = "assumed_model"
    disk_exposure: float = Field(default=0.85, gt=0.0, le=5.0)
    disk_m_per_sec: float = Field(default=6.0, ge=0.0, le=60.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "StarOrbitsActorSpec":
        for name in ("rate_keys", "trail_keys", "hero_trail_keys", "others_keys",
                     "star_keys", "hero_keys", "hole_keys", "speck_keys"):
            keys = getattr(self, name)
            if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
                raise ValueError(f"{name} times must ascend")
            if any(k[1] < 0.0 for k in keys):
                raise ValueError(f"{name} values cannot be negative")
        if any(k[1] <= 0.0 for k in self.rate_keys):
            raise ValueError("rate_keys must always move time forward")
        if any(k[1] > 1.0 for k in (*self.trail_keys, *self.hero_trail_keys)):
            raise ValueError("a trail covers at most one lap (1.0)")
        return self


class TornStarActorSpec(BaseModel):
    """A Sun-like star torn apart by a million-Sun black hole.

    The orbits are fixed in sim_core.torn_star. Camera targets are ``Star``
    (the middle of the star, or the path it would have flown), ``Stream`` (a
    point a little toward the hole from there) and ``Hole``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["torn_star"]
    id: str = Field(min_length=1)
    # (film seconds, scene time from closest pass)
    clock_keys: list[tuple[float, float]] = Field(min_length=2)
    particle_count: int = Field(default=1_600_000, ge=1_000_000, le=3_000_000)
    gas_gain: float = Field(default=0.12, gt=0.0, le=5.0)
    disc_turn: float = Field(default=2.0, ge=0.0, le=8.0)
    # (film seconds, brightness) of the decorative dust that streaks past.
    speck_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    flare_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    spin_a_star: float = Field(default=0.6, ge=0.0, le=0.99)
    spin_status: Literal["assumed_model", "measured"] = "assumed_model"
    disk_exposure: float = Field(default=0.85, ge=0.0, le=5.0)
    disk_m_per_sec: float = Field(default=6.0, ge=0.0, le=60.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.25, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "TornStarActorSpec":
        for name in ("clock_keys", "flare_keys", "speck_keys"):
            keys = getattr(self, name)
            if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
                raise ValueError(f"{name} times must ascend")
        if any(b[1] <= a[1] for a, b in zip(self.clock_keys, self.clock_keys[1:])):
            raise ValueError("clock_keys must always move time forward")
        return self


class CosmicWebActorSpec(BaseModel):
    """40,000 real galaxies, the streams between them, and the Milky Way in the middle.

    Places, the clock and the name tags are in sim_core.cosmic_web. Camera targets
    are ``Home``, ``Between`` (us and the Great Attractor), ``Supercluster`` and the crowds' names.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["cosmic_web"]
    id: str = Field(min_length=1)
    point_gain: float = Field(default=1.0, gt=0.0, le=20.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.22, ge=0.0, le=1.0)
    samples: int = Field(default=16, ge=1, le=64)
    shutter: float = Field(default=0.3, ge=0.0, le=1.0)


class FarFutureActorSpec(BaseModel):
    """Our galaxy's far future: two small galaxies, Andromeda, then the stretching of space.

    Facts, paths and film moments are in sim_core.far_future. Camera targets are
    ``Milky Way``, ``Andromeda`` and ``Midpoint``. Needs the real galaxy map.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["far_future"]
    id: str = Field(min_length=1)
    # (film seconds, billions of years from today).
    clock_keys: list[tuple[float, float]] = Field(min_length=2)
    star_count: int = Field(default=2_400_000, ge=20_000, le=6_000_000)
    small_star_count: int = Field(default=300_000, ge=2_000, le=1_000_000)
    # Fastest disc spin shown before Andromeda arrives, million years a second.
    spin_cap: float = Field(default=60.0, gt=0.0, le=500.0)
    exposure_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    colour: float = Field(default=1.6, ge=0.0, le=3.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.18, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "FarFutureActorSpec":
        for name in ("clock_keys", "exposure_keys"):
            times = [k[0] for k in getattr(self, name)]
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError(f"{name} times must ascend")
        gyr = [k[1] for k in self.clock_keys]
        if gyr[0] != 0.0 or any(b <= a for a, b in zip(gyr, gyr[1:])):
            raise ValueError("clock_keys must start today (0) and always move forward")
        if 7.0 not in gyr or not 80.0 <= gyr[-1] <= 110.0:
            raise ValueError("clock_keys need a key at 7 (the merged galaxy settled) and an end at 80 to 110")
        return self


class TrojanSwarmsActorSpec(BaseModel):
    """Every known Jupiter Trojan on its real orbit: rocks up close, points far off.

    Orbits and the clock are in sim_core.trojans. Camera targets are ``Swarm``
    (the middle of the leading swarm) and ``Sun``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["trojan_swarms"]
    id: str = Field(min_length=1)
    point_gain: float = Field(default=1.0, gt=0.0, le=20.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.22, ge=0.0, le=1.0)
    samples: int = Field(default=16, ge=1, le=64)
    shutter: float = Field(default=0.3, ge=0.0, le=1.0)


class StarRiverActorSpec(BaseModel):
    """The Sun, its planets and real neighbour stars, then the view from Earth.

    Places, speeds and the clock are in sim_core.star_river. Camera targets are
    ``Sun`` and ``Big Dipper``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["star_river"]
    id: str = Field(min_length=1)
    star_count: int = Field(default=2_000_000, ge=10_000, le=6_000_000)  # the model galaxy
    galaxy_drift: float = Field(default=9.0, ge=0.0, le=60.0)  # its units a second
    galaxy_gain: float = Field(default=0.75, ge=0.0, le=4.0)
    river_gain: float = Field(default=1.0, gt=0.0, le=20.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.2, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.3, ge=0.0, le=1.0)


class GasStrippingActorSpec(BaseModel):
    """A spiral loses its gas inside the Norma Cluster, then the whole swarm.

    The orbit, the clock and the gas are in sim_core.norma. Camera targets are
    ``Spiral``, ``Tail`` and ``Cluster``. Needs the 2MASS map in data/local-only.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["gas_stripping"]
    id: str = Field(min_length=1)
    star_count: int = Field(default=420000, ge=20000, le=3000000)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.20, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.4, ge=0.0, le=1.0)


class EarthLapsActorSpec(BaseModel):
    """Low over city lights into a sunrise, then a day of Space Station laps.

    The orbit and its clock are fixed in sim_core.earth_laps. Camera targets are
    ``Ahead`` (the horizon in front of the station) and ``Earth``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["earth_laps"]
    id: str = Field(min_length=1)
    light_gain: float = Field(default=2.2, gt=0.0, le=20.0)
    path_gain: float = Field(default=0.3, ge=0.0, le=5.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.22, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.3, ge=0.0, le=1.0)


class GroundFlightActorSpec(BaseModel):
    """From space down to real, mapped ground: Mars, the Moon or Pluto.

    The only camera target is ``Guide``, a point that glides along ``guide``:
    (second, east, north, up) in km from the site. Worlds are in sim_core.ground_flight_render.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ground_flight"]
    id: str = Field(min_length=1)
    world: Literal["mars_coprates", "moon_tycho", "pluto_norgay"]
    guide: list[tuple[float, float, float, float]] = Field(min_length=3)
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sun: tuple[float, float]
    exposure: float = Field(default=0.62, gt=0.0, le=10.0)
    bloom: float = Field(default=0.05, ge=0.0, le=1.0)
    samples: int = Field(default=16, ge=1, le=64)
    shutter: float = Field(default=0.28, ge=0.0, le=1.0)

    @field_validator("guide")
    @classmethod
    def in_order(cls, v: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("ground_flight.guide must be in order of time")
        return v


class RingFlightActorSpec(BaseModel):
    """From far above Saturn down between the ice boulders of its rings.

    The only camera target is ``Guide``, a point that glides along ``guide``: (second, away from
    Saturn, along the ring, north) in km from a spot inside the ring, ``ring_km`` from Saturn's centre.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ring_flight"]
    id: str = Field(min_length=1)
    guide: list[tuple[float, float, float, float]] = Field(min_length=3)
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_km: float = Field(default=0.01, gt=0.0)
    ring_km: float = Field(default=124_000.0, ge=92_000.0, le=136_000.0)
    sun: tuple[float, float]
    exposure: float = Field(default=0.6, gt=0.0, le=10.0)
    bloom: float = Field(default=0.06, ge=0.0, le=1.0)
    samples: int = Field(default=32, ge=1, le=96)
    shutter: float = Field(default=0.15, ge=0.0, le=1.0)

    @field_validator("guide")
    @classmethod
    def in_order(cls, v: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("ring_flight.guide must be in order of time")
        return v


class JupiterFallActorSpec(BaseModel):
    """From space into Jupiter's clouds and out below them.

    The only camera target is ``Guide``, a point that glides along ``guide``: (second, east, north, up)
    in km from ``site`` (latitude, longitude on the photo map) at the one-bar level.
    ``lightning``: (second, east, north, up, strength).
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["jupiter_fall"]
    id: str = Field(min_length=1)
    guide: list[tuple[float, float, float, float]] = Field(min_length=3)
    anchor: tuple[float, float, float] = (-10.0, 10.0, -20.0)
    near_km: float = Field(default=12.0, gt=0.0)
    site: tuple[float, float] = (-14.0, -62.0)
    sun: tuple[float, float]
    lightning: list[tuple[float, float, float, float, float]] = Field(default_factory=list)
    exposure: float = Field(default=0.7, gt=0.0, le=10.0)
    bloom: float = Field(default=0.06, ge=0.0, le=1.0)
    samples: int = Field(default=12, ge=1, le=64)
    shutter: float = Field(default=0.2, ge=0.0, le=1.0)

    @field_validator("guide")
    @classmethod
    def in_order(cls, v: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("jupiter_fall.guide must be in order of time")
        return v


class LavaFlightActorSpec(BaseModel):
    """From space down to the lava rivers of 55 Cancri e, on its dark side, and up into the sunrise.

    The ground is invented. The only camera target is ``Guide``, a point that glides along ``guide``:
    (second, east, north, up) in km from a spot on the ground. ``sun`` is the compass direction and
    height of the star's centre seen from that spot.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["lava_flight"]
    id: str = Field(min_length=1)
    guide: list[tuple[float, float, float, float]] = Field(min_length=3)
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_km: float = Field(default=10.0, gt=0.0)
    sun: tuple[float, float]
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.07, ge=0.0, le=1.0)
    samples: int = Field(default=24, ge=1, le=64)
    shutter: float = Field(default=0.25, ge=0.0, le=1.0)

    @field_validator("guide")
    @classmethod
    def in_order(cls, v: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("lava_flight.guide must be in order of time")
        return v


class StormFlightActorSpec(BaseModel):
    """From space down to the cloud tops of the blue planet HD 189733 b, and into flying glass.

    The only camera target is ``Guide``, a point that glides along ``guide``: (second, east, north, up)
    in km from a spot at the cloud tops. ``glass``: (second, how much glass flies). The wind blows east.
    ``world: two_suns`` is Kepler-16 b instead: ``sun_path`` is (second, compass, degrees up) and
    ``second_sun`` is (second, degrees right of the first, degrees above it, how brightly it lights the clouds).
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["storm_flight"]
    id: str = Field(min_length=1)
    guide: list[tuple[float, float, float, float]] = Field(min_length=3)
    anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    near_km: float = Field(default=20.0, gt=0.0)
    sun: tuple[float, float]
    glass: list[tuple[float, float]] = Field(default=[(0.0, 0.0), (1.0, 0.0)], min_length=2)
    world: Literal["glass", "two_suns"] = "glass"
    sun_path: list[tuple[float, float, float]] | None = None
    second_sun: list[tuple[float, float, float, float]] | None = None
    exposure: float = Field(default=0.8, gt=0.0, le=10.0)
    bloom: float = Field(default=0.07, ge=0.0, le=1.0)
    samples: int = Field(default=16, ge=1, le=64)
    shutter: float = Field(default=0.2, ge=0.0, le=1.0)

    @field_validator("guide", "glass", "sun_path", "second_sun")
    @classmethod
    def in_order(cls, v: list[tuple[float, ...]] | None) -> list[tuple[float, ...]] | None:
        if v and any(b[0] <= a[0] for a, b in zip(v, v[1:])):
            raise ValueError("storm_flight.guide, glass, sun_path and second_sun must be in order of time")
        return v

    @model_validator(mode="after")
    def suns_fit(self) -> "StormFlightActorSpec":
        if (self.world == "two_suns") != bool(self.second_sun):
            raise ValueError("storm_flight: second_sun goes with world two_suns, and only with it")
        return self


class SaturnRainActorSpec(BaseModel):
    """Saturn and its rings close up, with ice raining down magnetic field lines.

    Camera targets: ``Saturn``, ``Ring``, ``Inner edge`` and ``Rain``. The rings
    run out between the times in ``sim_core.saturn_rain.FADE``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["saturn_rain"]
    id: str = Field(min_length=1)
    particle_count: int = Field(default=400_000, ge=50_000, le=2_000_000)
    rain_gain: float = Field(default=0.12, ge=0.0, le=5.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.22, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)


class NeutronStarsActorSpec(BaseModel):
    """Two neutron stars spiral together, collide and throw out a glowing cloud.

    The motion is fixed in sim_core.neutron_stars: they touch at 14 s. The only
    camera target is ``Centre``.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["neutron_stars"]
    id: str = Field(min_length=1)
    particle_count: int = Field(default=1_400_000, ge=300_000, le=3_000_000)
    gas_gain: float = Field(default=0.05, gt=0.0, le=5.0)
    ripple_height: float = Field(default=0.55, ge=0.0, le=2.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.25, ge=0.0, le=1.0)
    samples: int = Field(default=8, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)


class RepeatBitesActorSpec(BaseModel):
    """A star that loses gas to a black hole on every lap, and survives.

    The orbits are fixed in sim_core.repeat_bites. Camera targets are ``Star``,
    ``Hole`` and ``Between`` (halfway from the hole to the star).
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["repeat_bites"]
    id: str = Field(min_length=1)
    # (film seconds, bite number from 0, scene time from that bite)
    clock_keys: list[tuple[float, int, float]] = Field(min_length=2)
    bites: int = Field(default=3, ge=1, le=6)
    particle_count: int = Field(default=1_500_000, ge=300_000, le=3_000_000)
    gas_gain: float = Field(default=0.06, gt=0.0, le=5.0)
    disc_turn: float = Field(default=2.0, ge=0.0, le=8.0)
    disc_blue: float = Field(default=0.85, ge=0.0, le=1.0)
    flare_gain: float = Field(default=1.6, ge=0.0, le=8.0)
    # (film seconds, brightness) of the decorative dust that streaks past.
    speck_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    spin_a_star: float = Field(default=0.6, ge=0.0, le=0.99)
    spin_status: Literal["assumed_model", "measured"] = "assumed_model"
    disk_exposure: float = Field(default=1.1, ge=0.0, le=5.0)
    disk_m_per_sec: float = Field(default=6.0, ge=0.0, le=60.0)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.25, ge=0.0, le=1.0)
    samples: int = Field(default=6, ge=1, le=64)
    shutter: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "RepeatBitesActorSpec":
        from sim_core.repeat_bites import LAP

        for name in ("clock_keys", "speck_keys"):
            keys = getattr(self, name)
            if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
                raise ValueError(f"{name} times must ascend")
        when = [k * LAP + v for _t, k, v in self.clock_keys]
        if any(b <= a for a, b in zip(when, when[1:])):
            raise ValueError("clock_keys must always move time forward")
        if any(k >= self.bites for _t, k, _v in self.clock_keys):
            raise ValueError("clock_keys reach a bite the gas was not made for: raise bites")
        if any(abs(v) > 0.5 * LAP for _t, _k, v in self.clock_keys):
            raise ValueError("clock_keys: give times from the nearest bite")
        return self


class PlanetBirthActorSpec(BaseModel):
    """A cloud that becomes a disc and then eight planets.

    The story is fixed in sim_core.planet_birth. Camera targets are ``Sun`` and
    the planets by name.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["planet_birth"]
    id: str = Field(min_length=1)
    # (film seconds, millions of years since the cloud began to fall)
    clock_keys: list[tuple[float, float]] = Field(min_length=2)
    grain_count: int = Field(default=1_200_000, ge=1_000_000, le=3_000_000)
    grain_gain: float = Field(default=0.10, gt=0.0, le=5.0)
    star_light: float = Field(default=1.0, ge=0.0, le=20.0)
    core_glow: float = Field(default=1.0, ge=0.0, le=20.0)
    sky_light: float = Field(default=1.0, ge=0.0, le=20.0)
    haze: float = Field(default=0.10, gt=0.0, le=5.0)
    # (film seconds, brightness) of the Milky Way behind, then of all the sky.
    band_keys: list[tuple[float, float]] = Field(default=[(0.0, 0.0)], min_length=1)
    star_keys: list[tuple[float, float]] = Field(default=[(0.0, 1.0)], min_length=1)
    exposure: float = Field(default=1.0, gt=0.0, le=10.0)
    bloom: float = Field(default=0.22, ge=0.0, le=1.0)
    samples: int = Field(default=5, ge=1, le=64)
    shutter: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _keys(self) -> "PlanetBirthActorSpec":
        for name in ("clock_keys", "star_keys", "band_keys"):
            keys = getattr(self, name)
            if any(b[0] <= a[0] for a, b in zip(keys, keys[1:])):
                raise ValueError(f"{name} times must ascend")
        if self.clock_keys[0][1] < 0.0 or any(
                b[1] < a[1] for a, b in zip(self.clock_keys, self.clock_keys[1:])):
            raise ValueError("clock_keys must never move time backward")
        return self


class CosmicStructureActorSpec(BaseModel):
    """Heliosphere, galactic structure, Local Group, Cosmic Web (Phase 3)."""

    kind: Literal["cosmic_structure"]
    id: str = Field(min_length=1)
    structure: Literal[
        "heliosphere_shell", "galactic_structure",
        "local_group_field", "cosmic_web_filament",
    ]
    visible_span_au: tuple[float, float] | None = None
    scene_radius: float = 12.0
    disclosure: str = ""


class ScaleJourneyActorSpec(BaseModel):
    """Continuous scale-journey ladder actor (Phase 4).

    staging side_by_side_arc (Rig v7 D8) stands adjacent rungs side
    by side on a shared horizon arc with 18-frame alpha
    cross-dissolves; concentric keeps the legacy origin stack with
    hide_render windows so pre-v7 fixtures stay intact.
    """

    kind: Literal["scale_journey"]
    id: str = Field(min_length=1)
    ladder: Literal["galaxies", "black_holes", "stars", "planets", "moons", "nebulae"]
    rungs: list[str] = Field(default_factory=list)
    home_reference: str = ""
    staging: Literal["concentric", "side_by_side_arc"] = "concentric"
    cross_dissolve_frames: int = Field(default=18, ge=1, le=60)


class SkyDomeSpec(BaseModel):
    """Observer sky-dome readout (Rig v4 F5.1, wired in Rig v5).

    The bake converts the target's heliocentric position to observer
    alt-az truth arrays that cards and claims read. ``epoch_jd`` or
    ``start_utc`` may be provided when the timeline has no calendar UTC
    window; otherwise the bake resolves the epoch from the baked ephemeris
    / N-body actors and fails loud if no epoch exists.
    """

    target: str = Field(min_length=1)
    lat_deg: float = Field(ge=-90.0, le=90.0)
    lon_deg: float = Field(ge=-180.0, le=180.0)
    epoch_jd: float | None = None
    start_utc: str | None = None


class MissionSegmentSpec(BaseModel):
    """One mission trajectory segment (Rig v4 F3.3, wired in Rig v5)."""

    label: str = Field(min_length=1)
    color_hex: str = "#4CC9F0"
    t_end_sec: float | None = Field(default=None, gt=0.0)



class InteriorActorSpec(BaseModel):
    """Planetary interior cutaway (Rig v5 Phase 3, Rig v6 Phase 3).

    Phase 3 declarations, all opt-in: solid_cutaway_walls draws real
    cross-section walls on the wedge cut, hero_world_texture puts
    the pinned surface mosaic on the outer shell, dem_slope_gain
    scales DEM normal-map slopes (1.0 neutral, disclosed in SCRIPT
    when not 1.0).
    """

    kind: Literal["interior"]
    id: str = Field(min_length=1)
    body: Literal["europa", "earth"] = "europa"
    wedge_deg: float = Field(default=105.0, ge=0.0, le=180.0)
    radius_units: float = Field(default=6.0, gt=0.0)
    solid_cutaway_walls: bool = False
    hero_world_texture: bool = False
    dem_slope_gain: float = Field(default=1.0, gt=0.0, le=DEM_SLOPE_GAIN_MAX)
    # Rig v6 Phase 6 P6.5: PREM g(r) vector field on the cutaway.
    vector_field: VectorFieldSpec | None = None


class EclipseActorSpec(BaseModel):
    """Analytic eclipse shadow cone (Rig v5 Phase 3, Rig v6 Phase 3).

    eclipse_umbra_track draws the umbra ground track on the hero
    Earth texture; hero_world_texture / dem_slope_gain as on the
    interior actor.
    """

    kind: Literal["eclipse"]
    id: str = Field(min_length=1)
    moon_distance_km: float = Field(default=384400.0, gt=0.0)
    sun_distance_km: float = Field(default=149597870.7, gt=0.0)
    eclipse_umbra_track: bool = False
    hero_world_texture: bool = False
    dem_slope_gain: float = Field(default=1.0, gt=0.0, le=DEM_SLOPE_GAIN_MAX)


class MagnetosphereActorSpec(BaseModel):
    """Shue 1998 magnetosphere (Rig v5 Phase 3, Rig v6 Phase 3).

    Phase 3 declarations, all opt-in: aurora_ovals, glowing
    dipole_loops, magnetopause_bow_edge, solar_wind_streaks, plus
    hero_world_texture / dem_slope_gain for the Earth at the centre.
    """

    kind: Literal["magnetosphere"]
    id: str = Field(min_length=1)
    density_cm3: float = Field(default=5.0, ge=0.0)
    speed_km_s: float = Field(default=400.0, ge=0.0)
    bz_nt: float = 0.0
    aurora_ovals: bool = False
    dipole_loops: bool = False
    magnetopause_bow_edge: bool = False
    solar_wind_streaks: bool = False
    hero_world_texture: bool = False
    dem_slope_gain: float = Field(default=1.0, gt=0.0, le=DEM_SLOPE_GAIN_MAX)


class LimbForegroundActorSpec(LimbForegroundSpec):
    """Limb foreground terrain patch actor (Rig v6 Phase 6 P6.1).

    The earthset proof declares the same block under
    scale_map.phase6.limb_foreground; either carrier bakes the
    same truth keys and actor record for the runner.
    """

    kind: Literal["limb_foreground"]
    id: str = Field(min_length=1)


class HorizonLandmarkActorSpec(HorizonLandmarkSpec):
    """Horizon landmark plate actor (Rig v6 Phase 6 P6.1, T6.1).

    The planets-at-moon-distance proof declares the same block
    under scale_map.phase6.horizon_landmark; either carrier is
    engulfment-checked at load and bakes the same truth keys.
    """

    kind: Literal["horizon_landmark"]
    id: str = Field(min_length=1)


class OrbitEventBodySpec(BaseModel):
    """One orbiting body in an orbit_event_trigger actor.

    period_days is the true orbital period the phase, drum rate
    and final pitch all derive from. orbit_radius_units and
    radius_units are display sizes, disclosed in SCRIPT.md.
    phase0_cycles sets the starting phase; a resonant trio states
    its Laplace angle through these values. mass_ratio_to_primary
    places the primary at the barycenter offset.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    period_days: float = Field(gt=0.0)
    orbit_radius_units: float = Field(gt=0.0)
    radius_units: float = Field(gt=0.0)
    color_hex: str = "#FFD27D"
    phase0_cycles: float = 0.0
    mass_ratio_to_primary: float = Field(default=0.0, ge=0.0)

    @field_validator("color_hex")
    @classmethod
    def check_color(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v


class OrbitEventTriggerActorSpec(BaseModel):
    """Phase-crossing trigger actor (Rig v6 sonification unit).

    The bake (sim_core.orbit_events) emits one event per phase
    crossing in the drum regime, beat-marker line geometry and
    blink strength per frame, orbit rings, and Lissajous figures
    for the declared pairs. The runner draws bodies, rings and the
    radial marker line (slight blink on each crossing) from that
    record; the audio stem stamps drums on the same event
    timestamps and integrates the same phase into pitch. Tempo:
    hold at speedup_start until hold_until_sec, smoothstep-log
    ramp to speedup_final at ramp_end_sec, then hold. Speedup is
    simulated seconds per film second, stated on a card and in
    SCRIPT.md through packaging.time_compression.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["orbit_event_trigger"]
    id: str = Field(min_length=1)
    primary_name: str = Field(default="Jupiter", min_length=1)
    primary_radius_units: float = Field(default=1.05, gt=0.0)
    primary_color_hex: str = "#D8A46E"
    bodies: list[OrbitEventBodySpec] = Field(min_length=2)
    speedup_start: float = Field(gt=0.0)
    speedup_final: float = Field(gt=0.0)
    hold_until_sec: float = Field(ge=0.0)
    ramp_end_sec: float = Field(gt=0.0)
    trigger_phase_cycles: float = 0.0
    drum_max_rate_hz: float = Field(default=24.0, gt=0.0, le=60.0)
    hit_decay_sec: float = Field(default=0.35, gt=0.0, le=2.0)
    lissajous_pairs: list[list[str]] = Field(default_factory=list)
    lissajous_fade_start_sec: float | None = Field(
        default=None, ge=0.0)
    lissajous_fade_end_sec: float | None = Field(default=None, gt=0.0)
    trails: bool = False
    trail_px: float = Field(default=3.0, gt=0.0, le=20.0)

    @field_validator("primary_color_hex")
    @classmethod
    def check_primary_color(cls, v: str) -> str:
        if not _HEX_COLOR_RE.match(v):
            raise ValueError(f"Invalid hex color '{v}'")
        return v

    @model_validator(mode="after")
    def check_orbit_event_declaration(self) -> OrbitEventTriggerActorSpec:
        names = [b.name.strip() for b in self.bodies]
        if len(set(n.lower() for n in names)) != len(names):
            raise ValueError(
                f"orbit_event_trigger[{self.id}] body names must "
                f"be unique, got {names}")
        if self.primary_name.strip().lower() in \
                {n.lower() for n in names}:
            raise ValueError(
                f"orbit_event_trigger[{self.id}] primary "
                f"{self.primary_name!r} also appears as a body")
        if self.ramp_end_sec <= self.hold_until_sec:
            raise ValueError(
                f"orbit_event_trigger[{self.id}] ramp_end_sec "
                "must exceed hold_until_sec")
        if self.speedup_final <= self.speedup_start:
            raise ValueError(
                f"orbit_event_trigger[{self.id}] speedup_final "
                "must exceed speedup_start (drums merge into "
                "pitch by speeding up, not slowing down)")
        known = {n.lower() for n in names}
        for pair in self.lissajous_pairs:
            if len(pair) != 2 or any(
                    str(p).strip().lower() not in known for p in pair):
                raise ValueError(
                    f"orbit_event_trigger[{self.id}] lissajous "
                    f"pair {pair!r} must name two of its bodies "
                    f"{names}")
        fade_start = self.lissajous_fade_start_sec
        fade_end = self.lissajous_fade_end_sec
        if (fade_start is None) != (fade_end is None):
            raise ValueError(
                f"orbit_event_trigger[{self.id}] lissajous fade "
                "start and end declare together")
        if fade_start is not None and fade_end is not None \
                and fade_end <= fade_start:
            raise ValueError(
                f"orbit_event_trigger[{self.id}] lissajous fade "
                "end must exceed fade start")
        return self


class MoonSystemSpec(BaseModel):
    name: str = Field(min_length=1)
    count: int = Field(gt=0, le=1000)
    center: tuple[float, float, float]
    radius_units: float = Field(gt=0.0)
    extent_units: float = Field(gt=0.0)
    regular_frac: float = Field(default=0.35, ge=0.0, le=1.0)
    color_hex: str = "#FFD27D"


class MoonSystemsStackActorSpec(BaseModel):
    """Stacked moon systems with exact counts (render polish proof).

    Bake: sim_core.moon_systems. Rendered as integrated particle
    swarms, one per system, so depth-sorted point rendering and
    trails machinery apply unchanged.
    """

    kind: Literal["moon_systems_stack"]
    id: str = Field(min_length=1)
    systems: list[MoonSystemSpec] = Field(min_length=1)
    seed: int = 17
    point_radius: float = Field(default=0.045, gt=0.0)
    emission_strength: float = Field(default=1.8, ge=0.0)


ActorSpec = Annotated[
    Union[
        EphemerisBodiesActorSpec,
        KeplerBodiesActorSpec,
        NBodyGroupActorSpec,
        ParticleSwarmActorSpec,
        StarField6DActorSpec,
        PotentialSheetActorSpec,
        ReferenceGeometryActorSpec,
        BodyVectorsActorSpec,
        TrajectoryBodiesActorSpec,
        CurveCloudActorSpec,
        FovFrameActorSpec,
        ElectronOrbitalActorSpec,
        KerrBlackHoleActorSpec,
        ZoomLadderActorSpec,
        SunVoyageActorSpec,
        SantaSledActorSpec,
        WellGridActorSpec,
        KitSceneActorSpec,
        GalaxyMergerActorSpec,
        StarOrbitsActorSpec,
        TornStarActorSpec,
        RepeatBitesActorSpec,
        SaturnRainActorSpec,
        EarthLapsActorSpec,
        GroundFlightActorSpec,
        RingFlightActorSpec,
        JupiterFallActorSpec,
        LavaFlightActorSpec,
        StormFlightActorSpec,
        TrojanSwarmsActorSpec,
        CosmicWebActorSpec,
        StarRiverActorSpec,
        GasStrippingActorSpec,
        FarFutureActorSpec,
        NeutronStarsActorSpec,
        PlanetBirthActorSpec,
        CosmicStructureActorSpec,
        ScaleJourneyActorSpec,
        InteriorActorSpec,
        EclipseActorSpec,
        MagnetosphereActorSpec,
        LimbForegroundActorSpec,
        HorizonLandmarkActorSpec,
        OrbitEventTriggerActorSpec,
        MoonSystemsStackActorSpec,
    ],
    Field(discriminator="kind"),
]


class HybridSpec(BaseModel):
    """Generated-video base plus rig HUD (tools.hybrid_overlay).

    Extra keys fail loud so a declaration nothing consumes cannot
    silently ship. ``enabled: false`` is the explicit rig-only state.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    transport: Literal["hybrid_overlay"] = "hybrid_overlay"

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_restyle_keys(cls, data: Any) -> Any:
        # Approved Rig v7 specs carry a disabled block for the retired
        # restyle route, and their gate records are bound to the spec
        # hash, so those files must keep loading unedited.
        if isinstance(data, dict) and data.get("enabled") is False:
            return {"enabled": False}
        return data


class FormatTrialSpec(BaseModel):
    """Optional formats a film must switch on, approved Dec 23, 2026.

    They began as trials, so the spec key is still ``format_trial``. Limits
    are in SIMULATION-RUBRIC.md, "Approved optional formats".
    """

    model_config = ConfigDict(extra="forbid")

    # Borderless text and a counter with no spoken narration.
    text_only: bool = False
    # The camera barely moves; the subject carries the motion.
    near_still: bool = False
    # Hard cuts between shots, marked with ``cut: true`` on keyframes.
    planned_cuts: bool = False

    def active(self) -> list[str]:
        return [name for name in ("text_only", "near_still", "planned_cuts")
                if getattr(self, name)]


# Shortest shot either side of a planned cut.
MIN_SHOT_SEC = 3.0


class FilmSpec(BaseModel):
    """Top-level declarative specification for a simulation short (v1, v2, v3)."""

    schema_version: Literal[1, 2, 3] = 1
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    template: str = Field(default="composable", min_length=1)
    mode: Literal["silent_sim", "narrated_sim"] = "silent_sim"
    duration_sec: float = Field(gt=0.0, le=120.0)
    fps: int = Field(default=30, ge=24, le=60)
    resolution: tuple[int, int] = (1080, 1920)
    hook: HookSpec | None = None
    timeline: TimelineSpec | None = None
    epoch: EpochSpec | None = None
    subjects: SubjectsSpec | None = None
    actors: list[ActorSpec] = Field(default_factory=list)
    scale_map: ScaleMapSpec
    camera: CameraSpec
    hud: HudSpec = Field(default_factory=HudSpec)
    score: ScoreSpec = Field(default_factory=ScoreSpec)
    sheet: SheetSpec = Field(default_factory=SheetSpec)
    look: LookSpec = Field(default_factory=LookSpec)
    hybrid: HybridSpec = Field(default_factory=HybridSpec)
    frame: FrameSpec = Field(default_factory=FrameSpec)
    # Rig v3 fields. All optional so v1 and v2 specs load unchanged.
    extends: str | None = None
    variants: list[float] = Field(default_factory=list)
    packaging: PackagingSpec = Field(default_factory=PackagingSpec)
    hook_opening: HookOpeningSpec = Field(default_factory=HookOpeningSpec)
    loop: LoopSpec = Field(default_factory=LoopSpec)
    narration: NarrationSpec | None = None
    format_trial: FormatTrialSpec = Field(default_factory=FormatTrialSpec)
    series_id: str = ''
    # Rig v7 Phase 1 visual quality bar. ``v7`` opts the film into
    # hard V1-V7 checks in preview (verify_visual_craft), build and
    # verify (verify_pixel_gate + verify_visual_craft on the
    # master). Absent means the pre-v7 gates only, so untouched
    # historical films stay warn-only on V3-V6 (plan D9 Option A).
    # A v7 film may not carry an occupancy waiver: the bar is the
    # point, and waived films compile publish_approved false.
    visual_bar: Literal["v7"] | None = None
    sky_dome: SkyDomeSpec | None = None
    mission_segments: list[MissionSegmentSpec] = Field(default_factory=list)
    # Directory the spec was loaded from (load_spec sets it). The
    # bake resolves spec-relative declarations such as the ensemble
    # ledger against it. Not serialized.
    _source_dir: Path | None = PrivateAttr(default=None)

    @field_validator("resolution")
    @classmethod
    def check_resolution(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError("resolution dimensions must be positive")
        return v

    @model_validator(mode="after")
    def check_phase2_look_guards(self) -> FilmSpec:
        # Star glare is awe films only (Rig v6 Phase 2). The band
        # luma cap and the jets active guard live on LookSpec.
        if self.look.star_glare and not self.packaging.awe_film:
            raise ValueError(
                "look.star_glare is awe films only: declare "
                "packaging.awe_film: true or turn star_glare off")
        if self.visual_bar == "v7" and self.look.occupancy_waiver_reason:
            raise ValueError(
                "visual_bar: v7 films may not carry "
                "look.occupancy_waiver_reason; earn V1 occupancy "
                "with staging and volumetric structure, or drop "
                "the v7 bar and stay review-required")
        return self

    @model_validator(mode="after")
    def sync_phase3_actor_declarations(self) -> FilmSpec:
        # Rig v6 Phase 3: actor declarations sync into look, the
        # block the scene package carries to the runner. A feature
        # declared with no actor kind that draws it is an error, not
        # a silent no-op. Conflicting slope gains are an error.
        kinds = {getattr(a, "kind", "") for a in self.actors}
        for actor in self.actors:
            for feature in PHASE3_BOOL_FEATURES:
                if getattr(actor, feature, False):
                    setattr(self.look, feature, True)
            gain = float(getattr(actor, "dem_slope_gain", 1.0) or 1.0)
            if gain != 1.0:
                if self.look.dem_slope_gain not in (1.0, gain):
                    raise ValueError(
                        f"dem_slope_gain declared as both "
                        f"{self.look.dem_slope_gain:g} (look) and "
                        f"{gain:g} (actor {actor.id}); declare one value")
                self.look.dem_slope_gain = gain
        for feature, kind in PHASE3_FEATURE_ACTOR_KINDS.items():
            if getattr(self.look, feature) and kind not in kinds:
                raise ValueError(
                    f"{feature} needs a {kind} actor to draw it; "
                    f"this film has actor kinds {sorted(kinds)}")
        return self

    @model_validator(mode="after")
    def check_phase4_declarations(self) -> FilmSpec:
        # Rig v6 Phase 4: a hypothetical perturber forces the
        # packaging declaration, a hypothetical film states its
        # basis, and the opt-in look features need the body they
        # draw on. Card 1 wording itself is Gate A2's guard
        # (verify_claims.check_hypothetical_card1_guard), mirrored
        # here only for the declaration chain.
        body_names: set[str] = set()
        for actor in self.actors:
            for body in getattr(actor, "bodies", []) or []:
                if isinstance(body, dict):
                    if body.get("name"):
                        body_names.add(str(body["name"]).strip().lower())
                elif isinstance(body, str):
                    body_names.add(body.strip().lower())
            for eb in getattr(actor, "extra_bodies", []) or []:
                if isinstance(eb, dict) and eb.get("name"):
                    body_names.add(str(eb["name"]).strip().lower())
            perturber = getattr(actor, "perturber", None)
            if perturber is not None:
                body_names.add(perturber.name.strip().lower())
                if perturber.hypothetical and not self.packaging.hypothetical:
                    raise ValueError(
                        "perturber is hypothetical but "
                        "packaging.hypothetical is not declared; a "
                        "hypothetical encounter is declared in "
                        "packaging and stated on Card 1")
        if self.packaging.hypothetical and \
                not self.packaging.hypothetical_basis.strip():
            raise ValueError(
                "packaging.hypothetical needs "
                "packaging.hypothetical_basis stating what is "
                "invented and what is typical or measured")
        if self.look.earth_night_lights and "earth" not in body_names:
            raise ValueError(
                "look.earth_night_lights needs an Earth body to draw "
                f"on; this film has bodies {sorted(body_names)}")
        if self.look.pulsar_beams and not any(
                "pulsar" in name for name in body_names):
            raise ValueError(
                "look.pulsar_beams needs a body named as a pulsar; "
                f"this film has bodies {sorted(body_names)}")
        return self

    @model_validator(mode="after")
    def check_phase6_declarations(self) -> FilmSpec:
        # Rig v6 Phase 6 truth rules T6.1-T6.8 at load, using the
        # owning modules' validators so schema, bake and Gate A2
        # cannot drift. Imports are lazy: horizon_landmark /
        # limb_foreground / script_shapes are pure but pull numpy.
        errors: list[str] = []
        card_texts: list[str] = []
        for card in self.hud.cards:
            parts = list(card.headline or [])
            if card.header:
                parts.append(card.header)
            if card.takeaway:
                parts.append(card.takeaway)
            for row in card.rows or []:
                parts.extend(str(v) for v in
                             (row.label, row.value, row.unit)
                             if v is not None)
            card_texts.append(" ".join(parts))
        card_blob = " ".join(card_texts).lower()

        phase6 = self.scale_map.phase6
        limb_decl = None
        horizon_decl = None
        shape_decl = None
        if phase6 is not None:
            limb_decl = phase6.limb_foreground
            horizon_decl = phase6.horizon_landmark
            shape_decl = phase6.script_shape
            if phase6.foreground_parallax:
                from sim_core.limb_foreground import (
                    validate_foreground_parallax)
                errors.extend(validate_foreground_parallax(
                    phase6.model_dump()))
        for actor in self.actors:
            if actor.kind == "limb_foreground":
                limb_decl = actor
            elif actor.kind == "horizon_landmark":
                horizon_decl = actor
        if limb_decl is not None:
            from sim_core.limb_foreground import validate_limb_declaration
            errors.extend(validate_limb_declaration(
                limb_decl.model_dump()))
        if horizon_decl is not None:
            from sim_core.horizon_landmark import (
                validate_horizon_declaration)
            from sim_core.script_shapes import validate_source_note
            errors.extend(validate_horizon_declaration(
                horizon_decl.model_dump()))
            errors.extend(validate_source_note(
                horizon_decl.source_note,
                horizon_decl.source_note_card_index))
        shapes = [d for d in (shape_decl, self.packaging.script_shape)
                  if d is not None]
        essays = [self.packaging.caption_essay] if \
            self.packaging.caption_essay is not None else []
        for decl in shapes:
            from sim_core.script_shapes import (
                validate_caption_essay, validate_script_shape,
                validate_source_note)
            errors.extend(validate_script_shape(
                decl.model_dump(), card_texts=card_texts))
            errors.extend(validate_source_note(
                decl.source_note, decl.source_note_card_index))
            if decl.caption_essay is not None:
                essays.append(decl.caption_essay)
        for essay in essays:
            from sim_core.script_shapes import validate_caption_essay
            errors.extend(validate_caption_essay(
                essay.model_dump(), card_texts=card_texts))
        if self.packaging.calendar_peg is not None:
            from sim_core.script_shapes import validate_calendar_peg
            errors.extend(validate_calendar_peg(
                self.packaging.calendar_peg.model_dump()))

        # T6.2/T6.3: assumed spin and the speedup reach a card; the
        # 23x subring figure is labelled the non-spinning baseline
        # whenever the hole spins.
        look = self.look
        if look.phase6_spin_status == "assumed_model" and \
                "assumed" not in card_blob:
            errors.append(
                "look.phase6_spin_status is assumed_model but no "
                "card says 'assumed' (T6.2)")
        if look.phase6_subring_orders_declared:
            if look.phase6_spin_a_star and \
                    "non-spinning baseline" not in card_blob:
                errors.append(
                    "subring demagnification on a spinning hole "
                    "must be labelled 'non-spinning baseline' on a "
                    "card (T6.3)")
        # T6.6 multi-angle arcs: the default arc plan must satisfy
        # the sweep/rate/loop caps at this film's duration.
        if look.phase6_multi_angle_arcs:
            from sim_core.pulsar_magnetosphere import (
                check_multi_angle_arcs)
            errors.extend(check_multi_angle_arcs(
                float(self.duration_sec)))

        body_names: set[str] = set()
        for actor in self.actors:
            for body in getattr(actor, "bodies", []) or []:
                if isinstance(body, dict) and body.get("name"):
                    body_names.add(str(body["name"]).strip().lower())
                elif isinstance(body, str):
                    body_names.add(body.strip().lower())
            for eb in getattr(actor, "extra_bodies", []) or []:
                if isinstance(eb, dict) and eb.get("name"):
                    body_names.add(str(eb["name"]).strip().lower())
        for actor in self.actors:
            ensemble = getattr(actor, "ensemble", None)
            if ensemble is not None:
                # T6.4: a selected chaotic trajectory carries its
                # base rate and states its PN order; the encounter
                # is hypothetical and declared as such.
                if not self.packaging.hypothetical:
                    errors.append(
                        f"nbody_group[{actor.id}] ensemble selected "
                        "seed needs packaging.hypothetical: a "
                        "selected trajectory is declared, with its "
                        "base rate (T6.4)")
                want_pn = "1PN + 2.5PN" if ensemble.gw_25pn else "1PN"
                if ensemble.pn_order != want_pn:
                    errors.append(
                        f"nbody_group[{actor.id}] ensemble.pn_order "
                        f"{ensemble.pn_order!r} disagrees with "
                        f"gw_25pn={ensemble.gw_25pn} (want "
                        f"{want_pn!r}, T6.4)")
                extras = getattr(actor, "extra_bodies", []) or []
                if len(extras) != 3 or any(
                        not isinstance(eb, dict)
                        or float(eb.get("mass_msun", 0.0) or 0.0) <= 0.0
                        for eb in extras):
                    errors.append(
                        f"nbody_group[{actor.id}] ensemble needs "
                        "exactly three extra_bodies with positive "
                        "mass_msun (BH, NS, WD)")
            td = getattr(actor, "tidal_disruption", None)
            if td is not None:
                for role, name in (("donor_body", td.donor_body),
                                   ("bh_body", td.bh_body)):
                    if name.strip().lower() not in body_names:
                        errors.append(
                            f"particle_swarm[{actor.id}] "
                            f"tidal_disruption.{role} {name!r} is "
                            f"not a film body {sorted(body_names)}")
            vf = getattr(actor, "vector_field", None)
            if vf is not None:
                if any(r < 1.0 for r in vf.shell_radii_re):
                    errors.append(
                        f"interior[{actor.id}] vector_field "
                        "shell_radii_re are exterior shells, >= 1.0")
                if any(not 0.0 < r <= 6371.0
                       for r in vf.cutaway_radii_km):
                    errors.append(
                        f"interior[{actor.id}] vector_field "
                        "cutaway_radii_km must sit inside Earth "
                        "(0, 6371]")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    @model_validator(mode="after")
    def check_sonification_pairing(self) -> FilmSpec:
        # Sonification unit: the orbit_event_trigger actor and the
        # orbit_event_drum_pitch stem are one mechanism. Either
        # alone would render a silent flash or an untriggered
        # tone, so they declare together, exactly one actor.
        # Fail-closed gate routing (ARCH-04): a v6/shot/five-card
        # film may not omit schema_version and default to 1,
        # evading Gates A/A2/B0/B3. v3 films must carry the hook
        # or loop claim Gate B3 measures.
        v6 = getattr(self.packaging, "script_contract", "") == "v6"
        if (v6 or self.camera.shot is not None
                or self.hud.format in ("five_cards_v1",
                                       "stacked_infographic_v1",
                                       "minimal_narrated_v1")) \
                and self.schema_version < 3:
            raise ValueError(
                "camera.shot / script_contract v6 / five_cards_v1 / "
                "stacked_infographic_v1 / minimal_narrated_v1 requires "
                "schema_version: 3 (gate routing is fail-closed, not "
                "opt-in by omission)")
        if self.schema_version >= 3 and not (
                self.hook_opening.mode in ("payoff_frame_zero",
                                           "unresolved_question")
                or self.loop.seamless):
            raise ValueError(
                "schema_version 3 requires hook_opening mode "
                "payoff_frame_zero or unresolved_question, or "
                "loop.seamless for Gate B3")
        orbit_actors = [a for a in self.actors
                        if a.kind == "orbit_event_trigger"]
        son = self.score.sonification
        orbit_mode = son is not None and \
            son.mode == "orbit_event_drum_pitch"
        if orbit_mode and len(orbit_actors) != 1:
            raise ValueError(
                "score.sonification orbit_event_drum_pitch needs "
                f"exactly one orbit_event_trigger actor, got "
                f"{len(orbit_actors)}")
        if orbit_actors and not orbit_mode:
            raise ValueError(
                "orbit_event_trigger actor needs "
                "score.sonification mode orbit_event_drum_pitch: "
                "its phase crossings are drum triggers, and a "
                "silent trigger actor would flash without sound")
        for actor in orbit_actors:
            if actor.ramp_end_sec > self.duration_sec:
                raise ValueError(
                    f"orbit_event_trigger[{actor.id}] "
                    f"ramp_end_sec {actor.ramp_end_sec:g} exceeds "
                    f"film duration {self.duration_sec:g}")
            if actor.lissajous_fade_end_sec is not None and \
                    actor.lissajous_fade_end_sec > self.duration_sec:
                raise ValueError(
                    f"orbit_event_trigger[{actor.id}] lissajous "
                    "fade end exceeds film duration")
        shot = self.camera.shot
        if shot is not None and \
                shot.preset == "top_down_to_side_tracking" and \
                not (shot.top_down_reason or "").strip():
            raise ValueError(
                "top_down_to_side_tracking opens over the orbital "
                "plane; camera.shot.top_down_reason must state "
                "why the plane view opens the film")
        return self

    def _check_cuts(self) -> None:
        keys = self.camera.keyframes
        cuts = [i for i, k in enumerate(keys) if k.cut]
        if not cuts:
            if self.format_trial.planned_cuts:
                raise ValueError(
                    "format_trial.planned_cuts needs a camera keyframe with cut: true")
            return
        if not self.format_trial.planned_cuts:
            raise ValueError(
                "camera keyframe cut: true needs format_trial.planned_cuts: true")
        # Only the ray-traced black hole renderer keeps blur inside a shot.
        if [a.kind for a in self.actors] != ["kerr_black_hole"]:
            raise ValueError("planned cuts are supported on kerr_black_hole films")
        if self.actors[0].fall is not None:
            raise ValueError("planned cuts cannot be combined with a free fall")
        for i in cuts:
            if i == 0 or keys[i].t_sec != keys[i - 1].t_sec:
                raise ValueError(
                    "a cut keyframe must share t_sec with the keyframe before it")
        edges = [0.0, *(keys[i].t_sec for i in cuts), float(self.duration_sec)]
        for a, b in zip(edges, edges[1:]):
            if b - a < MIN_SHOT_SEC - 1e-9:
                raise ValueError(
                    f"shot from {a:g} s to {b:g} s is shorter than {MIN_SHOT_SEC:g} s")

    @model_validator(mode="after")
    def check_timeline_coverage(self) -> FilmSpec:
        if self.camera.shot is not None:
            shot = self.camera.shot
            if shot.hero_radius_units is None and not shot.rung_radii:
                # Resolve the hero extent radius from a named actor body.
                for actor in self.actors:
                    for body in getattr(actor, "bodies", []) or []:
                        if isinstance(body, dict):
                            name = body.get("name")
                            radius = body.get("radius_units")
                        else:
                            name = getattr(body, "name", None)
                            radius = getattr(body, "radius_units", None)
                        if name == shot.hero and radius is not None:
                            shot.hero_radius_units = float(radius)
                    if getattr(actor, "kind", "") == "interior":
                        if getattr(actor, "body", None) == shot.hero:
                            shot.hero_radius_units = float(actor.radius_units)
            self.camera.compile_shot(self.duration_sec, resolution=self.resolution)
        if self.schema_version == 1:
            if self.epoch is None:
                raise ValueError("v1 spec requires epoch")
            if self.subjects is None:
                raise ValueError("v1 spec requires subjects")
        else:
            if not self.actors and self.subjects is None:
                raise ValueError("v2/v3 spec requires at least one actor in actors (or subjects)")
            if self.epoch is None:
                if self.timeline is None:
                    raise ValueError("v2/v3 spec requires timeline or epoch")
                if self.timeline.kind == "integrated_clock" and self.timeline.clock_schedule:
                    sched = self.timeline.clock_schedule
                else:
                    lbl = self.timeline.label or (
                        "STATIC COMPARISON"
                        if self.timeline.kind == "static_comparison"
                        else self.timeline.kind.upper().replace("_", " ")
                    )
                    rate = 1.0 if self.timeline.kind == "calendar_utc" else 0.0
                    sched = [
                        ClockKnot(t_sec=0.0, rate_yr_per_sec=rate, label=lbl),
                        ClockKnot(t_sec=float(self.duration_sec), rate_yr_per_sec=rate, label=lbl),
                    ]
                self.epoch = EpochSpec(start_yr=float(self.timeline.start_yr), clock_schedule=sched)

        self._check_cuts()
        if any(a.kind == "sun_voyage" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a sun_voyage film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "sun_voyage needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "santa_sled" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a santa_sled film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "santa_sled needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "well_grid" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a well_grid film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "well_grid needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "kit_scene" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a kit_scene film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "kit_scene needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "galaxy_merger" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a galaxy_merger film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "galaxy_merger needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "star_orbits" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a star_orbits film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "star_orbits needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "torn_star" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a torn_star film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "torn_star needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "cosmic_web" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a cosmic_web film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("cosmic_web needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "far_future" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a far_future film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("far_future needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "trojan_swarms" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a trojan_swarms film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("trojan_swarms needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "star_river" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a star_river film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("star_river needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "gas_stripping" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a gas_stripping film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("gas_stripping needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "earth_laps" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("an earth_laps film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("earth_laps needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind in ("ground_flight", "ring_flight", "jupiter_fall", "lava_flight", "storm_flight") for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a flight film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("a flight film needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "saturn_rain" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a saturn_rain film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError("saturn_rain needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "neutron_stars" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a neutron_stars film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "neutron_stars needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "repeat_bites" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a repeat_bites film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "repeat_bites needs look.kerr_raytracer: mlx and raw keyframes")
        if any(a.kind == "planet_birth" for a in self.actors):
            if len(self.actors) != 1:
                raise ValueError("a planet_birth film takes no other actors")
            if self.look.kerr_raytracer != "mlx" or not self.camera.keyframes:
                raise ValueError(
                    "planet_birth needs look.kerr_raytracer: mlx and raw keyframes")
        ladder = [a for a in self.actors if a.kind == "zoom_ladder"]
        if ladder:
            if len(self.actors) != 1:
                raise ValueError("a zoom_ladder film takes no other actors")
            if self.look.kerr_raytracer != "mlx":
                raise ValueError("zoom_ladder needs look.kerr_raytracer: mlx")
            if self.camera.shot is not None or self.camera.dist_interp != "log":
                raise ValueError(
                    "zoom_ladder needs raw keyframes and camera.dist_interp: log")
        kerr = [a for a in self.actors if a.kind == "kerr_black_hole"]
        if kerr:
            from sim_core.kerr_camera import resolve_fall_keyframes

            if len(self.actors) != 1:
                raise ValueError("a kerr_black_hole film takes no other actors")
            if self.look.kerr_raytracer != "mlx":
                raise ValueError("kerr_black_hole needs look.kerr_raytracer: mlx")
            if any(k.fov_x_deg is None for k in self.camera.keyframes):
                raise ValueError("kerr_black_hole keyframes need fov_x_deg")
            if kerr[0].fall is not None:
                # Gates read the keyframes, so they must show the real path.
                self.camera.keyframes = [
                    CameraKeyframe(**k)
                    for k in resolve_fall_keyframes(self, kerr[0])]

        if self.hud.format == "five_cards_v1":
            cards = self.hud.cards
            if len(cards) != 5:
                raise ValueError("five_cards_v1 requires exactly 5 cards")
            want = ["hook_payoff_card", "beat_card", "beat_card",
                    "beat_card", "reference_end_card"]
            got = [c.preset for c in cards]
            if got != want:
                raise ValueError(f"five_cards_v1 preset order must be {want}, got {got}")
            for c in cards:
                if c.u_start is None or c.u_end is None or c.u_end <= c.u_start:
                    raise ValueError(f"card {c.id} needs u_start < u_end")
            if cards[0].u_start != 0.0:
                raise ValueError("hook card must start at u_start 0.0 (frame 0)")
            for a, b in zip(cards, cards[1:]):
                gap = (b.u_start - a.u_end) * self.duration_sec
                if gap < self.hud.min_card_gap_sec - 1e-9:
                    raise ValueError(
                        f"card gap {a.id}->{b.id} is {gap:.2f}s, "
                        f"below min_card_gap_sec {self.hud.min_card_gap_sec}")
            for c in cards[1:4]:
                words = len(" ".join(c.headline).split()) + len(c.header.split())
                words += sum(len(r.label.split()) for r in c.rows)
                if words > 14:
                    raise ValueError(f"beat_card {c.id} has {words} words, max 14")
            if len(cards[4].rows) > 3:
                raise ValueError("reference_end_card allows at most 3 rows")

        if self.hud.format == "stacked_infographic_v1":
            want = ["Sun", "Mercury", "Venus", "Earth", "Mars",
                    "Jupiter", "Saturn", "Uranus", "Neptune"]
            got = [r.body for r in self.hud.stacked_rows]
            if got != want:
                raise ValueError(
                    "stacked_infographic_v1 needs exactly 9 rows "
                    f"Sun through Neptune in order, got {got}")
            if self.hud.cards:
                raise ValueError(
                    "stacked_infographic_v1 carries rows, not cards; "
                    "drop hud.cards so no second HUD draws")
            stack_actors = [
                a for a in self.actors
                if getattr(a, "layout_mode", None)
                == "vertical_solar_stack"]
            if len(stack_actors) != 1:
                raise ValueError(
                    "stacked_infographic_v1 needs exactly one "
                    "ephemeris_bodies actor with layout_mode "
                    f"vertical_solar_stack, got {len(stack_actors)}")
            if list(stack_actors[0].bodies) != want:
                raise ValueError(
                    "vertical_solar_stack bodies must be Sun through "
                    f"Neptune in order, got {stack_actors[0].bodies}")

        if self.hud.format == "minimal_narrated_v1":
            if self.hud.cards:
                raise ValueError(
                    "minimal_narrated_v1 is card-free (zero panels); "
                    "drop hud.cards")
            if self.hud.stacked_rows:
                raise ValueError(
                    "minimal_narrated_v1 does not accept hud.stacked_rows")
            if self.format_trial.text_only:
                if self.mode == "narrated_sim" or self.narration is not None:
                    raise ValueError(
                        "format_trial.text_only films carry no narration")
            elif self.mode != "narrated_sim" and self.narration is None:
                raise ValueError(
                    "minimal_narrated_v1 requires mode: narrated_sim "
                    "or a narration declaration")
            has_hook = (
                self.hook_opening.mode == "unresolved_question"
                or (
                    self.hook_opening.mode == "payoff_frame_zero"
                    and self.hook is not None
                    and any(str(l).strip() for l in self.hook.lines)
                )
            )
            if not has_hook:
                raise ValueError(
                    "minimal_narrated_v1 requires hook_opening.mode "
                    "unresolved_question (with question/answer) or "
                    "payoff_frame_zero with hook.lines")
            if self.hook_opening.mode == "unresolved_question":
                reveal_u = float(self.hook_opening.reveal_u)
                ans_low = self.hook_opening.answer.strip().lower()
                for beat in self.hud.minimal_beats:
                    if beat.u_start is not None and beat.u_end is not None:
                        if beat.u_end <= beat.u_start:
                            raise ValueError(
                                f"minimal_beat {beat.id} needs u_start < u_end"
                            )
                    is_rev = (
                        beat.is_reveal
                        or beat.marker.strip().upper() == "REVEAL"
                        or (ans_low and ans_low in (beat.text or "").lower())
                    )
                    if is_rev and beat.u_start is not None and beat.u_start < reveal_u - 1e-9:
                        raise ValueError(
                            f"minimal_beat {beat.id} schedules answer/reveal at "
                            f"u_start={beat.u_start:.3f}, before reveal_u={reveal_u:.2f}"
                        )
            for beat in self.hud.minimal_beats:
                if beat.u_start is not None and beat.u_end is not None:
                    if beat.u_end <= beat.u_start:
                        raise ValueError(
                            f"minimal_beat {beat.id} needs u_start < u_end"
                        )
            if self.hud.live_counter is not None:
                lc = self.hud.live_counter
                if lc.u_end <= lc.u_start:
                    raise ValueError("hud.live_counter needs u_start < u_end")

        assert self.epoch is not None
        if self.epoch.clock_schedule[-1].t_sec + 1e-6 < self.duration_sec:
            raise ValueError("epoch.clock_schedule must cover duration_sec")
        if self.camera.keyframes[-1].t_sec + 1e-6 < self.duration_sec:
            raise ValueError("camera.keyframes must cover duration_sec")
        return self


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge override onto base. Dicts merge, everything else replaces."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve_extends(spec_path: Path, extends: str) -> Path:
    """Find a series base file relative to the spec, repo root, or cwd."""
    candidates = [spec_path.parent / extends, Path.cwd() / extends]
    for parent in spec_path.resolve().parents:
        candidates.append(parent / extends)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"extends base not found: {extends}")


def load_spec(path: Path | str) -> FilmSpec:
    """Load and validate a YAML film specification file.

    Rig v3: a spec may declare extends: series/<name>.yaml. The base is
    deep-merged under the film spec. Film values always win.
    """
    spec_path = Path(path)
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Spec file {spec_path} did not parse to a YAML mapping")
    seen: set[str] = set()
    while isinstance(raw.get("extends"), str):
        extends = raw["extends"]
        if extends in seen:
            raise ValueError(f"extends cycle at {extends}")
        seen.add(extends)
        base_path = _resolve_extends(spec_path, extends)
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        if not isinstance(base, dict):
            raise ValueError(f"Series base {base_path} did not parse to a YAML mapping")
        merged = _deep_merge(base, raw)
        merged["extends"] = base.get("extends")
        raw = merged
    raw.pop("extends", None)
    spec = FilmSpec.model_validate(raw)
    spec._source_dir = spec_path.resolve().parent
    return spec
