"""Pydantic v2 schema validation for per-film spec.yaml files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sim_core.scale_maps import AVAILABLE_SCALE_MAPS

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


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

    palette: Literal["matte_grey", "observatory_dark"] = "matte_grey"
    grid_lines: bool = False
    contour_lines: bool = False
    grid_res: int = Field(default=384, ge=128, le=640)
    half_extent_units: float = Field(default=95.0, gt=20.0)
    mass_exponent: float = Field(default=0.30, gt=0.05, le=1.0)
    sun_well_weight: float = Field(default=5.0, gt=0.1)
    bh_throat_depth: float = Field(default=14.0, gt=2.0)


class SubjectsSpec(BaseModel):
    """Astronomical bodies tracked in the simulation."""

    sun_galactic: SunGalacticSpec = Field(default_factory=SunGalacticSpec)
    tracked_stars: list[str] = Field(default_factory=list)
    background_stars_mag_limit: float = 6.5
    planets: list[str] = Field(default_factory=list)
    epoch_jd: float = 2451545.0
    moons: dict[str, list[str]] = Field(default_factory=dict)
    compact_objects: list[CompactObjectSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_has_subjects(self) -> SubjectsSpec:
        if not self.tracked_stars and not self.planets:
            raise ValueError("subjects must declare tracked_stars or planets")
        return self


class ScaleMapSpec(BaseModel):
    """Declared 3D display scale mapping parameters."""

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


class CameraSpec(BaseModel):
    """Camera rig and continuous shot keyframes."""

    rig: str = Field(min_length=1)
    keyframes: list[CameraKeyframe] = Field(min_length=2)

    @model_validator(mode="after")
    def check_keyframes_sorted(self) -> CameraSpec:
        for idx in range(len(self.keyframes) - 1):
            if self.keyframes[idx + 1].t_sec < self.keyframes[idx].t_sec:
                raise ValueError("camera.keyframes t_sec must be sorted ascending")
        return self


class HudSpec(BaseModel):
    """2D vector HUD layout and numeric display configuration."""

    mode: Literal["full", "minimal_readout", "none"] = "full"
    star_label_mode: str = "right_column_docked"
    max_visible_labels: int = Field(default=14, ge=1, le=20)
    distance_unit: str = "ly"
    distance_decimals: int = Field(default=1, ge=0, le=3)


class ScoreSpec(BaseModel):
    """Original instrumental score configuration."""

    style: str = "minimalist_piano_organ"
    key: str = "D_minor"
    bpm: int = Field(default=72, ge=30, le=200)
    pulse_tick: bool = True


class FilmSpec(BaseModel):
    """Top-level declarative specification for a simulation short."""

    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    template: str = Field(min_length=1)
    mode: Literal["silent_sim", "narrated_sim"] = "silent_sim"
    duration_sec: float = Field(gt=0.0, le=120.0)
    fps: int = Field(default=30, ge=24, le=60)
    resolution: tuple[int, int] = (1080, 1920)
    hook: HookSpec | None = None
    epoch: EpochSpec
    subjects: SubjectsSpec
    scale_map: ScaleMapSpec
    camera: CameraSpec
    hud: HudSpec = Field(default_factory=HudSpec)
    score: ScoreSpec = Field(default_factory=ScoreSpec)
    sheet: SheetSpec = Field(default_factory=SheetSpec)

    @field_validator("resolution")
    @classmethod
    def check_resolution(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError("resolution dimensions must be positive")
        return v

    @model_validator(mode="after")
    def check_timeline_coverage(self) -> FilmSpec:
        if self.epoch.clock_schedule[-1].t_sec + 1e-6 < self.duration_sec:
            raise ValueError("epoch.clock_schedule must cover duration_sec")
        if self.camera.keyframes[-1].t_sec + 1e-6 < self.duration_sec:
            raise ValueError("camera.keyframes must cover duration_sec")
        return self


def load_spec(path: Path | str) -> FilmSpec:
    """Load and validate a YAML film specification file."""
    spec_path = Path(path)
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Spec file {spec_path} did not parse to a YAML mapping")
    return FilmSpec.model_validate(raw)
