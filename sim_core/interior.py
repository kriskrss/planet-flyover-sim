"""Concentric planetary interior model (Rig v4 F4.1).

Pinned layer boundaries for Europa and Earth. Fractions are of the body
radius; kilometre values are the cited model values. Ranges stay ranges
in the disclosure; the drawn boundary uses the central value.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InteriorLayer:
    name: str
    r_outer_km: float
    kind: str  # metallic_core | silicate_mantle | subsurface_ocean | ice_crust | rock_crust | liquid_core
    note: str = ""


@dataclass(frozen=True)
class InteriorModel:
    body: str
    radius_km: float
    layers: tuple[InteriorLayer, ...]
    citation: str

    def validate(self) -> None:
        radii = [layer.r_outer_km for layer in self.layers]
        if any(r <= 0 for r in radii) or radii != sorted(radii):
            raise ValueError(f"{self.body}: layer radii must increase from centre")
        if abs(radii[-1] - self.radius_km) > 1e-6:
            raise ValueError(f"{self.body}: outer layer must end at body radius")

    def fractions(self) -> list[float]:
        return [layer.r_outer_km / self.radius_km for layer in self.layers]

    def disclosure(self) -> str:
        parts = ", ".join(
            f"{layer.name} to {layer.r_outer_km:,.0f} km" for layer in self.layers)
        return (f"Interior layers for {self.body} (radius {self.radius_km:,.0f} km): "
                f"{parts}. Layer boundaries are model values, not direct "
                f"measurements. Source: {self.citation}")


# Europa: H2O layer 80-170 km thick in published models, ice shell
# commonly 15-25 km; central values drawn, range disclosed.
EUROPA = InteriorModel(
    body="Europa", radius_km=1560.8,
    layers=(
        InteriorLayer("metallic core", 650.0, "metallic_core",
                      "iron-nickel core, model radius 600-700 km"),
        InteriorLayer("silicate mantle", 1460.8, "silicate_mantle"),
        InteriorLayer("subsurface ocean", 1540.8, "subsurface_ocean",
                      "about 80 km deep in the drawn model"),
        InteriorLayer("ice crust", 1560.8, "ice_crust",
                      "drawn 20 km; published range about 15-25 km"),
    ),
    citation="Anderson et al. 1998 Galileo gravity; Nimmo & Pappalardo 2016 review",
)

EARTH = InteriorModel(
    body="Earth", radius_km=6371.0,
    layers=(
        InteriorLayer("solid inner core", 1220.0, "metallic_core"),
        InteriorLayer("liquid outer core", 3480.0, "liquid_core"),
        InteriorLayer("silicate mantle", 6346.0, "silicate_mantle"),
        InteriorLayer("rock crust", 6371.0, "rock_crust",
                      "mean crust about 25 km; varies 5-70 km"),
    ),
    citation="PREM (Dziewonski & Anderson 1981)",
)

MODELS = {"europa": EUROPA, "earth": EARTH}
for _m in MODELS.values():
    _m.validate()


def get_model(body: str) -> InteriorModel:
    try:
        return MODELS[body.strip().lower()]
    except KeyError:
        raise ValueError(f"no pinned interior model for {body!r}; "
                         f"available: {sorted(MODELS)}") from None


def wedge_open_fraction(u: float, open_u: tuple[float, float] = (0.10, 0.26)) -> float:
    """0 before the wedge opens, 1 after, smoothstep between."""
    lo, hi = open_u
    if u <= lo:
        return 0.0
    if u >= hi:
        return 1.0
    x = (u - lo) / (hi - lo)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# Rig v6 Phase 3 part B: solid cutaway display geometry (pure math).
#
# The wedge is a spherical sector centred on +x, total angle wedge_deg,
# removed from every layer. Each layer therefore draws as a solid
# annular sector: outer spherical surface, inner spherical surface and
# two planar semicircular-annulus cross-section walls at lon = +/-half.
# These helpers give the radii, wall areas and visibility the Blender
# builder (blender_kit.v4_builders.build_interior_cutaway) and the
# headless tests share, so the numbers on screen are the numbers tested.
# ---------------------------------------------------------------------------

import math as _math


@dataclass(frozen=True)
class DisplayLayer:
    """One interior layer mapped to scene units for the cutaway."""

    name: str
    kind: str
    r_inner_km: float
    r_outer_km: float
    r_inner_units: float
    r_outer_units: float
    #: drawn thickness / true-scale thickness; 1.0 is true scale.
    thickness_exaggeration: float

    @property
    def thickness_units(self) -> float:
        return self.r_outer_units - self.r_inner_units


def display_layers(
    model: InteriorModel,
    radius_units: float = 6.0,
    min_thickness_units: float = 0.055,
) -> tuple[DisplayLayer, ...]:
    """Layer radii in scene units, thin shells lifted to a floor.

    True scale first: Europa's 20 km ice shell is 0.077 units at
    radius 6 and stays true. A shell thinner than
    ``min_thickness_units`` (Earth's 25 km crust is 0.024 units) is
    thickened inward, stealing from the layer below, and the theft is
    reported per layer as ``thickness_exaggeration`` so a film can
    disclose it. The outer radius never moves and radii stay strictly
    increasing; the innermost layer keeps r_inner 0.
    """
    if radius_units <= 0:
        raise ValueError("radius_units must be positive")
    if min_thickness_units < 0:
        raise ValueError("min_thickness_units must be non-negative")
    model.validate()
    scale = float(radius_units) / model.radius_km
    outer = [layer.r_outer_km * scale for layer in model.layers]
    # Work outside-in: each boundary may move inward (never outward)
    # to give the shell above it the minimum drawn thickness.
    for i in range(len(outer) - 2, -1, -1):
        floor_inner = outer[i + 1] - float(min_thickness_units)
        if outer[i] > floor_inner:
            outer[i] = floor_inner
    if outer[0] <= 0:
        raise ValueError("min_thickness_units leaves no room for the core")
    layers = []
    prev_km = 0.0
    prev_units = 0.0
    for layer, r_outer_units in zip(model.layers, outer):
        true_thickness = (layer.r_outer_km - prev_km) * scale
        drawn = r_outer_units - prev_units
        layers.append(DisplayLayer(
            name=layer.name, kind=layer.kind,
            r_inner_km=prev_km, r_outer_km=layer.r_outer_km,
            r_inner_units=prev_units, r_outer_units=r_outer_units,
            thickness_exaggeration=(drawn / true_thickness
                                    if true_thickness > 0 else 1.0),
        ))
        prev_km = layer.r_outer_km
        prev_units = r_outer_units
    return tuple(layers)


def cutaway_disclosure(model: InteriorModel, radius_units: float = 6.0,
                       min_thickness_units: float = 0.055) -> str:
    """Disclosure naming any shell drawn thicker than true scale."""
    lifted = [d for d in display_layers(model, radius_units,
                                        min_thickness_units)
              if d.thickness_exaggeration > 1.01]
    if not lifted:
        return (f"{model.body} cutaway layers are drawn at true relative "
                f"thickness. {model.disclosure()}")
    parts = ", ".join(
        f"{d.name} drawn {d.thickness_exaggeration:.1f}x true thickness"
        for d in lifted)
    return (f"{model.body} cutaway: {parts} so the shell reads on "
            f"screen. {model.disclosure()}")


def cross_section_wall_area(r_inner: float, r_outer: float) -> float:
    """Area of one planar cut wall: a semicircular annulus.

    The wall plane contains the polar axis, so the exposed face of a
    shell between r_inner and r_outer is half an annulus,
    (pi/2) * (r_outer^2 - r_inner^2). The core (r_inner 0) exposes a
    half-disc. Two walls per layer.
    """
    if r_inner < 0 or r_outer <= r_inner:
        raise ValueError("require 0 <= r_inner < r_outer")
    return 0.5 * _math.pi * (r_outer ** 2 - r_inner ** 2)


def wedge_volume_fraction(wedge_deg: float) -> float:
    """Fraction of the body removed by the cutaway wedge."""
    if not 0.0 <= wedge_deg <= 360.0:
        raise ValueError("wedge_deg must be in [0, 360]")
    return float(wedge_deg) / 360.0


def cutaway_wall_normals(
    wedge_deg: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Outward normals of the two cut walls (into the removed wedge).

    Walls sit at lon = +half and lon = -half around +x. Each normal is
    horizontal, perpendicular to its wall plane, pointing into the
    void, so a wall is visible exactly when the camera direction has a
    positive dot with its normal.
    """
    if not 0.0 < wedge_deg < 360.0:
        raise ValueError("wedge_deg must be in (0, 360)")
    half = _math.radians(float(wedge_deg)) / 2.0
    s, c = _math.sin(half), _math.cos(half)
    return (s, -c, 0.0), (s, c, 0.0)


def cutaway_wall_visibility(
    camera_dir: tuple[float, float, float], wedge_deg: float = 105.0,
) -> tuple[float, float]:
    """Projected-area factor of each cut wall toward the camera.

    ``camera_dir`` points from the body centre toward the camera. Each
    factor is max(0, dot(normal, camera_hat)): 1 face-on, 0 edge-on or
    back-facing. For any camera inside the wedge cone at least one
    wall has a positive factor, and at the wedge centre both do, which
    is why an oblique cutaway orbit never flattens to 2D circles: one
    real planar wall is always turned toward the viewer until the
    camera leaves the wedge entirely.
    """
    norm = _math.sqrt(sum(float(v) ** 2 for v in camera_dir))
    if norm <= 0:
        raise ValueError("camera_dir must be non-zero")
    cam = tuple(float(v) / norm for v in camera_dir)
    return tuple(  # type: ignore[return-value]
        max(0.0, sum(n * c for n, c in zip(normal, cam)))
        for normal in cutaway_wall_normals(wedge_deg))


def layer_at_radius(model: InteriorModel, radius_km: float) -> InteriorLayer:
    """Layer containing a radius; the surface belongs to the crust."""
    if radius_km < 0 or radius_km > model.radius_km:
        raise ValueError("radius_km outside the body")
    for layer in model.layers:
        if radius_km <= layer.r_outer_km:
            return layer
    return model.layers[-1]  # pragma: no cover - validate() prevents it
