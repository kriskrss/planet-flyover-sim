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
