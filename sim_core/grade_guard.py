"""Final-grade occupancy guard (render polish Spark fix, Dec 17).

Scene occupancy counts pixels with luma > 10/255. A final grade
that lifts the sky background over that floor buys occupancy the
geometry did not earn: shadow_lift 0.08 turned the whole frame
into "scene". The guard caps the lift at the house ambient cap
and rejects any grade whose transformed background luma crosses
the occupancy floor. Mirrored raw in verify.verify_claims, and
the visual-craft gate also measures pre-grade occupancy when
base frames are available, so near-threshold scene pixels cannot
buy the floor either.
"""

from __future__ import annotations

import math
import re

GRADE_SHADOW_LIFT_MAX = 0.01
OCCUPANCY_LUMA_FLOOR = 10.0 / 255.0
_HEX_RE = re.compile(r"^#([0-9A-Fa-f]{6})$")


def _luma(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def graded_rgb(
    rgb: tuple[float, float, float],
    shadow_lift: float = 0.0,
    gamma: float = 1.0,
    gain: float = 1.0,
    saturation: float = 1.0,
) -> tuple[float, float, float]:
    """One pixel through apply_final_grade's transform, clipped."""
    out = []
    for v in rgb:
        x = min(max(float(v), 0.0), 1.0)
        if shadow_lift:
            x = float(shadow_lift) + (1.0 - float(shadow_lift)) * x
        if float(gamma) != 1.0:
            x = x ** (1.0 / float(gamma))
        if float(gain) != 1.0:
            x = x * float(gain)
        out.append(x)
    if float(saturation) != 1.0:
        lum = _luma((out[0], out[1], out[2]))
        out = [lum + (x - lum) * float(saturation) for x in out]
    return tuple(min(max(x, 0.0), 1.0) for x in out)  # type: ignore[return-value]


def grade_is_identity(shadow_lift: float, gamma: float, gain: float,
                      saturation: float) -> bool:
    return (float(shadow_lift) == 0.0 and float(gamma) == 1.0
            and float(gain) == 1.0 and float(saturation) == 1.0)


def grade_occupancy_error(
    bg_hex: str | None,
    shadow_lift: float = 0.0,
    gamma: float = 1.0,
    gain: float = 1.0,
    saturation: float = 1.0,
) -> str | None:
    """Error string when the grade buys occupancy, else None."""
    for name, value in (("grade_shadow_lift", shadow_lift),
                        ("grade_gamma", gamma),
                        ("grade_gain", gain),
                        ("grade_saturation", saturation)):
        if not math.isfinite(float(value)):
            return f"look.{name} must be finite, got {value!r}"
    if not 0.0 <= float(shadow_lift) <= GRADE_SHADOW_LIFT_MAX:
        return (
            f"look.grade_shadow_lift {float(shadow_lift):g} outside "
            f"0 to {GRADE_SHADOW_LIFT_MAX:g} house cap; occupancy "
            "is not bought with shadow lift (declare "
            "look.occupancy_waiver_reason instead)")
    if not 0.5 < float(gamma) < 2.0:
        return f"look.grade_gamma {float(gamma):g} outside 0.5 to 2.0"
    if not 0.5 < float(gain) < 2.0:
        return f"look.grade_gain {float(gain):g} outside 0.5 to 2.0"
    if not 0.0 <= float(saturation) <= 2.0:
        return (
            f"look.grade_saturation {float(saturation):g} "
            "outside 0 to 2.0")
    if grade_is_identity(shadow_lift, gamma, gain, saturation):
        return None
    match = _HEX_RE.match(str(bg_hex or "#05070B"))
    if not match:
        return f"look.bg_hex must be #RRGGBB, got {bg_hex!r}"
    raw = match.group(1)
    bg = tuple(int(raw[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    before = _luma(bg)  # type: ignore[arg-type]
    after = _luma(graded_rgb(bg, shadow_lift, gamma, gain, saturation))  # type: ignore[arg-type]
    # The background must stay at or under the occupancy floor;
    # a background already over it may not be lifted further.
    ceiling = max(OCCUPANCY_LUMA_FLOOR, before)
    if after > ceiling + 1e-9:
        return (
            f"look grade lifts background {bg_hex} luma "
            f"{before * 255.0:.1f}/255 to {after * 255.0:.1f}/255, "
            "over the 10/255 occupancy floor; occupancy is not "
            "bought with grade (declare "
            "look.occupancy_waiver_reason instead)")
    return None
