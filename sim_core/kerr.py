"""Kerr spin quantities and disclosure rules (Rig v6 P6.3).

Bardeen, Press and Teukolsky (1972) ISCO radius, equatorial photon
orbits and critical impact parameters, coordinate orbital periods,
and the mandatory assumed-spin / speedup disclosure checks (truth
rule T6.2). Radii are in gravitational radii r_g = GM/c^2 unless a
name says _rs (r_s = 2 r_g). Spin a* is dimensionless, in [-1, 1];
prograde orbits follow the spin sign.
"""

from __future__ import annotations

import math

G_SI = 6.67430e-11
C_SI = 299792458.0
MSUN_KG = 1.98847e30

#: TON 618 pinned mass (scale ladder record) and proof-film spin.
#: The spin is an assumed model value, not a measurement; every
#: surface that shows it must say so (spin_status assumed_model).
TON618_MASS_MSUN = 5.3e10
TON618_ASSUMED_SPIN = 0.6


def _check_spin(a_star: float) -> float:
    a = float(a_star)
    if not -1.0 <= a <= 1.0:
        raise ValueError("spin a_star must be in [-1, 1]")
    return a


def horizon_rg(a_star: float) -> float:
    """Outer horizon r+ = 1 + sqrt(1 - a*^2), in r_g."""
    a = _check_spin(a_star)
    return 1.0 + math.sqrt(max(0.0, 1.0 - a * a))


def isco_rg(a_star: float, prograde: bool = True) -> float:
    """Bardeen ISCO radius in r_g.

    a* = 0 gives 6 r_g (3 r_s); prograde a* = 0.6 gives 3.829 r_g;
    extremal prograde gives 1 r_g, extremal retrograde 9 r_g.
    """
    # Prograde follows the spin sign: a negative a* flips the spin
    # axis, so the prograde ISCO magnitude uses |a*| (a*=-0.6
    # prograde is 3.829 r_g, not the 7.851 r_g retrograde value).
    a = abs(_check_spin(a_star))
    if not prograde:
        a = -a
    z1 = 1.0 + (1.0 - a * a) ** (1.0 / 3.0) * (
        (1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0))
    z2 = math.sqrt(3.0 * a * a + z1 * z1)
    return 3.0 + z2 - math.copysign(
        math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2))), a)


def isco_rs(a_star: float, prograde: bool = True) -> float:
    """ISCO radius in Schwarzschild radii (disc inner edge)."""
    return isco_rg(a_star, prograde=prograde) / 2.0


def photon_orbit_rg(a_star: float, prograde: bool = True) -> float:
    """Equatorial circular photon orbit radius in r_g.

    r_ph = 2 (1 + cos(2/3 arccos(-/+ a*))): 3 r_g at a* = 0,
    1 r_g extremal prograde, 4 r_g extremal retrograde.
    """
    a = abs(_check_spin(a_star))
    sign = -1.0 if prograde else 1.0
    return 2.0 * (1.0 + math.cos(
        (2.0 / 3.0) * math.acos(max(-1.0, min(1.0, sign * a)))))


def critical_impact_rg(a_star: float, prograde: bool = True) -> float:
    """Signed equatorial critical impact parameter b_c, in r_g.

    b_c = 1/Omega_ph with Omega_ph = 1/(r_ph^(3/2) + a*) prograde
    and -1/(r_ph^(3/2) - a*) retrograde. a* = 0 gives +/-5.196 r_g
    (2.598 r_s, the shadow radius); extremal gives +2 and -7 r_g,
    the Bardeen critical curve endpoints.
    """
    # Signed b_c in the spin-axis frame: prograde magnitude uses
    # |a*|; the sign flips with the spin axis for negative a*.
    raw = _check_spin(a_star)
    a = abs(raw)
    r_ph = photon_orbit_rg(a, prograde=prograde)
    if prograde:
        return math.copysign(r_ph ** 1.5 + a, raw or 1.0)
    return -math.copysign(r_ph ** 1.5 - a, raw or 1.0)


def omega_coord(r_rg: float, a_star: float, prograde: bool = True) -> float:
    """Coordinate angular speed magnitude of an equatorial circular orbit.

    Omega = 1 / (r^(3/2) +/- |a*|) in units of c^3/(GM), with + for
    prograde (co-rotating with the spin axis, regardless of spin sign)
    and - for retrograde. A negative ``a_star`` flips the spin axis just
    as in ``isco_rg`` and ``photon_orbit_rg``, so ``omega_coord(r, -a*)``
    equals ``omega_coord(r, +a*)`` and never fails at ``a* = -1`` ISCO.
    """
    a = abs(_check_spin(a_star))
    if r_rg <= 0:
        raise ValueError("r_rg must be positive")
    denom = float(r_rg) ** 1.5 + (a if prograde else -a)
    if denom <= 0:
        raise ValueError(
            "r_rg inside the retrograde photon region: "
            "coordinate omega singular")
    return 1.0 / denom


def omega_physical_rad_s(r_rg: float, a_star: float,
                         mass_msun: float, prograde: bool = True) -> float:
    """Coordinate angular speed in rad/s for a hole of given mass."""
    if mass_msun <= 0:
        raise ValueError("mass_msun must be positive")
    return omega_coord(r_rg, a_star, prograde=prograde) * C_SI ** 3 / (
        G_SI * float(mass_msun) * MSUN_KG)


def orbital_period_s(r_rg: float, a_star: float,
                     mass_msun: float, prograde: bool = True) -> float:
    """Coordinate orbital period T = 2 pi (r^(3/2) +/- |a*|) GM/c^3."""
    if mass_msun <= 0 or r_rg <= 0:
        raise ValueError("mass and radius must be positive")
    a = abs(_check_spin(a_star))
    denom = float(r_rg) ** 1.5 + (a if prograde else -a)
    if denom <= 0:
        raise ValueError(
            "r_rg inside the retrograde photon region: "
            "orbital period undefined")
    return (2.0 * math.pi * denom
            * G_SI * float(mass_msun) * MSUN_KG / C_SI ** 3)


def isco_period_s(mass_msun: float, a_star: float,
                  prograde: bool = True) -> float:
    """Orbital period at the ISCO, seconds.

    TON 618 (5.3e10 Suns) at assumed a* = 0.6: prograde ISCO 3.829 r_g,
    period about 1.33e7 s, about 154 days.
    """
    return orbital_period_s(
        isco_rg(a_star, prograde=prograde),
        a_star,
        mass_msun,
        prograde=prograde,
    )


def time_compression_x(mass_msun: float, a_star: float,
                       film_sec: float, revolutions: float = 1.0,
                       prograde: bool = True) -> float:
    """Speedup when ``revolutions`` ISCO turns play in ``film_sec``.

    One TON 618 ISCO revolution across the 51 s proof film is a
    speedup of about 260,000x. The factor is computed, never typed
    by hand into a spec.
    """
    if film_sec <= 0 or revolutions <= 0:
        raise ValueError("film_sec and revolutions must be positive")
    return (isco_period_s(mass_msun, a_star, prograde=prograde)
            * float(revolutions) / float(film_sec))


def speedup_label(factor: float) -> str:
    """Rounded on-card speedup, e.g. 260281 -> '260,000x'."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    if factor >= 10000:
        rounded = round(float(factor) / 10000.0) * 10000
        return f"{rounded:,.0f}x"
    return f"{float(factor):,.0f}x"


def disclosure_line(a_star: float, factor: float,
                    spin_status: str = "assumed_model") -> str:
    """Mandatory on-card line: spin status plus speedup (T6.2)."""
    a = _check_spin(a_star)
    spin = (f"Spin a* = {a:g} assumed" if spin_status == "assumed_model"
            else f"Spin a* = {a:g} measured")
    return f"{spin} · Speedup {speedup_label(factor)}"


def check_bh_disclosure(
    *,
    spin_a_star: float | None,
    spin_status: str | None,
    speedup_x: float | None,
    script_text: str = "",
    card_text: str = "",
) -> list[str]:
    """Errors for a black-hole film disclosure set. Empty is pass.

    Rules (T6.2): an animated disc declares its spin; unmeasured
    spin is labelled assumed_model and the word 'assumed' reaches
    the script or a card; the speedup factor is declared and its
    rounded label reaches the script or a card.
    """
    errors: list[str] = []
    if spin_a_star is None:
        errors.append("animated black hole disc declares no spin a_star")
    else:
        _check_spin(spin_a_star)
    if spin_status not in ("assumed_model", "measured"):
        errors.append(
            "spin_status must be 'assumed_model' or 'measured', "
            f"got {spin_status!r}")
    text = f"{script_text}\n{card_text}".lower()
    if spin_status == "assumed_model" and "assumed" not in text:
        errors.append("assumed spin is not labelled 'assumed' in "
                      "SCRIPT.md or on a card")
    if speedup_x is None or float(speedup_x) <= 0:
        errors.append("animated black hole disc declares no speedup factor")
    else:
        label = speedup_label(float(speedup_x)).lower()
        plain = f"{float(speedup_x):,.0f}"
        if label not in text and plain not in text:
            errors.append(
                f"speedup {label} appears in neither SCRIPT.md nor cards")
    return errors


def ton618_proof_numbers(film_sec: float = 51.0) -> dict:
    """Computed truth numbers for the TON 618 proof film."""
    a = TON618_ASSUMED_SPIN
    factor = time_compression_x(TON618_MASS_MSUN, a, film_sec)
    return {
        "mass_msun": TON618_MASS_MSUN,
        "spin_a_star": a,
        "spin_status": "assumed_model",
        "isco_rg": isco_rg(a),
        "isco_rs": isco_rs(a),
        "isco_period_s": isco_period_s(TON618_MASS_MSUN, a),
        "isco_period_days": isco_period_s(TON618_MASS_MSUN, a) / 86400.0,
        "time_compression_x": factor,
        "disclosure": disclosure_line(a, factor),
    }
