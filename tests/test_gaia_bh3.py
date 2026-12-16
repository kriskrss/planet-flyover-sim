"""Tests for Gaia BH3 (F2-9): the wobble that weighs the dark partner.

All numbers come from the discovery paper carried in the film spec
(Panuzzo et al. 2024: period 11.6 yr, dark companion
32.70 +/- 0.82 solar masses, visible giant about 0.76 solar
masses, distance 590 pc) and the published orbital solution
(period 4,253 days, eccentricity 0.7291). The semi-major axes are
checked through Kepler's third law, the same split the bake draws.
"""

import math

PERIOD_DAYS = 4253.0
PERIOD_YR = PERIOD_DAYS / 365.25
ECC = 0.7291
M_STAR = 0.76
M_BH = 32.70
DIST_PC = 590.0


def _semi_major_axes():
    a_rel = ((M_STAR + M_BH) * PERIOD_YR**2) ** (1.0 / 3.0)
    return a_rel, a_rel * M_BH / (M_STAR + M_BH), a_rel * M_STAR / (M_STAR + M_BH)


def test_period_is_11_point_6_years():
    assert abs(PERIOD_YR - 11.644) < 0.01


def test_relative_semi_major_axis_about_16_point_6_au():
    a_rel, _, _ = _semi_major_axes()
    assert abs(a_rel - 16.55) < 0.05


def test_mass_split_puts_the_star_on_the_wide_ellipse():
    _, a_star, a_bh = _semi_major_axes()
    assert abs(a_star - 16.178) < 0.01
    assert abs(a_bh - 0.376) < 0.005
    # The ellipse size ratio is the inverse mass ratio, about 43.
    assert abs(a_star / a_bh - M_BH / M_STAR) < 1e-9
    assert abs(M_BH / M_STAR - 43.0) < 0.1


def test_separation_swings_4_point_5_to_28_point_6_au():
    a_rel, _, _ = _semi_major_axes()
    assert abs(a_rel * (1.0 - ECC) - 4.48) < 0.05
    assert abs(a_rel * (1.0 + ECC) - 28.62) < 0.05


def test_wobble_on_the_sky_is_27_milliarcseconds():
    _, a_star, _ = _semi_major_axes()
    # 1 AU at 1 pc subtends 1 arcsecond.
    assert abs(a_star / DIST_PC * 1000.0 - 27.4) < 0.2


def test_star_speed_whips_at_periastron():
    a_rel, _, _ = _semi_major_axes()
    m_tot = M_STAR + M_BH
    for r_au, expected in ((a_rel * (1.0 - ECC), 104.6), (a_rel * (1.0 + ECC), 16.4)):
        v_rel = 29.7847 * math.sqrt(m_tot * (2.0 / r_au - 1.0 / a_rel))
        v_star = v_rel * M_BH / m_tot
        assert abs(v_star - expected) < 0.5
