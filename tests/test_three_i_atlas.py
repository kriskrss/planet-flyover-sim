"""Tests for 3I/ATLAS (F2-7): the hyperbolic elements behind the film.

All numbers come from the JPL Small-Body Database solution carried in
the film spec (e = 6.123, q = 1.356 AU) and are checked through the
repo's own hyperbolic propagation in sim_core/hyperbolic.py.
"""

import math

import numpy as np

from sim_core.hyperbolic import (
    MU_SUN,
    propagate_hyperbolic,
    window_half_days,
)
from sim_core.constants import KMS_TO_AU_PER_YR

E = 6.123
Q = 1.356
WINDOW_AU = 6.0


def test_window_half_days():
    # 3I crosses 6 AU about 165 days either side of perihelion.
    half = window_half_days(E, Q, WINDOW_AU)
    assert abs(half - 164.93) < 0.5


def test_excess_speed_is_58_kms():
    a_h = Q / (E - 1.0)
    v_inf = math.sqrt(MU_SUN / a_h) / KMS_TO_AU_PER_YR
    assert abs(v_inf - 57.89) < 0.1


def test_perihelion_speed_is_68_kms():
    st = propagate_hyperbolic(eccentricity=E, perihelion_au=Q, t_days=np.array([0.0]))
    assert abs(float(st["r_au"][0]) - Q) < 1e-9
    assert abs(float(st["speed_kms"][0]) - 68.26) < 0.1


def test_faster_than_escape_at_perihelion():
    v_esc = math.sqrt(2.0 * MU_SUN / Q) / KMS_TO_AU_PER_YR
    st = propagate_hyperbolic(eccentricity=E, perihelion_au=Q, t_days=np.array([0.0]))
    assert float(st["speed_kms"][0]) > v_esc
    assert abs(v_esc - 36.17) < 0.1


def test_path_bends_about_19_degrees():
    assert abs(2.0 * math.degrees(math.asin(1.0 / E)) - 18.8) < 0.2


def test_unbound_energy_positive():
    # Hyperbolic energy mu / (2 a_h) is positive: the comet cannot stay.
    a_h = Q / (E - 1.0)
    assert MU_SUN / (2.0 * a_h) > 0.0
    half = window_half_days(E, Q, WINDOW_AU)
    st = propagate_hyperbolic(eccentricity=E, perihelion_au=Q, t_days=np.array([-half]))
    assert abs(float(st["r_au"][0]) - WINDOW_AU) < 1e-6
    assert abs(float(st["speed_kms"][0]) - 60.39) < 0.1
