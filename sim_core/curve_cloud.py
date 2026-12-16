"""Curve cloud and fov frame truth helpers.

Implementation lives in blender_kit.curve_math so the Blender scene
runner can use it without importing sim_core.
"""

from blender_kit.curve_math import *  # noqa: F401,F403
from blender_kit.curve_math import (  # noqa: F401
    CURVE_TYPES,
    MOON_ANGULAR_DIAMETER_DEG,
    auroral_oval_points,
    curve_cloud_polylines,
    dashed_ring_segments,
    fov_frame_deg,
    fov_frame_scale,
    load_points_csv,
    ring_points,
    validate_curve_cloud_spec,
    validate_fov_frame,
)
