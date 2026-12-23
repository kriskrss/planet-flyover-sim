"""Emissive star shaders, NASA 2K planet PBR materials, and tapered trail ribbons."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.compat_53 import (
    PALETTE_HEX,
    ensure_node_tree,
    hex_to_linear_rgba,
    set_material_render_method,
    srgb_to_linear,
)

try:
    import bpy
except ImportError:
    bpy = None  # type: ignore[assignment]


PLANET_TEXTURES: dict[str, str] = {
    "Mercury": "2k_mercury.jpg",
    "Venus": "2k_venus_atmosphere.jpg",
    "Earth": "2k_earth_daymap.jpg",
    "Mars": "2k_mars.jpg",
    "Jupiter": "2k_jupiter.jpg",
    "Saturn": "2k_saturn.jpg",
    "Uranus": "2k_uranus.jpg",
    "Neptune": "2k_neptune.jpg",
    "Sun": "2k_sun_bright.jpg",
    "Moon": "2k_moon.jpg",
    "Io": "2k_io.jpg",
    "Europa": "2k_europa.jpg",
    "Ganymede": "2k_ganymede.jpg",
    "Callisto": "2k_callisto.jpg",
    "Titan": "2k_titan.jpg",
    "Enceladus": "2k_enceladus.jpg",
    "Phobos": "2k_phobos.jpg",
    "Pluto": "2k_pluto.jpg",
    "Charon": "2k_charon.jpg",
    "Ceres": "2k_ceres.jpg",
}

PLANET_AUX_TEXTURES: dict[str, dict[str, str]] = {
    "Mercury": {"normal": "2k_mercury_normal.png"},
    "Venus": {"surface": "2k_venus_surface.jpg", "clouds": "2k_venus_atmosphere.jpg"},
    "Earth": {
        "clouds": "2k_earth_clouds.jpg",
        "specular": "2k_earth_specular_map.png",
        "normal": "2k_earth_normal_map.png",
        "night": "2k_earth_nightmap.jpg",
    },
    "Mars": {"normal": "2k_mars_normal.png"},
    "Saturn": {"ring": "2k_saturn_ring_radial.png"},
    "Uranus": {"ring": "2k_uranus_ring_radial.png"},
    "Moon": {"normal": "2k_moon_normal.png"},
}

AIRLESS_REGOLITH_BODIES: frozenset[str] = frozenset(
    {
        "Mercury",
        "Moon",
        "Phobos",
        "Ceres",
        "Io",
        "Europa",
        "Ganymede",
        "Callisto",
        "Enceladus",
        "Pluto",
        "Charon",
    }
)

ATMOSPHERE_RIM_COLORS: dict[str, str] = {
    "Venus": "#F4D58D",
    "Earth": "#4CC9F0",
    "Mars": "#E08E6D",
    "Jupiter": "#E5C59A",
    "Saturn": "#EAD6A6",
    "Uranus": "#9AD8E8",
    "Neptune": "#5CA8FF",
    "Titan": "#E8B86D",
}

# Obliquity to orbit (degrees) from NASA Planetary Fact Sheet & JPL SSD.
PLANET_AXIAL_TILT_DEG: dict[str, float] = {
    "Mercury": 0.03,
    "Venus": 177.36,
    "Earth": 23.44,
    "Mars": 25.19,
    "Jupiter": 3.13,
    "Saturn": 26.73,
    "Uranus": 97.77,
    "Neptune": 28.32,
    "Sun": 7.25,
    "Moon": 6.68,
    "Io": 0.05,
    "Europa": 0.10,
    "Ganymede": 0.33,
    "Callisto": 0.19,
    "Titan": 0.30,
    "Enceladus": 0.02,
    "Phobos": 0.00,
    "Pluto": 122.53,
    "Charon": 122.53,
    "Ceres": 4.00,
}


PINNED_DEM_NORMAL_STRENGTH: float = 0.5
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def default_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def default_textures_dir() -> Path:
    """Return the repository read-only textures directory."""
    return default_repo_root() / "data" / "textures"


def default_dem_manifest_path() -> Path:
    """Return the repository DEM / USGS moon mosaic manifest path."""
    return default_repo_root() / "data" / "dem_manifest.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dem_manifest(manifest_path: Path | str | None = None) -> dict[str, Any]:
    """Load and lightly validate data/dem_manifest.json."""
    path = Path(manifest_path) if manifest_path is not None else default_dem_manifest_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("products"), list):
        raise ValueError(f"Malformed DEM manifest at {path}: missing 'products' list")
    return data


def _resolve_manifest_and_root(
    textures_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> tuple[Path, Path | None, Path]:
    """Return (tex_root, manifest_path_or_None, repo_root)."""
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    if manifest_path is not None:
        mpath = Path(manifest_path)
        root = Path(repo_root) if repo_root is not None else mpath.resolve().parent.parent
        return tex_root, mpath, root
    if repo_root is not None:
        root = Path(repo_root)
        mpath = root / "data" / "dem_manifest.json"
        return tex_root, (mpath if mpath.is_file() else None), root
    if textures_dir is None or tex_root.resolve() == default_textures_dir().resolve():
        root = default_repo_root()
        mpath = default_dem_manifest_path()
        return tex_root, (mpath if mpath.is_file() else None), root
    candidate = tex_root.parent / "dem_manifest.json"
    if candidate.is_file():
        return tex_root, candidate, tex_root.parent.parent
    return tex_root, None, default_repo_root()


def resolve_pinned_surface_maps(
    body_name: str,
    *,
    textures_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    repo_root: Path | str | None = None,
    verify_sha256: bool = True,
    venus_radar_surface: bool = False,
) -> dict[str, Any]:
    """Resolve albedo and normal maps for a body from data/dem_manifest.json.

    Pin discipline (fail loud):
    - Pinned USGS ``dem_normal`` products (Mars, Mercury, Venus) take
      precedence over legacy ``data/textures/2k_*_normal.png`` maps. Their
      ``slope_gain`` is already baked into the tangent-space PNG gradients
      by ``tools/fetch_dem.py``, so shaders bind them at
      ``PINNED_DEM_NORMAL_STRENGTH = 0.5`` without re-multiplying by
      ``dem_slope_gain``.
    - Pinned USGS ``mosaic`` products (Moon, Europa, Titan) take precedence
      over legacy ``data/textures/2k_*.jpg`` albedos.
    - A pinned product (non-null ``pin.sha256``) whose file is missing from
      disk raises ``FileNotFoundError``; a SHA-256 mismatch raises
      ``ValueError``. Missing or corrupt pinned binaries never silently
      claim USGS relief or fall back.
    - An UNPINNED product (``pin.sha256 is None``) is skipped so legacy
      textures are used without claiming USGS relief.
    """
    canonical = next(
        (k for k in PLANET_TEXTURES if k.lower() == body_name.strip().lower()),
        None,
    )
    if canonical is None:
        raise KeyError(
            f"Unknown planet '{body_name}'. Available: {sorted(PLANET_TEXTURES)}"
        )

    tex_root, mpath, root = _resolve_manifest_and_root(
        textures_dir=textures_dir,
        manifest_path=manifest_path,
        repo_root=repo_root,
    )
    aux = PLANET_AUX_TEXTURES.get(canonical, {})

    pinned_mosaic: Path | None = None
    pinned_mosaic_id: str | None = None
    pinned_dem_normal: Path | None = None
    pinned_dem_normal_id: str | None = None
    baked_slope_gain: float | None = None

    if mpath is not None:
        manifest = load_dem_manifest(mpath)
        for prod in manifest["products"]:
            if str(prod.get("body", "")).strip().lower() != canonical.lower():
                continue
            pin = prod.get("pin") or {}
            expected_sha = pin.get("sha256")
            if expected_sha is None:
                continue
            if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha):
                raise ValueError(
                    f"Malformed pin.sha256 for {prod.get('id')!r}: {expected_sha!r}"
                )
            local_rel = prod.get("local_path")
            if not local_rel or not isinstance(local_rel, str):
                raise ValueError(
                    f"Pinned product {prod.get('id')!r} has no local_path"
                )
            target = (root / local_rel).resolve()
            if not target.is_file():
                raise FileNotFoundError(
                    f"Pinned USGS {prod.get('kind')} product {prod.get('id')!r} "
                    f"for {canonical} is missing on disk at {target}"
                )
            if verify_sha256:
                actual_sha = _sha256_file(target)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Pinned USGS {prod.get('kind')} product {prod.get('id')!r} "
                        f"for {canonical} failed SHA-256 verification at {target}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            kind = prod.get("kind")
            if kind == "mosaic":
                pinned_mosaic = target
                pinned_mosaic_id = str(prod["id"])
            elif kind == "dem_normal":
                pinned_dem_normal = target
                pinned_dem_normal_id = str(prod["id"])
                gain = prod.get("slope_gain")
                baked_slope_gain = float(gain) if gain is not None else None

    if pinned_mosaic is not None:
        albedo_path: Path | None = pinned_mosaic
        albedo_source: str | None = "usgs_mosaic"
        albedo_product_id: str | None = pinned_mosaic_id
    else:
        tex_name = (
            aux.get("surface", PLANET_TEXTURES[canonical])
            if (canonical == "Venus" and venus_radar_surface)
            else PLANET_TEXTURES[canonical]
        )
        candidate = tex_root / tex_name
        if not candidate.exists() and canonical == "Venus" and "surface" in aux:
            fallback = tex_root / aux["surface"]
            if fallback.exists():
                candidate = fallback
        albedo_path = candidate if candidate.exists() else None
        albedo_source = "legacy_texture" if albedo_path is not None else None
        albedo_product_id = None

    if pinned_dem_normal is not None:
        normal_path: Path | None = pinned_dem_normal
        normal_source: str | None = "usgs_dem_normal"
        normal_product_id: str | None = pinned_dem_normal_id
    elif "normal" in aux and (tex_root / aux["normal"]).exists():
        normal_path = tex_root / aux["normal"]
        normal_source = "legacy_normal"
        normal_product_id = None
    else:
        normal_path = None
        normal_source = None
        normal_product_id = None

    surface_path = (
        (tex_root / aux["surface"])
        if ("surface" in aux and (tex_root / aux["surface"]).exists())
        else None
    )
    clouds_path = (
        (tex_root / aux["clouds"])
        if ("clouds" in aux and (tex_root / aux["clouds"]).exists())
        else None
    )

    return {
        "body": canonical,
        "albedo_path": albedo_path,
        "albedo_source": albedo_source,
        "albedo_product_id": albedo_product_id,
        "normal_path": normal_path,
        "normal_source": normal_source,
        "normal_product_id": normal_product_id,
        "baked_slope_gain": baked_slope_gain,
        "surface_path": surface_path,
        "clouds_path": clouds_path,
    }


def resolve_body_albedo_path(
    body_name: str,
    *,
    textures_dir: Path | str | None = None,
    manifest_path: Path | str | None = None,
    repo_root: Path | str | None = None,
    verify_sha256: bool = True,
) -> Path | None:
    """Resolve the albedo texture path for a known body (or None if unknown)."""
    canonical = next(
        (k for k in PLANET_TEXTURES if k.lower() == body_name.strip().lower()),
        None,
    )
    if canonical is None:
        return None
    resolved = resolve_pinned_surface_maps(
        canonical,
        textures_dir=textures_dir,
        manifest_path=manifest_path,
        repo_root=repo_root,
        verify_sha256=verify_sha256,
    )
    return resolved["albedo_path"]


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError("This function must run inside Blender (bpy is unavailable).")
    return bpy


def bv_to_srgb(bv: float) -> tuple[float, float, float]:
    """Convert astronomical B-V color index to sRGB (r, g, b) in [0, 1].

    Uses Ballesteros (2012) effective temperature approximation followed by
    a smooth Planck-inspired RGB curve tuned for Observatory Dark backgrounds.
    """
    if not math.isfinite(bv):
        bv = 0.6
    c = max(-0.4, min(2.0, float(bv)))

    # Ballesteros formula for stellar effective temperature (Kelvin).
    t_eff = 4600.0 * (1.0 / (0.92 * c + 1.7) + 1.0 / (0.92 * c + 0.62))
    t_eff = max(1800.0, min(35000.0, t_eff))
    t = t_eff / 100.0

    # Tanner Helland blackbody approximation in sRGB [0, 255].
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661
        if t <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0

    r_norm = max(0.0, min(1.0, r / 255.0))
    g_norm = max(0.0, min(1.0, g / 255.0))
    b_norm = max(0.0, min(1.0, b / 255.0))

    # Keep subtle saturation while blending slightly toward clean star white.
    return (
        0.15 + 0.85 * r_norm,
        0.15 + 0.85 * g_norm,
        0.15 + 0.85 * b_norm,
    )


def bv_to_linear_rgb(bv: float) -> tuple[float, float, float]:
    """Convert astronomical B-V color index to linear RGB for Blender shaders."""
    r, g, b = bv_to_srgb(bv)
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b))


def make_emissive_material(
    name: str,
    color: str | tuple[float, float, float] | tuple[float, float, float, float],
    strength: float = 8.0,
) -> Any:
    """Create a pure emission material from a hex string or linear RGB(A) color."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")

    if isinstance(color, str):
        rgba = hex_to_linear_rgba(color, alpha=1.0)
    elif len(color) == 3:
        rgba = (float(color[0]), float(color[1]), float(color[2]), 1.0)
    else:
        rgba = tuple(float(x) for x in color)

    emit.inputs["Color"].default_value = rgba
    emit.inputs["Strength"].default_value = float(strength)
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_star_attribute_material(name: str = "StarPointEmission") -> Any:
    """Create a starfield shader driven by per-point star_color and star_strength attributes."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    attr_col = nt.nodes.new("ShaderNodeAttribute")
    attr_col.attribute_name = "star_color"
    attr_col.attribute_type = "GEOMETRY"

    attr_str = nt.nodes.new("ShaderNodeAttribute")
    attr_str.attribute_name = "star_strength"
    attr_str.attribute_type = "GEOMETRY"

    nt.links.new(attr_col.outputs["Color"], emit.inputs["Color"])
    nt.links.new(attr_str.outputs["Fac"], emit.inputs["Strength"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _load_image_non_color(b: Any, path: Path) -> Any:
    img = b.data.images.load(str(path), check_existing=True)
    if hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = "Non-Color"
    return img


def _orientation_core() -> Any:
    """Load sim_core/orientation.py (IAU 2018 elements) by file path.

    Inside Blender the system python has no astropy and sim_core's
    package __init__ imports it, so the module is loaded straight from
    its file, the same pattern sheet_mesh uses for gravity_sheet.
    """
    try:
        import sim_core.orientation as core

        return core
    except ImportError:
        import importlib.util

        path = Path(__file__).resolve().parents[1] / "sim_core" / "orientation.py"
        spec = importlib.util.spec_from_file_location("orientation_core", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def apply_iau_orientation(obj: Any, body_name: str, jd_tt: float) -> None:
    """Orient a body object with the IAU 2018 pole and prime meridian.

    Opt-in replacement for the legacy static X-axis tilt
    (PLANET_AXIAL_TILT_DEG): sets the object's rotation to the IAU
    body-fixed -> ICRF quaternion at the given TT Julian date, in scene
    coordinates (the repo's scene frame is ICRF-aligned, z north).
    Ring children parented to the object inherit the ring plane, which
    is perpendicular to the pole by construction.
    """
    core = _orientation_core()
    q = core.rotation_quaternion(body_name, float(jd_tt))
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def make_planet_pbr_material(
    planet_name: str,
    textures_dir: Path | str | None = None,
    roughness: float = 0.88,
    ambient_emission: float = 0.01,
    sun_emission_strength: float = 6.5,
    use_normal_map: bool = True,
    normal_strength: float | None = None,
    use_cloud_layer: bool = True,
    venus_radar_surface: bool = False,
    use_night_lights: bool = True,
    night_emission_strength: float = 0.85,
    sun_direction: tuple[float, float, float] | None = None,
    insolation_factor: float = 1.0,
) -> Any:
    """Create a 2K NASA/USGS textured material for a planet, moon, dwarf planet, or Sun.

    Routes Mars, Mercury, Venus, Moon, Europa, and Titan through
    ``resolve_pinned_surface_maps`` (reading ``data/dem_manifest.json``):
    pinned USGS DEM normal maps bind at ``PINNED_DEM_NORMAL_STRENGTH`` (0.5)
    by default because their slope gain is already baked into the PNG
    gradients, and pinned USGS moon mosaics bind as albedo.
    For Venus in default cloud mode (``venus_radar_surface=False`` and
    ``use_cloud_layer=True``), the creamy sulfuric-acid cloud deck stays
    smooth on top while the Magellan DEM normal sits on the underlying
    surface BSDF beneath.
    """
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    resolved = resolve_pinned_surface_maps(
        planet_name,
        textures_dir=textures_dir,
        venus_radar_surface=venus_radar_surface,
    )
    canonical = resolved["body"]
    aux = PLANET_AUX_TEXTURES.get(canonical, {})
    tex_path = resolved["albedo_path"]
    if tex_path is None:
        raise FileNotFoundError(
            f"Missing texture for {canonical} under {tex_root}"
        )

    eff_normal_strength = (
        PINNED_DEM_NORMAL_STRENGTH
        if (normal_strength is None and resolved["normal_source"] == "usgs_dem_normal")
        else (0.35 if normal_strength is None else float(normal_strength))
    )

    mat = b.data.materials.new(f"Mat_{canonical}")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = b.data.images.load(str(tex_path), check_existing=True)

    if canonical == "Sun":
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = float(sun_emission_strength)
        nt.links.new(tex_node.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        return mat

    eff_roughness = max(float(roughness), 0.92) if canonical in AIRLESS_REGOLITH_BODIES else float(roughness)

    # Venus layered shader: preserve the smooth sulfuric-acid cloud deck on
    # top while binding the pinned Magellan DEM normal map onto the radar
    # surface BSDF beneath (never as bumps on the cloud tops).
    if (
        canonical == "Venus"
        and not venus_radar_surface
        and use_cloud_layer
        and resolved["clouds_path"] is not None
    ):
        insol_val = nt.nodes.new("ShaderNodeValue")
        insol_val.name = "InsolationFactor"
        insol_val.outputs[0].default_value = float(insolation_factor)

        # Top cloud deck BSDF (smooth atmospheric clouds, no DEM normal).
        cloud_scale = nt.nodes.new("ShaderNodeVectorMath")
        cloud_scale.operation = "SCALE"
        nt.links.new(tex_node.outputs["Color"], cloud_scale.inputs[0])
        nt.links.new(insol_val.outputs["Value"], cloud_scale.inputs["Scale"])

        cloud_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        cloud_bsdf.name = "VenusCloudBSDF"
        cloud_bsdf.inputs["Roughness"].default_value = max(eff_roughness, 0.90)
        if "Specular IOR Level" in cloud_bsdf.inputs:
            cloud_bsdf.inputs["Specular IOR Level"].default_value = 0.10
        nt.links.new(cloud_scale.outputs["Vector"], cloud_bsdf.inputs["Base Color"])
        if ambient_emission > 0.0:
            nt.links.new(cloud_scale.outputs["Vector"], cloud_bsdf.inputs["Emission Color"])
            cloud_bsdf.inputs["Emission Strength"].default_value = float(ambient_emission)

        # Underlying surface BSDF carrying the Magellan DEM normal map.
        surf_path = resolved["surface_path"] or tex_path
        surf_tex = nt.nodes.new("ShaderNodeTexImage")
        surf_tex.name = "VenusSurfaceTexture"
        surf_tex.image = b.data.images.load(str(surf_path), check_existing=True)
        surf_scale = nt.nodes.new("ShaderNodeVectorMath")
        surf_scale.operation = "SCALE"
        nt.links.new(surf_tex.outputs["Color"], surf_scale.inputs[0])
        nt.links.new(insol_val.outputs["Value"], surf_scale.inputs["Scale"])

        surf_bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        surf_bsdf.name = "VenusSurfaceBSDF"
        surf_bsdf.inputs["Roughness"].default_value = eff_roughness
        if "Specular IOR Level" in surf_bsdf.inputs:
            surf_bsdf.inputs["Specular IOR Level"].default_value = 0.15
        nt.links.new(surf_scale.outputs["Vector"], surf_bsdf.inputs["Base Color"])
        if ambient_emission > 0.0:
            nt.links.new(surf_scale.outputs["Vector"], surf_bsdf.inputs["Emission Color"])
            surf_bsdf.inputs["Emission Strength"].default_value = float(ambient_emission)

        norm_path = resolved["normal_path"]
        if use_normal_map and norm_path is not None:
            norm_img = nt.nodes.new("ShaderNodeTexImage")
            norm_img.name = "VenusSurfaceNormal"
            norm_img.image = _load_image_non_color(b, norm_path)
            norm_map = nt.nodes.new("ShaderNodeNormalMap")
            norm_map.inputs["Strength"].default_value = eff_normal_strength
            nt.links.new(norm_img.outputs["Color"], norm_map.inputs["Color"])
            nt.links.new(norm_map.outputs["Normal"], surf_bsdf.inputs["Normal"])

        cloud_mix = nt.nodes.new("ShaderNodeMixShader")
        cloud_mix.name = "VenusCloudMix"
        cloud_mix.inputs["Fac"].default_value = 0.92
        nt.links.new(surf_bsdf.outputs["BSDF"], cloud_mix.inputs[1])
        nt.links.new(cloud_bsdf.outputs["BSDF"], cloud_mix.inputs[2])
        nt.links.new(cloud_mix.outputs["Shader"], out.inputs["Surface"])
        return mat

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = eff_roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = (
            0.08 if canonical in AIRLESS_REGOLITH_BODIES else 0.15
        )

    color_socket = tex_node.outputs["Color"]

    # Earth cloud-deck blend + ocean/land specular roughness modulation.
    cloud_fac = None
    if canonical == "Earth" and use_cloud_layer and "clouds" in aux:
        cloud_path = tex_root / aux["clouds"]
        if cloud_path.exists():
            cloud_node = nt.nodes.new("ShaderNodeTexImage")
            cloud_node.name = "EarthCloudTexture"
            cloud_node.image = b.data.images.load(str(cloud_path), check_existing=True)
            cloud_rgb = nt.nodes.new("ShaderNodeRGBToBW")
            cloud_rgb.name = "EarthCloudLuminance"
            nt.links.new(cloud_node.outputs["Color"], cloud_rgb.inputs["Color"])
            cloud_fac = nt.nodes.new("ShaderNodeMath")
            cloud_fac.name = "EarthCloudAlpha"
            cloud_fac.operation = "MULTIPLY"
            cloud_fac.inputs[1].default_value = 0.72
            nt.links.new(cloud_rgb.outputs["Val"], cloud_fac.inputs[0])
            mix_clouds = nt.nodes.new("ShaderNodeMixRGB")
            mix_clouds.name = "EarthCloudColorMix"
            mix_clouds.blend_type = "MIX"
            mix_clouds.inputs["Color2"].default_value = (1.0, 1.0, 1.0, 1.0)
            nt.links.new(cloud_fac.outputs["Value"], mix_clouds.inputs["Fac"])
            nt.links.new(color_socket, mix_clouds.inputs["Color1"])
            color_socket = mix_clouds.outputs["Color"]

    if canonical == "Earth" and "specular" in aux:
        spec_path = tex_root / aux["specular"]
        if spec_path.exists():
            spec_node = nt.nodes.new("ShaderNodeTexImage")
            spec_node.name = "EarthSpecularTexture"
            spec_node.image = _load_image_non_color(b, spec_path)
            rough_map = nt.nodes.new("ShaderNodeMapRange")
            rough_map.name = "EarthSurfaceRoughness"
            rough_map.inputs["From Min"].default_value = 0.0
            rough_map.inputs["From Max"].default_value = 1.0
            rough_map.inputs["To Min"].default_value = 0.90
            rough_map.inputs["To Max"].default_value = 0.42
            rough_map.clamp = True
            nt.links.new(spec_node.outputs["Color"], rough_map.inputs["Value"])
            if cloud_fac is not None:
                # Mask ocean specular glint beneath cloud tops:
                # roughness = lerp(surface_roughness, 0.95, cloud_alpha).
                rough_mix = nt.nodes.new("ShaderNodeMix")
                rough_mix.name = "EarthCloudRoughnessMask"
                rough_mix.data_type = "FLOAT"
                rough_mix.clamp_factor = True
                rough_mix.inputs[3].default_value = 0.95  # B_Float (matte clouds)
                nt.links.new(cloud_fac.outputs["Value"], rough_mix.inputs[0])  # Factor_Float
                nt.links.new(rough_map.outputs["Result"], rough_mix.inputs[2])  # A_Float
                nt.links.new(rough_mix.outputs[0], bsdf.inputs["Roughness"])  # Result_Float
            else:
                nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Tangent-space normal relief (pinned USGS DEM normals for Mars/Mercury/Venus;
    # pinned legacy normals for Earth and Moon when present).
    norm_path = resolved["normal_path"]
    if use_normal_map and norm_path is not None:
        norm_img = nt.nodes.new("ShaderNodeTexImage")
        norm_img.image = _load_image_non_color(b, norm_path)
        norm_map = nt.nodes.new("ShaderNodeNormalMap")
        norm_map.inputs["Strength"].default_value = eff_normal_strength
        nt.links.new(norm_img.outputs["Color"], norm_map.inputs["Color"])
        nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    insol_val = nt.nodes.new("ShaderNodeValue")
    insol_val.name = "InsolationFactor"
    insol_val.outputs[0].default_value = float(insolation_factor)
    insol_scale = nt.nodes.new("ShaderNodeVectorMath")
    insol_scale.operation = "SCALE"
    nt.links.new(color_socket, insol_scale.inputs[0])
    nt.links.new(insol_val.outputs["Value"], insol_scale.inputs["Scale"])
    lit_color_socket = insol_scale.outputs["Vector"]

    nt.links.new(lit_color_socket, bsdf.inputs["Base Color"])
    # Low fill emission preserves dark-side terminator readability below bloom threshold.
    if ambient_emission > 0.0:
        nt.links.new(lit_color_socket, bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = float(ambient_emission)

    surface_socket = bsdf.outputs["BSDF"]

    # Earth night-side city lights (PLANET_AUX_TEXTURES["Earth"]["night"]):
    # emissive night map masked to the dark side by the Sun-direction dot
    # product against the surface normal, with a smooth terminator band, and
    # added over the day BSDF so lights stay below the bloom threshold.
    if canonical == "Earth" and use_night_lights and "night" in aux:
        night_path = tex_root / aux["night"]
        if night_path.exists():
            night_node = nt.nodes.new("ShaderNodeTexImage")
            night_node.image = b.data.images.load(str(night_path), check_existing=True)
            sun_vec = (
                tuple(float(v) for v in sun_direction)
                if sun_direction is not None
                else (1.0, 0.0, 0.0)
            )
            norm = math.sqrt(sum(v * v for v in sun_vec)) or 1.0
            sun_vec = tuple(v / norm for v in sun_vec)
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            sun_xyz = nt.nodes.new("ShaderNodeCombineXYZ")
            sun_xyz.name = "SunDirection"
            sun_xyz.inputs["X"].default_value = sun_vec[0]
            sun_xyz.inputs["Y"].default_value = sun_vec[1]
            sun_xyz.inputs["Z"].default_value = sun_vec[2]
            dot = nt.nodes.new("ShaderNodeVectorMath")
            dot.operation = "DOT_PRODUCT"
            nt.links.new(geo.outputs["Normal"], dot.inputs[0])
            nt.links.new(sun_xyz.outputs["Vector"], dot.inputs[1])
            # Terminator band from sim_core.stellar_color (Rig v5):
            # night_side_factor softness 0.08, so dot >= 0.08 is day (0)
            # and dot <= -0.08 is night (1), smooth between.
            night_mask = nt.nodes.new("ShaderNodeMapRange")
            night_mask.clamp = True
            night_mask.inputs["From Min"].default_value = 0.08
            night_mask.inputs["From Max"].default_value = -0.08
            night_mask.inputs["To Min"].default_value = 0.0
            night_mask.inputs["To Max"].default_value = 1.0
            nt.links.new(dot.outputs["Value"], night_mask.inputs["Value"])
            night_scaled = nt.nodes.new("ShaderNodeVectorMath")
            night_scaled.operation = "SCALE"
            nt.links.new(night_node.outputs["Color"], night_scaled.inputs[0])
            nt.links.new(night_mask.outputs["Result"], night_scaled.inputs["Scale"])
            night_emit = nt.nodes.new("ShaderNodeEmission")
            night_emit.inputs["Strength"].default_value = float(night_emission_strength)
            nt.links.new(night_scaled.outputs["Vector"], night_emit.inputs["Color"])
            add_shader = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(surface_socket, add_shader.inputs[0])
            nt.links.new(night_emit.outputs["Emission"], add_shader.inputs[1])
            surface_socket = add_shader.outputs["Shader"]

    nt.links.new(surface_socket, out.inputs["Surface"])
    return mat


def _build_ring_material(
    mat_name: str,
    tex_path: Path,
    ambient_emission: float = 0.01,
    backscatter_emission: float = 0.12,
    sun_direction: tuple[float, float, float] | None = None,
    planet_radius: float | None = None,
    umbra_min_factor: float = 0.04,
) -> Any:
    b = _require_bpy()
    if not tex_path.exists():
        raise FileNotFoundError(f"Missing ring texture {tex_path}")
    mat = b.data.materials.new(mat_name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.65

    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = b.data.images.load(str(tex_path), check_existing=True)

    color_socket = tex_node.outputs["Color"]
    emit_strength_socket = None
    if sun_direction is not None and planet_radius is not None and float(planet_radius) > 0.0:
        # Analytical cylindrical planet umbra behind the planet along -sun_direction.
        s_vec = tuple(float(v) for v in sun_direction)
        s_len = math.sqrt(sum(v * v for v in s_vec)) or 1.0
        s_unit = tuple(v / s_len for v in s_vec)
        r_p = float(planet_radius)

        geo = nt.nodes.new("ShaderNodeNewGeometry")
        oinfo = nt.nodes.new("ShaderNodeObjectInfo")
        p_rel = nt.nodes.new("ShaderNodeVectorMath")
        p_rel.operation = "SUBTRACT"
        nt.links.new(geo.outputs["Position"], p_rel.inputs[0])
        nt.links.new(oinfo.outputs["Location"], p_rel.inputs[1])

        sun_xyz = nt.nodes.new("ShaderNodeCombineXYZ")
        sun_xyz.name = "SunDirection"
        sun_xyz.inputs["X"].default_value = s_unit[0]
        sun_xyz.inputs["Y"].default_value = s_unit[1]
        sun_xyz.inputs["Z"].default_value = s_unit[2]

        proj = nt.nodes.new("ShaderNodeVectorMath")
        proj.operation = "DOT_PRODUCT"
        nt.links.new(p_rel.outputs["Vector"], proj.inputs[0])
        nt.links.new(sun_xyz.outputs["Vector"], proj.inputs[1])

        p_along = nt.nodes.new("ShaderNodeVectorMath")
        p_along.operation = "SCALE"
        nt.links.new(sun_xyz.outputs["Vector"], p_along.inputs[0])
        nt.links.new(proj.outputs["Value"], p_along.inputs["Scale"])

        p_perp = nt.nodes.new("ShaderNodeVectorMath")
        p_perp.operation = "SUBTRACT"
        nt.links.new(p_rel.outputs["Vector"], p_perp.inputs[0])
        nt.links.new(p_along.outputs["Vector"], p_perp.inputs[1])

        d_perp = nt.nodes.new("ShaderNodeVectorMath")
        d_perp.operation = "LENGTH"
        nt.links.new(p_perp.outputs["Vector"], d_perp.inputs[0])

        night_side = nt.nodes.new("ShaderNodeMapRange")
        night_side.clamp = True
        night_side.inputs["From Min"].default_value = 0.0
        night_side.inputs["From Max"].default_value = -0.05 * r_p
        night_side.inputs["To Min"].default_value = 0.0
        night_side.inputs["To Max"].default_value = 1.0
        nt.links.new(proj.outputs["Value"], night_side.inputs["Value"])

        in_cyl = nt.nodes.new("ShaderNodeMapRange")
        in_cyl.clamp = True
        in_cyl.inputs["From Min"].default_value = 1.04 * r_p
        in_cyl.inputs["From Max"].default_value = 0.96 * r_p
        in_cyl.inputs["To Min"].default_value = 0.0
        in_cyl.inputs["To Max"].default_value = 1.0
        nt.links.new(d_perp.outputs["Value"], in_cyl.inputs["Value"])

        in_shadow = nt.nodes.new("ShaderNodeMath")
        in_shadow.operation = "MULTIPLY"
        nt.links.new(night_side.outputs["Result"], in_shadow.inputs[0])
        nt.links.new(in_cyl.outputs["Result"], in_shadow.inputs[1])

        lit_fac = nt.nodes.new("ShaderNodeMapRange")
        lit_fac.clamp = True
        lit_fac.inputs["From Min"].default_value = 0.0
        lit_fac.inputs["From Max"].default_value = 1.0
        lit_fac.inputs["To Min"].default_value = 1.0
        lit_fac.inputs["To Max"].default_value = float(umbra_min_factor)
        nt.links.new(in_shadow.outputs["Value"], lit_fac.inputs["Value"])

        col_scaled = nt.nodes.new("ShaderNodeVectorMath")
        col_scaled.operation = "SCALE"
        nt.links.new(color_socket, col_scaled.inputs[0])
        nt.links.new(lit_fac.outputs["Result"], col_scaled.inputs["Scale"])
        color_socket = col_scaled.outputs["Vector"]

        emit_mul = nt.nodes.new("ShaderNodeMath")
        emit_mul.operation = "MULTIPLY"
        # Ambient (<=0.01) plus declared ring backscatter, both umbra-cut.
        emit_mul.inputs[1].default_value = float(ambient_emission) + float(backscatter_emission)
        nt.links.new(lit_fac.outputs["Result"], emit_mul.inputs[0])
        emit_strength_socket = emit_mul.outputs["Value"]

    nt.links.new(color_socket, bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    ring_emission = float(ambient_emission) + float(backscatter_emission)
    if ring_emission > 0.0:
        nt.links.new(color_socket, bsdf.inputs["Emission Color"])
        if emit_strength_socket is not None:
            nt.links.new(emit_strength_socket, bsdf.inputs["Emission Strength"])
        else:
            bsdf.inputs["Emission Strength"].default_value = ring_emission
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    set_material_render_method(mat, "DITHERED")
    return mat


def make_saturn_ring_material(
    textures_dir: Path | str | None = None,
    ambient_emission: float = 0.01,
    backscatter_emission: float = 0.12,
    sun_direction: tuple[float, float, float] | None = None,
    planet_radius: float | None = None,
) -> Any:
    """Create Saturn's ring material using 2k_saturn_ring_radial.png (fallback 2k_saturn_ring_alpha.png)."""
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    radial_path = tex_root / "2k_saturn_ring_radial.png"
    tex_path = radial_path if radial_path.exists() else (tex_root / "2k_saturn_ring_alpha.png")
    return _build_ring_material(
        "Mat_SaturnRing",
        tex_path,
        ambient_emission=ambient_emission,
        backscatter_emission=backscatter_emission,
        sun_direction=sun_direction,
        planet_radius=planet_radius,
    )


def make_uranus_ring_material(
    textures_dir: Path | str | None = None,
    ambient_emission: float = 0.01,
    backscatter_emission: float = 0.06,
    sun_direction: tuple[float, float, float] | None = None,
    planet_radius: float | None = None,
) -> Any:
    """Create Uranus's narrow ring material using 2k_uranus_ring_radial.png."""
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    return _build_ring_material(
        "Mat_UranusRing",
        tex_root / "2k_uranus_ring_radial.png",
        ambient_emission=ambient_emission,
        backscatter_emission=backscatter_emission,
        sun_direction=sun_direction,
        planet_radius=planet_radius,
    )


def _build_planetary_ring_object(
    name: str,
    inner_radius: float,
    outer_radius: float,
    ring_material: Any,
    segments: int = 96,
) -> Any:
    b = _require_bpy()
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    uvs: list[tuple[float, float]] = []

    for i in range(segments + 1):
        ang = 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        verts.append((ca * inner_radius, sa * inner_radius, 0.0))
        uvs.append((0.0, 0.5))
        verts.append((ca * outer_radius, sa * outer_radius, 0.0))
        uvs.append((1.0, 0.5))

    for i in range(segments):
        idx = i * 2
        faces.append((idx, idx + 1, idx + 3, idx + 2))

    mesh = b.data.meshes.new(f"{name}_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        poly.use_smooth = True
        for loop_idx in poly.loop_indices:
            uv_layer.data[loop_idx].uv = uvs[mesh.loops[loop_idx].vertex_index]

    ring_obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(ring_obj)
    ring_obj.data.materials.append(ring_material)
    return ring_obj


def _build_saturn_ring_object(
    name: str,
    inner_radius: float,
    outer_radius: float,
    segments: int = 96,
    textures_dir: Path | str | None = None,
    sun_direction: tuple[float, float, float] | None = None,
    planet_radius: float | None = None,
) -> Any:
    return _build_planetary_ring_object(
        name=name,
        inner_radius=inner_radius,
        outer_radius=outer_radius,
        ring_material=make_saturn_ring_material(
            textures_dir=textures_dir,
            sun_direction=sun_direction,
            planet_radius=planet_radius,
        ),
        segments=segments,
    )



# Procedural palettes for ladder rungs with no pinned texture
# (exoplanets, small moons). Colour is a class cue, disclosed in
# film scripts as procedural morphology, not a surface map.
_PROCEDURAL_BODY_PALETTES = {
    "Kepler-22b": ((0.10, 0.35, 0.55), (0.55, 0.75, 0.80)),
    "HAT-P-67 b": ((0.75, 0.55, 0.35), (0.95, 0.85, 0.65)),
    "Deimos": ((0.35, 0.30, 0.27), (0.60, 0.55, 0.50)),
    "Mimas": ((0.55, 0.58, 0.62), (0.85, 0.88, 0.92)),
    "Miranda": ((0.45, 0.55, 0.60), (0.80, 0.88, 0.90)),
    "Charon": ((0.40, 0.38, 0.36), (0.70, 0.68, 0.64)),
    "Callisto": ((0.30, 0.28, 0.26), (0.65, 0.62, 0.58)),
}


def make_procedural_body_material(name: str,
                                  ambient_emission: float = 0.01):
    """Noise-mixed rock/ice material for untextured ladder rungs."""
    b = _require_bpy()
    dark, light = _PROCEDURAL_BODY_PALETTES.get(
        name, ((0.35, 0.33, 0.30), (0.70, 0.68, 0.64)))
    mat = b.data.materials.new(f"Mat_{name}_Procedural")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = float(
            ambient_emission)
    coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1.0)
    ramp.color_ramp.elements[1].color = (*light, 1.0)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    links = mat.node_tree.links
    links.new(coord.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_hero_planet(
    name: str,
    radius: float,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    axial_tilt_deg: float | None = None,
    textures_dir: Path | str | None = None,
    segments: int = 64,
    rings: int = 32,
    add_saturn_ring: bool = True,
    add_uranus_ring: bool = True,
    surface_style: str | None = None,
    insolation_factor: float = 1.0,
    sun_direction: tuple[float, float, float] | None = None,
    ambient_emission: float = 0.01,
    hero_world_texture: bool | None = None,
    dem_slope_gain: float = 1.0,
) -> Any:
    """Build a 2K-textured smooth UV sphere planet/moon with real axial tilt and optional rings.

    ``sun_direction`` is the unit vector toward the Sun in scene space
    (bake ``sun_dir_scene``); the declared fallback is +X. It drives the
    atmosphere-rim NdotL mask, the ring umbra, and Earth's night mask,
    and scene_runner rewrites every ``SunDirection`` node per frame.

    ``hero_world_texture`` is the Rig v6 Phase 3 declaration
    scene_runner passes for every known body. This builder is the
    textured hero body by construction, so True, False (explicit
    undeclared) and None all keep the legacy texture stack; False
    must not strip textures from films that never declared the
    feature. The Sun keeps its star surface material either way:
    in the eclipse film the declaration is for the Earth hero, and
    the Sun body built first must not fail on the kwarg.
    ``dem_slope_gain`` is the Phase 3 declared slope gain. For bodies with
    a pinned USGS ``dem_normal`` in ``data/dem_manifest.json`` (Mars 1.5x,
    Mercury 1.5x, Venus 2.0x), that gain is already baked into the PNG
    gradients by ``tools/fetch_dem.py``, so the shader binds
    ``PINNED_DEM_NORMAL_STRENGTH = 0.5`` directly without re-multiplying
    by ``dem_slope_gain``. For legacy non-manifest normals (Earth, Moon
    LOLA), ``normal_strength = 0.35 * dem_slope_gain``.
    """
    if hero_world_texture is not None and not isinstance(
            hero_world_texture, bool):
        raise ValueError(
            f"hero_world_texture must be true or false, "
            f"got {hero_world_texture!r}")
    if isinstance(dem_slope_gain, bool) or not isinstance(
            dem_slope_gain, (int, float)) \
            or not math.isfinite(float(dem_slope_gain)) \
            or float(dem_slope_gain) <= 0.0:
        raise ValueError(
            f"dem_slope_gain must be a positive number, "
            f"got {dem_slope_gain!r}")
    b = _require_bpy()
    b.ops.mesh.primitive_uv_sphere_add(
        segments=int(segments),
        ring_count=int(rings),
        radius=float(radius),
        location=tuple(float(v) for v in location),
    )
    obj = b.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True

    canonical = next((k for k in PLANET_AXIAL_TILT_DEG if k.lower() == name.strip().lower()), name)
    tilt = axial_tilt_deg if axial_tilt_deg is not None else PLANET_AXIAL_TILT_DEG.get(canonical, 0.0)
    obj.rotation_euler = (math.radians(float(tilt)), 0.0, 0.0)

    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    eff_sun_dir = sun_direction if sun_direction is not None else (
        (1.0, 0.0, 0.0) if surface_style == "observatory_physical" else None)

    resolved = (
        resolve_pinned_surface_maps(canonical, textures_dir=textures_dir)
        if canonical in PLANET_TEXTURES
        else None
    )
    if resolved is not None and resolved["normal_source"] == "usgs_dem_normal":
        normal_strength = PINNED_DEM_NORMAL_STRENGTH
    else:
        normal_strength = 0.35 * float(dem_slope_gain)

    if canonical not in PLANET_TEXTURES and canonical != "Sun":
        # Ladder rung with no pinned texture (exoplanet, small
        # moon): procedural class material, never a crash.
        mat = make_procedural_body_material(
            canonical, ambient_emission=ambient_emission)
    elif surface_style == "observatory_physical":
        if canonical == "Sun":
            mat = make_star_surface_material(
                f"Mat_{canonical}_Star", teff_k=5778.0,
                radius_units=float(radius))
        elif canonical in AIRLESS_REGOLITH_BODIES:
            assert resolved is not None
            tex_file = resolved["albedo_path"]
            norm_file = resolved["normal_path"]
            if tex_file is None or not tex_file.exists():
                raise FileNotFoundError(
                    f"Missing regolith albedo for {canonical} under {tex_root}")
            mat = make_regolith_material(
                f"Mat_{canonical}_Regolith",
                albedo_path=tex_file,
                normal_path=norm_file if (norm_file is not None and norm_file.exists()) else None,
                normal_strength=normal_strength,
                insolation_factor=insolation_factor,
                ambient_emission=ambient_emission,
            )
        else:
            mat = make_planet_pbr_material(
                canonical,
                textures_dir=textures_dir,
                sun_direction=eff_sun_dir,
                insolation_factor=insolation_factor,
                ambient_emission=ambient_emission,
                normal_strength=normal_strength,
            )
    elif surface_style == "schematic_matte":
        mat = make_planet_pbr_material(
            canonical,
            textures_dir=textures_dir,
            roughness=0.96,
            ambient_emission=ambient_emission,
            use_normal_map=False,
            use_night_lights=False,
            insolation_factor=insolation_factor,
        )
    else:
        mat = make_planet_pbr_material(
            canonical,
            textures_dir=textures_dir,
            sun_direction=eff_sun_dir,
            insolation_factor=insolation_factor,
            ambient_emission=ambient_emission,
            normal_strength=normal_strength,
        )
    obj.data.materials.append(mat)

    if (
        surface_style == "observatory_physical"
        and canonical in ATMOSPHERE_RIM_COLORS
        and canonical != "Sun"
    ):
        b.ops.mesh.primitive_uv_sphere_add(
            segments=int(segments),
            ring_count=int(rings),
            radius=float(radius) * 1.025,
            location=(0.0, 0.0, 0.0),
        )
        rim_obj = b.context.active_object
        rim_obj.name = f"{name}_AtmosphereRim"
        for poly in rim_obj.data.polygons:
            poly.use_smooth = True
        rim_obj.data.materials.append(
            make_atmosphere_rim_material(
                f"Mat_{canonical}_Rim",
                color_hex=ATMOSPHERE_RIM_COLORS[canonical],
                power=3.0,
                strength=1.2,
                sun_direction=eff_sun_dir,
            )
        )
        rim_obj.parent = obj
        rim_obj.location = (0.0, 0.0, 0.0)

    if surface_style == "observatory_physical" and canonical == "Sun":
        # Decaying halo shell child (1.6x R). Without it the
        # ephemeris Sun was a hard-edged pale disc: V4 halo_excess
        # measured 0.012 at Venus frame 0 and Voyager u=0.25
        # (Dec 18, 2026 restage), under the 0.035 floor.
        b.ops.mesh.primitive_uv_sphere_add(
            segments=int(segments),
            ring_count=int(rings),
            radius=float(radius) * HALO_SHELL_RADIUS_FACTOR,
            location=(0.0, 0.0, 0.0),
        )
        halo_obj = b.context.active_object
        halo_obj.name = f"{name}_halo"
        for poly in halo_obj.data.polygons:
            poly.use_smooth = True
        halo_obj.data.materials.append(
            make_halo_shell_material(
                f"Mat_{canonical}_Halo", teff_k=5778.0))
        halo_obj.parent = obj
        halo_obj.location = (0.0, 0.0, 0.0)

    if canonical == "Saturn" and add_saturn_ring:
        ring_obj = _build_saturn_ring_object(
            name=f"{name}_Ring",
            inner_radius=float(radius) * 1.20,
            outer_radius=float(radius) * 2.35,
            textures_dir=textures_dir,
            sun_direction=eff_sun_dir,
            planet_radius=float(radius) if eff_sun_dir is not None else None,
        )
        ring_obj.parent = obj
        ring_obj.location = (0.0, 0.0, 0.0)
    elif canonical == "Uranus" and add_uranus_ring:
        if (tex_root / "2k_uranus_ring_radial.png").exists():
            ring_obj = _build_planetary_ring_object(
                name=f"{name}_Ring",
                inner_radius=float(radius) * 1.60,
                outer_radius=float(radius) * 2.15,
                ring_material=make_uranus_ring_material(
                    textures_dir=tex_root,
                    sun_direction=eff_sun_dir,
                    planet_radius=float(radius) if eff_sun_dir is not None else None,
                ),
            )
            ring_obj.parent = obj
            ring_obj.location = (0.0, 0.0, 0.0)
    return obj


def _catmull_rom_resample(points: np.ndarray, subdivisions: int) -> np.ndarray:
    """Upsample a 3D polyline with centripetal/uniform Catmull-Rom interpolation."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2 or subdivisions <= 1:
        return pts

    padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    n_seg = len(pts) - 1
    for i in range(n_seg):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        t_vals = np.linspace(0.0, 1.0, subdivisions, endpoint=False)
        for t in t_vals:
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pos)
    out.append(pts[-1])
    return np.vstack(out)


def build_tube_mesh_data(
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
) -> dict[str, np.ndarray]:
    """Generate smooth parallel-transport tube vertices, quad faces, and trail_factor [0..1]."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError("points_xyz must have shape (N, 3) with N >= 2")

    # Drop near-duplicate consecutive vertices so tangents remain well conditioned.
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], diffs > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("points_xyz must contain at least 2 distinct points")

    if smooth_subdivisions > 1 and len(pts) >= 3:
        pts = _catmull_rom_resample(pts, int(smooth_subdivisions))

    n_pts = len(pts)
    seg_vecs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = max(float(cum_len[-1]), 1e-9)
    factors = cum_len / total_len

    tangents = np.zeros_like(pts)
    tangents[0] = seg_vecs[0] / max(seg_lens[0], 1e-9)
    tangents[-1] = seg_vecs[-1] / max(seg_lens[-1], 1e-9)
    if n_pts > 2:
        mid = pts[2:] - pts[:-2]
        mid_n = np.linalg.norm(mid, axis=1, keepdims=True)
        tangents[1:-1] = mid / np.maximum(mid_n, 1e-9)

    # Parallel transport frame prevents ribbon twisting on 3D helical paths.
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(t0, ref)
    normal /= max(float(np.linalg.norm(normal)), 1e-9)
    binormal = np.cross(t0, normal)

    n_rad = max(3, int(radial_segments))
    angles = np.linspace(0.0, 2.0 * math.pi, n_rad, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts = np.zeros((n_pts * n_rad, 3), dtype=np.float32)
    trail_factor = np.zeros(n_pts * n_rad, dtype=np.float32)

    for i in range(n_pts):
        ti = tangents[i]
        if i > 0:
            # Project previous normal onto plane perpendicular to ti.
            normal = normal - np.dot(normal, ti) * ti
            norm_len = float(np.linalg.norm(normal))
            if norm_len < 1e-8:
                ref_i = np.array([0.0, 0.0, 1.0]) if abs(ti[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                normal = np.cross(ti, ref_i)
                norm_len = max(float(np.linalg.norm(normal)), 1e-9)
            normal /= norm_len
            binormal = np.cross(ti, normal)

        f = float(factors[i])
        r_i = float(radius) * (float(taper_tail_ratio) + (1.0 - float(taper_tail_ratio)) * f)
        ring = pts[i][None, :] + r_i * (cos_a[:, None] * normal[None, :] + sin_a[:, None] * binormal[None, :])
        s_idx = i * n_rad
        verts[s_idx : s_idx + n_rad] = ring.astype(np.float32)
        trail_factor[s_idx : s_idx + n_rad] = f

    faces: list[tuple[int, int, int, int]] = []
    for i in range(n_pts - 1):
        base0 = i * n_rad
        base1 = (i + 1) * n_rad
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            faces.append((base0 + j, base0 + jn, base1 + jn, base1 + j))

    return {
        "vertices": verts,
        "faces": np.asarray(faces, dtype=np.int32),
        "trail_factor": trail_factor,
        "n_rings": np.asarray(n_pts, dtype=np.int32),
    }


def make_tapered_trail_material(
    name: str,
    color_hex: str = PALETTE_HEX["trail_coral"],
    head_strength: float = 5.5,
    tail_strength: float = 0.15,
    tail_alpha: float = 0.04,
    alpha_power: float = 1.6,
) -> Any:
    """Create a tapered emissive + transparent ribbon material driven by vertex 'trail_factor'."""
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "trail_factor"
    attr.attribute_type = "GEOMETRY"

    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = "POWER"
    pow_node.inputs[1].default_value = float(alpha_power)
    nt.links.new(attr.outputs["Fac"], pow_node.inputs[0])

    alpha_map = nt.nodes.new("ShaderNodeMapRange")
    alpha_map.inputs["From Min"].default_value = 0.0
    alpha_map.inputs["From Max"].default_value = 1.0
    alpha_map.inputs["To Min"].default_value = float(tail_alpha)
    alpha_map.inputs["To Max"].default_value = 1.0
    nt.links.new(pow_node.outputs["Value"], alpha_map.inputs["Value"])

    str_map = nt.nodes.new("ShaderNodeMapRange")
    str_map.inputs["From Min"].default_value = 0.0
    str_map.inputs["From Max"].default_value = 1.0
    str_map.inputs["To Min"].default_value = float(tail_strength)
    str_map.inputs["To Max"].default_value = float(head_strength)
    nt.links.new(pow_node.outputs["Value"], str_map.inputs["Value"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
    nt.links.new(str_map.outputs["Result"], emit.inputs["Strength"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha_map.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    set_material_render_method(mat, "BLENDED")
    return mat


def _apply_tube_data_to_mesh(mesh: Any, tube: dict[str, np.ndarray]) -> None:
    verts = tube["vertices"].tolist()
    faces = tube["faces"].tolist()
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True

    attr = mesh.attributes.get("trail_factor")
    if attr is None:
        attr = mesh.attributes.new(name="trail_factor", type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", tube["trail_factor"].astype(np.float32))


def build_tapered_trail_ribbon(
    name: str,
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    color_hex: str = PALETTE_HEX["trail_coral"],
    head_strength: float = 5.5,
    tail_strength: float = 0.15,
    tail_alpha: float = 0.04,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
    material: Any = None,
) -> Any:
    """Create a smooth tapered emissive trail ribbon object in the active Blender scene."""
    b = _require_bpy()
    tube = build_tube_mesh_data(
        points_xyz,
        radius=radius,
        radial_segments=radial_segments,
        taper_tail_ratio=taper_tail_ratio,
        smooth_subdivisions=smooth_subdivisions,
    )
    mesh = b.data.meshes.new(f"{name}_Mesh")
    _apply_tube_data_to_mesh(mesh, tube)

    obj = b.data.objects.new(name, mesh)
    b.context.scene.collection.objects.link(obj)
    if material is None:
        material = make_tapered_trail_material(
            name=f"{name}_Mat",
            color_hex=color_hex,
            head_strength=head_strength,
            tail_strength=tail_strength,
            tail_alpha=tail_alpha,
        )
    obj.data.materials.append(material)
    return obj


def update_trail_ribbon(
    obj: Any,
    points_xyz: np.ndarray | list[tuple[float, float, float]],
    radius: float = 0.18,
    radial_segments: int = 8,
    taper_tail_ratio: float = 0.15,
    smooth_subdivisions: int = 2,
) -> None:
    """Update an existing trail ribbon mesh in place for per-frame animation."""
    tube = build_tube_mesh_data(
        points_xyz,
        radius=radius,
        radial_segments=radial_segments,
        taper_tail_ratio=taper_tail_ratio,
        smooth_subdivisions=smooth_subdivisions,
    )
    _apply_tube_data_to_mesh(obj.data, tube)


MOON_ALBEDO_HEX: dict[str, str] = {
    "Moon": "#9E9C97",
    "Io": "#D9BE5B",
    "Europa": "#D6CFC2",
    "Ganymede": "#8F867B",
    "Callisto": "#635D56",
    "Titan": "#D49B4B",
}


def _periodic_line_mask(
    nt: Any,
    coord_socket: Any,
    spacing: float,
    half_width: float,
    aa_width: float = 0.015,
) -> Any:
    """Return a [0, 1] smooth anti-aliased periodic line mask where coord is a multiple of spacing."""
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = float(spacing)
    nt.links.new(coord_socket, div.inputs[0])

    add_half = nt.nodes.new("ShaderNodeMath")
    add_half.operation = "ADD"
    add_half.inputs[1].default_value = 0.5
    nt.links.new(div.outputs["Value"], add_half.inputs[0])

    frac = nt.nodes.new("ShaderNodeMath")
    frac.operation = "FRACT"
    nt.links.new(add_half.outputs["Value"], frac.inputs[0])

    sub_half = nt.nodes.new("ShaderNodeMath")
    sub_half.operation = "SUBTRACT"
    sub_half.inputs[1].default_value = 0.5
    nt.links.new(frac.outputs["Value"], sub_half.inputs[0])

    absv = nt.nodes.new("ShaderNodeMath")
    absv.operation = "ABSOLUTE"
    nt.links.new(sub_half.outputs["Value"], absv.inputs[0])

    # Convert fractional phase in [0, 0.5] back to world units via multiply by spacing.
    world_dist = nt.nodes.new("ShaderNodeMath")
    world_dist.operation = "MULTIPLY"
    world_dist.inputs[1].default_value = float(spacing)
    nt.links.new(absv.outputs["Value"], world_dist.inputs[0])

    band = nt.nodes.new("ShaderNodeMapRange")
    band.interpolation_type = "SMOOTHSTEP"
    band.inputs["From Min"].default_value = float(half_width)
    band.inputs["From Max"].default_value = float(half_width + aa_width)
    band.inputs["To Min"].default_value = 1.0
    band.inputs["To Max"].default_value = 0.0
    band.clamp = True
    nt.links.new(world_dist.outputs["Value"], band.inputs["Value"])
    return band.outputs["Result"]


def make_silicone_sheet_material(
    base_hex: str = "#5A5E66",
    deep_hex: str = "#050608",
    roughness: float = 0.78,
    grid_lines: bool = False,
    grid_spacing: float = 2.5,
    half_extent: float = 95.0,
    depth_min: float = -17.0,
    contour_lines: bool = True,
    contour_start_z: float = -6.0,
    contour_spacing: float = 2.0,
    palette: str = "matte_grey",
    line_width: float = 0.045,
    fade_start_dist: float = 75.0,
    fade_end_dist: float = 260.0,
) -> Any:
    """Unified gravity-sheet shader supporting Option 4B matte_grey and neon palettes.

    - matte_grey: matte slate-grey elastic sheet darkening across the full
      depth range down to depth_min (-17.0), with optional anti-aliased
      world-XY grid lines, camera-distance fade, and 2-unit depth contours
      below z = -6.0.
    - neon: single-mesh open emissive wireframe (#2563EB flat plane easing to
      #FFFFFF inside funnels) with transparent voids so deep bodies stay visible.
    """
    b = _require_bpy()
    is_neon = str(palette).lower() == "neon"
    mat = b.data.materials.new("Mat_NeonSheet" if is_neon else "Mat_SiliconeSheet")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])

    # Camera-distance fade clamps distant horizon lines so they never moire across top cards.
    cam_data = nt.nodes.new("ShaderNodeCameraData")
    cam_fade = nt.nodes.new("ShaderNodeMapRange")
    cam_fade.interpolation_type = "SMOOTHSTEP"
    cam_fade.inputs["From Min"].default_value = float(fade_start_dist)
    cam_fade.inputs["From Max"].default_value = float(fade_end_dist)
    cam_fade.inputs["To Min"].default_value = 1.0
    cam_fade.inputs["To Max"].default_value = 0.0
    cam_fade.clamp = True
    nt.links.new(cam_data.outputs["View Z Depth"], cam_fade.inputs["Value"])

    # Object-space radial rim fade so sheet borders melt cleanly into dark space.
    tex = nt.nodes.new("ShaderNodeTexCoord")
    gsep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex.outputs["Object"], gsep.inputs["Vector"])
    len_node = nt.nodes.new("ShaderNodeVectorMath")
    len_node.operation = "LENGTH"
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(gsep.outputs["X"], comb.inputs["X"])
    nt.links.new(gsep.outputs["Y"], comb.inputs["Y"])
    nt.links.new(comb.outputs["Vector"], len_node.inputs[0])
    corner = float(half_extent) * 1.41421
    rim_fade = nt.nodes.new("ShaderNodeMapRange")
    rim_fade.interpolation_type = "SMOOTHSTEP"
    rim_fade.inputs["From Min"].default_value = 0.55 * corner
    rim_fade.inputs["From Max"].default_value = 0.98 * corner
    rim_fade.inputs["To Min"].default_value = 1.0
    rim_fade.inputs["To Max"].default_value = 0.0
    rim_fade.clamp = True
    nt.links.new(len_node.outputs["Value"], rim_fade.inputs["Value"])

    # World-XY grid mask (anti-aliased).
    grid_mask_socket = None
    if grid_lines or is_neon:
        gx = _periodic_line_mask(nt, sep.outputs["X"], grid_spacing, line_width, aa_width=0.025)
        gy = _periodic_line_mask(nt, sep.outputs["Y"], grid_spacing, line_width, aa_width=0.025)
        gmax = nt.nodes.new("ShaderNodeMath")
        gmax.operation = "MAXIMUM"
        nt.links.new(gx, gmax.inputs[0])
        nt.links.new(gy, gmax.inputs[1])

        gfade = nt.nodes.new("ShaderNodeMath")
        gfade.operation = "MULTIPLY"
        nt.links.new(gmax.outputs["Value"], gfade.inputs[0])
        nt.links.new(cam_fade.outputs["Result"], gfade.inputs[1])
        grid_mask_socket = gfade.outputs["Value"]

    # Optional subtle 2-unit horizontal Z-contours below z = -6.0 (Option 4B).
    contour_mask_socket = None
    if contour_lines:
        cmask = _periodic_line_mask(nt, sep.outputs["Z"], contour_spacing, line_width * 0.8, aa_width=0.025)
        z_gate = nt.nodes.new("ShaderNodeMapRange")
        z_gate.interpolation_type = "SMOOTHSTEP"
        z_gate.inputs["From Min"].default_value = float(contour_start_z)
        z_gate.inputs["From Max"].default_value = float(contour_start_z) - 0.5
        z_gate.inputs["To Min"].default_value = 0.0
        z_gate.inputs["To Max"].default_value = 1.0
        z_gate.clamp = True
        nt.links.new(sep.outputs["Z"], z_gate.inputs["Value"])

        cmul = nt.nodes.new("ShaderNodeMath")
        cmul.operation = "MULTIPLY"
        nt.links.new(cmask, cmul.inputs[0])
        nt.links.new(z_gate.outputs["Result"], cmul.inputs[1])
        contour_mask_socket = cmul.outputs["Value"]

    if is_neon:
        # Option 4B neon single-mesh open wireframe: blue (#2563EB) plane -> white (#FFFFFF) walls.
        rng = nt.nodes.new("ShaderNodeMapRange")
        rng.inputs["From Min"].default_value = -1.4
        rng.inputs["From Max"].default_value = -0.15
        rng.inputs["To Min"].default_value = 0.0
        rng.inputs["To Max"].default_value = 1.0
        rng.clamp = True
        nt.links.new(sep.outputs["Z"], rng.inputs["Value"])

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "EASE"
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = hex_to_linear_rgba("#2563EB", alpha=1.0)
        nt.links.new(rng.outputs["Result"], ramp.inputs["Fac"])

        line_color_socket = ramp.outputs["Color"]
        assert grid_mask_socket is not None
        alpha_socket = grid_mask_socket
        if contour_mask_socket is not None:
            c_mix = nt.nodes.new("ShaderNodeMixRGB")
            c_mix.blend_type = "MIX"
            c_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#7DD3FC", alpha=1.0)
            nt.links.new(contour_mask_socket, c_mix.inputs["Fac"])
            nt.links.new(line_color_socket, c_mix.inputs["Color1"])
            line_color_socket = c_mix.outputs["Color"]

            c_scale = nt.nodes.new("ShaderNodeMath")
            c_scale.operation = "MULTIPLY"
            c_scale.inputs[1].default_value = 0.72
            nt.links.new(contour_mask_socket, c_scale.inputs[0])

            amax = nt.nodes.new("ShaderNodeMath")
            amax.operation = "MAXIMUM"
            nt.links.new(grid_mask_socket, amax.inputs[0])
            nt.links.new(c_scale.outputs["Value"], amax.inputs[1])
            alpha_socket = amax.outputs["Value"]

        alpha_rim = nt.nodes.new("ShaderNodeMath")
        alpha_rim.operation = "MULTIPLY"
        nt.links.new(alpha_socket, alpha_rim.inputs[0])
        nt.links.new(rim_fade.outputs["Result"], alpha_rim.inputs[1])

        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 2.8
        nt.links.new(line_color_socket, emit.inputs["Color"])

        mix_s = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(alpha_rim.outputs["Value"], mix_s.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix_s.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix_s.inputs[2])
        nt.links.new(mix_s.outputs["Shader"], out.inputs["Surface"])
        set_material_render_method(mat, "BLENDED")
        return mat

    # Option 4B matte_grey: full -17.0 depth ramp preserving shallow-well contrast + deep-throat readability.
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.06

    depth_map = nt.nodes.new("ShaderNodeMapRange")
    depth_map.inputs["From Min"].default_value = float(depth_min)
    depth_map.inputs["From Max"].default_value = 0.0
    depth_map.inputs["To Min"].default_value = 0.0
    depth_map.inputs["To Max"].default_value = 1.0
    depth_map.clamp = True
    nt.links.new(sep.outputs["Z"], depth_map.inputs["Value"])

    depth_ramp = nt.nodes.new("ShaderNodeValToRGB")
    depth_ramp.color_ramp.interpolation = "EASE"
    e0 = depth_ramp.color_ramp.elements[0]
    e0.position = 0.0
    e0.color = hex_to_linear_rgba(deep_hex, alpha=1.0)
    e1 = depth_ramp.color_ramp.elements[1]
    e1.position = 1.0
    e1.color = hex_to_linear_rgba(base_hex, alpha=1.0)
    e_mid = depth_ramp.color_ramp.elements.new(0.65)
    e_mid.color = hex_to_linear_rgba("#1C2027", alpha=1.0)
    e_hi = depth_ramp.color_ramp.elements.new(0.88)
    e_hi.color = hex_to_linear_rgba("#3D424B", alpha=1.0)
    nt.links.new(depth_map.outputs["Result"], depth_ramp.inputs["Fac"])

    colour_socket = depth_ramp.outputs["Color"]

    if grid_mask_socket is not None:
        g_scale = nt.nodes.new("ShaderNodeMath")
        g_scale.operation = "MULTIPLY"
        g_scale.inputs[1].default_value = 0.28
        nt.links.new(grid_mask_socket, g_scale.inputs[0])

        line_mix = nt.nodes.new("ShaderNodeMixRGB")
        line_mix.blend_type = "MIX"
        line_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#8A9BB0", alpha=1.0)
        nt.links.new(g_scale.outputs["Value"], line_mix.inputs["Fac"])
        nt.links.new(colour_socket, line_mix.inputs["Color1"])
        colour_socket = line_mix.outputs["Color"]

    if contour_mask_socket is not None:
        c_scale = nt.nodes.new("ShaderNodeMath")
        c_scale.operation = "MULTIPLY"
        c_scale.inputs[1].default_value = 0.35
        nt.links.new(contour_mask_socket, c_scale.inputs[0])

        cont_mix = nt.nodes.new("ShaderNodeMixRGB")
        cont_mix.blend_type = "MIX"
        cont_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#7898B8", alpha=1.0)
        nt.links.new(c_scale.outputs["Value"], cont_mix.inputs["Fac"])
        nt.links.new(colour_socket, cont_mix.inputs["Color1"])
        colour_socket = cont_mix.outputs["Color"]

    # Invert rim_fade (1 inside -> 0 at edge) into MixRGB fac (0 inside -> 1 at edge).
    rim_inv = nt.nodes.new("ShaderNodeMath")
    rim_inv.operation = "SUBTRACT"
    rim_inv.inputs[0].default_value = 1.0
    nt.links.new(rim_fade.outputs["Result"], rim_inv.inputs[1])

    fade_mix = nt.nodes.new("ShaderNodeMixRGB")
    fade_mix.blend_type = "MIX"
    fade_mix.inputs["Color2"].default_value = hex_to_linear_rgba("#080A0E", alpha=1.0)
    nt.links.new(colour_socket, fade_mix.inputs["Color1"])
    nt.links.new(rim_inv.outputs["Value"], fade_mix.inputs["Fac"])
    nt.links.new(fade_mix.outputs["Color"], bsdf.inputs["Base Color"])

    # Wire analytic vertex normals if provided by sheet_mesh (falls back cleanly when attribute unset).
    norm_attr = nt.nodes.new("ShaderNodeAttribute")
    norm_attr.attribute_name = "analytic_normal"
    norm_attr.attribute_type = "GEOMETRY"
    norm_len = nt.nodes.new("ShaderNodeVectorMath")
    norm_len.operation = "LENGTH"
    nt.links.new(norm_attr.outputs["Vector"], norm_len.inputs[0])
    has_norm = nt.nodes.new("ShaderNodeMath")
    has_norm.operation = "GREATER_THAN"
    has_norm.inputs[1].default_value = 0.5
    nt.links.new(norm_len.outputs["Value"], has_norm.inputs[0])
    norm_norm = nt.nodes.new("ShaderNodeVectorMath")
    norm_norm.operation = "NORMALIZE"
    nt.links.new(norm_attr.outputs["Vector"], norm_norm.inputs[0])
    geo_norm = nt.nodes.new("ShaderNodeNewGeometry")
    norm_mix = nt.nodes.new("ShaderNodeMix")
    norm_mix.data_type = "VECTOR"
    nt.links.new(has_norm.outputs["Value"], norm_mix.inputs["Factor"])
    nt.links.new(geo_norm.outputs["Normal"], norm_mix.inputs["A"])
    nt.links.new(norm_norm.outputs["Vector"], norm_mix.inputs["B"])
    nt.links.new(norm_mix.outputs["Result"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_black_hole_throat_material() -> Any:
    """Pure black absorber for the event-horizon throat: no light response."""
    b = _require_bpy()
    mat = b.data.materials.new("Mat_BlackHoleThroat")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_moon_material(
    moon_name: str,
    textures_dir: Path | str | None = None,
    ambient_emission: float = 0.01,
) -> Any:
    """Textured NASA/USGS PBR material for hero moons, with albedo fallback for unmapped bodies."""
    b = _require_bpy()
    tex_root = Path(textures_dir) if textures_dir is not None else default_textures_dir()
    canonical = next((k for k in PLANET_TEXTURES if k.lower() == moon_name.strip().lower()), None)
    if canonical is not None:
        resolved = resolve_pinned_surface_maps(canonical, textures_dir=tex_root)
        if resolved["albedo_path"] is not None:
            return make_planet_pbr_material(
                canonical,
                textures_dir=tex_root,
                roughness=0.95,
                ambient_emission=ambient_emission,
            )

    hex_col = MOON_ALBEDO_HEX.get(moon_name, "#9E9C97")
    mat = b.data.materials.new(f"Mat_Moon_{moon_name}")
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_col, alpha=1.0)
    bsdf.inputs["Roughness"].default_value = 0.95
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Phase 2, proposal C2: physical surface shaders (opt-in).
#
# These builders implement the observatory_physical look. Films select
# it per spec via look.surface_style; the legacy schematic_matte
# builders above stay the default and are unchanged.
# ---------------------------------------------------------------------------


def blackbody_rgb(teff_k: float) -> tuple[float, float, float]:
    """Blackbody tint from the single source, linear RGB in [0, 1].

    Delegates to sim_core.stellar_color (Rig v5 Phase 1): the 1,200 to
    45,000 K cap and its disclosure live there. 3000 K reads orange-red,
    5778 K warm white, 10000 K blue-white. Linear RGB suits the
    ShaderNodeEmission color input at the material boundary.
    """
    from sim_core.stellar_color import blackbody_linear_rgb

    return blackbody_linear_rgb(teff_k)


def night_side_mask(dot_normal_sun: float, softness: float = 0.08) -> float:
    """Night-side mask for a surface point, from the terminator helper.

    1 on the night side, 0 on the day side. Delegates to
    sim_core.stellar_color.night_side_factor so the Blender node
    thresholds and the CPU helper cannot drift.
    """
    from sim_core.stellar_color import night_side_factor

    d = min(max(float(dot_normal_sun), -1.0), 1.0)
    rest = (1.0 - d * d) ** 0.5
    return night_side_factor((1.0, 0.0, 0.0), (d, rest, 0.0), softness=softness)


# ---------------------------------------------------------------------------
# Rig v6 Phase 2 part A: HDR stars, corona, relativistic disc, jets,
# dust torus and luminous spiral galaxies. Pure helpers first so every
# number the shaders use is testable without Blender; bpy stays lazy
# through _require_bpy in the material builders below.
# ---------------------------------------------------------------------------

#: Corona shell radius in star radii (Carbon Phase 2: 1.45x R).
CORONA_RADIUS_FACTOR = 1.45

#: Display emission strength band for star surfaces. This is an
#: exposure, not a flux ratio: colour carries T_eff, strength only
#: rises mildly with it. The old 5.5..8.5 band clipped every disc to
#: white under AgX High Contrast plus Fog Glow bloom (star-types-
#: ladder Mac gate: 92.0% and 38.9% whiteout against a 16% ceiling;
#: even the limb at 0.34 * 6.5 stayed above the white threshold, so
#: limb darkening, granulation and tint were all invisible). The
#: band below was measured headless (Blender 5.3, AgX High Contrast,
#: house bloom, ladder framings): centre strength 2.0 still gave 0%
#: whiteout and 3.0 gave 91%, so the whole band sits under 1.5 with
#: margin for granulation peaks and HUD star glare. Every rung stays
#: above the 0.7 bloom core threshold at disc centre, so stars still
#: glow; the limb lands near 0.3..0.5 and reads dark against it.
STAR_HDR_STRENGTH_RANGE = (0.85, 1.45)

#: Granulation noise scale per star radius: object-space noise scale
#: is this divided by the drawn radius, so cells stay near 0.07 R on
#: screen at any rung size (inside the 0.015..0.08 R display band in
#: sim_core.phase2_truth). A fixed scale of 7 made cells 0.013 R on
#: the 11-unit Stephenson 2-18 rung and granulation vanished.
STAR_GRANULATION_SCALE_PER_RADIUS = 14.0

#: Corona shell emission strength. At the old 1.6 the shell rim was
#: brighter than the limb-darkened photosphere and, with bloom,
#: flooded the frame; 0.25 sits near the phase2_truth display value
#: of 0.22 and reads as a halo past the limb, not a second disc.
STAR_CORONA_STRENGTH = 0.25


def star_hdr_strength(teff_k: float) -> float:
    """Display emission strength for a star surface, 0.85 to 1.45.

    Log-interpolated between a 2,400 K red dwarf (0.85) and a
    12,000 K blue-white star (1.45), clamped outside that band. The
    Sun at 5,778 K lands near 1.18: above the bloom core threshold,
    below the AgX white clip, so tint, limb darkening and
    granulation survive tone mapping. See STAR_HDR_STRENGTH_RANGE
    for the whiteout measurement behind the band.
    """
    lo_k, hi_k = 2400.0, 12000.0
    lo_s, hi_s = STAR_HDR_STRENGTH_RANGE
    t = min(max(float(teff_k), lo_k), hi_k)
    frac = math.log(t / lo_k) / math.log(hi_k / lo_k)
    return lo_s + (hi_s - lo_s) * frac


def limb_darkening_factor(mu: float, u1: float = 0.40, u2: float = 0.26) -> float:
    """Quadratic limb-darkening factor I(mu) / I(1).

    I(mu) = 1 - u1 (1 - mu) - u2 (1 - mu)^2 with mu = N.V clamped to
    [0, 1]: 1 at disc centre, 1 - u1 - u2 = 0.34 at the limb with the
    default solar coefficients.
    """
    m = min(max(float(mu), 0.0), 1.0)
    one_minus = 1.0 - m
    return max(0.0, 1.0 - float(u1) * one_minus - float(u2) * one_minus * one_minus)


def granulation_factor(noise_value: float, contrast: float = 0.18) -> float:
    """Photospheric granulation multiplier from a [0, 1] noise sample.

    Maps noise to 1 +/- contrast (0.82..1.18 by default): bright
    granule tops against darker intergranular lanes, never a flat
    emissive ball.
    """
    n = min(max(float(noise_value), 0.0), 1.0)
    c = min(max(float(contrast), 0.0), 0.9)
    return 1.0 + c * (2.0 * n - 1.0)


def corona_shell_profile(
    r_frac: float, outer_factor: float = CORONA_RADIUS_FACTOR
) -> float:
    """Corona brightness profile in star radii.

    1 at the photosphere (r = 1 R), falling quadratically to 0 at the
    shell edge (1.45 R by default) and 0 beyond it. The shell shader
    uses the same falloff shape through its Fresnel power.
    """
    outer = float(outer_factor)
    if outer <= 1.0:
        raise ValueError("corona outer_factor must exceed 1 star radius")
    r = float(r_frac)
    if r <= 1.0:
        return 1.0
    if r >= outer:
        return 0.0
    return ((outer - r) / (outer - 1.0)) ** 2


def accretion_disc_temperature(r_over_isco: float, t_isco_k: float = 9000.0) -> float:
    """Disc temperature T(r) = T_ISCO * (r / r_ISCO)^(-3/4), in kelvin.

    The standard thin-disc profile (Carbon Phase 2). ``t_isco_k`` is
    the visual temperature scale at the ISCO, not a claim about a
    named object's plasma temperature.
    """
    r = float(r_over_isco)
    if r <= 0.0:
        raise ValueError("r_over_isco must be positive")
    return float(t_isco_k) * r ** (-0.75)


#: Visual disc colour ramp, inner (hot) to outer (cool), linear RGB.
#: Stops follow the blackbody sequence white-blue, white-gold, amber,
#: deep red-brown so the temperature falloff reads at phone size.
ACCRETION_DISC_RAMP_STOPS: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.00, (0.85, 0.90, 1.00)),
    (0.22, (1.00, 0.92, 0.78)),
    (0.55, (1.00, 0.62, 0.28)),
    (0.82, (0.72, 0.32, 0.12)),
    (1.00, (0.38, 0.16, 0.07)),
)


def accretion_disc_ramp_color(t_norm: float) -> tuple[float, float, float]:
    """Disc colour at normalized radius t in [0, 1], 0 at the ISCO."""
    t = min(max(float(t_norm), 0.0), 1.0)
    stops = ACCRETION_DISC_RAMP_STOPS
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if t <= p1:
            frac = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            return tuple(c0[i] + (c1[i] - c0[i]) * frac for i in range(3))  # type: ignore[return-value]
    return stops[-1][1]


def disc_temperature_ramp(n_stops: int = 9) -> list[tuple[float, tuple[float, float, float], float]]:
    """Sampled disc ramp: (position, linear RGB, T / T_ISCO) per stop.

    Position maps log-radius between the ISCO and 1.5x ISCO (the drawn
    disc span, 3 to 4.5 Schwarzschild radii), so the temperature ratio
    at each stop is the physical (r / r_ISCO)^(-3/4) value.
    """
    if n_stops < 2:
        raise ValueError("disc_temperature_ramp needs at least 2 stops")
    ramp = []
    for i in range(int(n_stops)):
        pos = i / (int(n_stops) - 1)
        r_over_isco = 1.5 ** pos
        ramp.append(
            (
                pos,
                accretion_disc_ramp_color(pos),
                accretion_disc_temperature(r_over_isco, t_isco_k=1.0),
            )
        )
    return ramp


def doppler_disc_strength(
    angle_rad: float,
    beta: float = 0.55,
    peak: float = 4.2,
    floor: float = 0.35,
) -> float:
    """Doppler-beamed disc emission strength at an azimuth.

    angle_rad is measured from the approaching direction (0 = material
    moving straight at the camera). The relativistic delta^3 beaming
    factor is log-normalized between its receding minimum and
    approaching maximum, then mapped onto [floor, peak] so the
    approaching wing emits at 4.2 and the receding wing at 0.35
    (Carbon Phase 2), with the physical delta^3 shape in between.
    beta = 0 returns the neutral strength 1.
    """
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")
    if peak <= 0.0 or floor <= 0.0 or floor > peak:
        raise ValueError("require 0 < floor <= peak")
    if beta == 0.0:
        return min(max(1.0, float(floor)), float(peak))
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)

    def delta_cubed(cos_angle: float) -> float:
        return (1.0 / (gamma * (1.0 - beta * cos_angle))) ** 3

    lo = math.log(delta_cubed(-1.0))
    hi = math.log(delta_cubed(1.0))
    frac = (math.log(delta_cubed(math.cos(float(angle_rad)))) - lo) / (hi - lo)
    return float(floor) * (float(peak) / float(floor)) ** frac


def spiral_shear_factor(r_norm: float, theta_rad: float, arms: int = 2) -> float:
    """Procedural spiral-shear turbulence multiplier for disc plasma.

    A seeded-free analytic streak pattern: brightness ridges wind
    tighter with radius, amplitude +/-14 percent, so the disc reads
    as shearing plasma rather than a smooth washer.
    """
    r = min(max(float(r_norm), 0.0), 1.0)
    return 1.0 + 0.14 * math.sin(int(arms) * float(theta_rad) - 6.0 * r)


def lensing_arch_fade(t_norm: float) -> float:
    """Brightness fade along a lensing arch, t in [0, 1] end to end.

    Zero where the arch meets the disc at both sides, peak at the
    apex over the shadow.
    """
    t = min(max(float(t_norm), 0.0), 1.0)
    return math.sin(math.pi * t) ** 0.7


def spiral_arm_factor(
    r_norm: float,
    theta_rad: float,
    arms: int = 2,
    pitch_deg: float = 18.0,
) -> float:
    """Logarithmic spiral-arm brightness at polar (r_norm, theta).

    1 on an arm ridge, 0 between arms. The ridge follows
    theta = ln(r) / tan(pitch), the same log-spiral the point-cloud
    generator scatters stars along, so shader disk and star cloud
    reinforce one spiral instead of fighting.
    """
    r = min(max(float(r_norm), 0.03), 1.0)
    winding = int(arms) / max(math.tan(math.radians(float(pitch_deg))), 0.05)
    phase = int(arms) * float(theta_rad) - winding * math.log(r)
    return ((math.sin(phase) + 1.0) * 0.5) ** 3


def make_star_surface_material(
    name: str,
    teff_k: float = 5778.0,
    u1: float = 0.40,
    u2: float = 0.26,
    strength: float | None = None,
    granulation_contrast: float = 0.25,
    granulation_scale: float | None = None,
    limb_teff_factor: float = 0.82,
    radius_units: float | None = None,
) -> Any:
    """Star surface: granulation, limb darkening, Planck limb hue.

    Emission strength is star_hdr_strength(teff_k) (0.85..1.45
    display exposure) unless ``strength`` overrides it, modulated
    by quadratic limb darkening
    I(mu) = I0 * (1 - u1 (1 - mu) - u2 (1 - mu)^2), mu = N.V from a
    Layer Weight node, and by 3D noise plus Voronoi granulation at
    +/- granulation_contrast. Colour mixes from the core blackbody
    tint to the cooler limb tint blackbody(teff * limb_teff_factor)
    toward the edge, so the limb reads deeper gold/red, not just dim.
    Granulation scale defaults to STAR_GRANULATION_SCALE_PER_RADIUS
    over ``radius_units`` when the drawn radius is known, else 7.
    """
    b = _require_bpy()
    if strength is None:
        strength = star_hdr_strength(teff_k)
    if granulation_scale is None:
        granulation_scale = (
            STAR_GRANULATION_SCALE_PER_RADIUS / float(radius_units)
            if radius_units else 7.0)
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    core_tint = blackbody_rgb(teff_k)
    limb_tint = blackbody_rgb(float(teff_k) * float(limb_teff_factor))
    tint_mix = nt.nodes.new("ShaderNodeMix")
    tint_mix.data_type = "RGBA"
    tint_mix.inputs[6].default_value = (core_tint[0], core_tint[1], core_tint[2], 1.0)
    tint_mix.inputs[7].default_value = (limb_tint[0], limb_tint[1], limb_tint[2], 1.0)
    nt.links.new(tint_mix.outputs[2], emit.inputs["Color"])

    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    # LayerWeight.Facing already equals 1 - |N.V| (0 at disc center, 1 at limb).
    one_minus_mu = layer.outputs["Facing"]
    sq = nt.nodes.new("ShaderNodeMath")
    sq.operation = "MULTIPLY"
    nt.links.new(one_minus_mu, sq.inputs[0])
    nt.links.new(one_minus_mu, sq.inputs[1])
    # total = u1*(1-mu) + u2*(1-mu)^2, built from two MULTIPLY nodes.
    term2 = nt.nodes.new("ShaderNodeMath")
    term2.operation = "MULTIPLY"
    term2.inputs[1].default_value = float(u2)
    nt.links.new(sq.outputs["Value"], term2.inputs[0])
    term1 = nt.nodes.new("ShaderNodeMath")
    term1.operation = "MULTIPLY"
    term1.inputs[1].default_value = float(u1)
    nt.links.new(one_minus_mu, term1.inputs[0])
    total = nt.nodes.new("ShaderNodeMath")
    total.operation = "ADD"
    nt.links.new(term1.outputs["Value"], total.inputs[0])
    nt.links.new(term2.outputs["Value"], total.inputs[1])
    limb = nt.nodes.new("ShaderNodeMath")
    limb.operation = "SUBTRACT"
    limb.use_clamp = True
    limb.inputs[0].default_value = 1.0
    nt.links.new(total.outputs["Value"], limb.inputs[1])

    # Limb hue shift: Facing drives core tint to cooler limb tint.
    tint_fac = nt.nodes.new("ShaderNodeMath")
    tint_fac.operation = "MULTIPLY"
    tint_fac.use_clamp = True
    tint_fac.inputs[1].default_value = 0.85
    nt.links.new(one_minus_mu, tint_fac.inputs[0])
    nt.links.new(tint_fac.outputs["Value"], tint_mix.inputs["Factor"])

    # Granulation: 3D noise blended with Voronoi cells in object space
    # so the pattern sticks to the star as the camera moves.
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = float(granulation_scale)
    noise.inputs["Detail"].default_value = 5.0
    if "Roughness" in noise.inputs:
        noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    voronoi = nt.nodes.new("ShaderNodeTexVoronoi")
    voronoi.inputs["Scale"].default_value = float(granulation_scale) * 0.7
    nt.links.new(tex_coord.outputs["Object"], voronoi.inputs["Vector"])
    cell = nt.nodes.new("ShaderNodeMath")
    cell.operation = "SUBTRACT"
    cell.use_clamp = True
    cell.inputs[0].default_value = 1.0
    nt.links.new(voronoi.outputs["Distance"], cell.inputs[1])
    gran_mix = nt.nodes.new("ShaderNodeMath")
    gran_mix.operation = "MULTIPLY_ADD"
    gran_mix.use_clamp = True
    gran_mix.inputs[1].default_value = 0.65
    nt.links.new(noise.outputs["Fac"], gran_mix.inputs[0])
    cell_term = nt.nodes.new("ShaderNodeMath")
    cell_term.operation = "MULTIPLY"
    cell_term.inputs[1].default_value = 0.35
    nt.links.new(cell.outputs["Value"], cell_term.inputs[0])
    nt.links.new(cell_term.outputs["Value"], gran_mix.inputs[2])
    contrast = min(max(float(granulation_contrast), 0.0), 0.9)
    gran = nt.nodes.new("ShaderNodeMath")
    gran.operation = "MULTIPLY_ADD"
    gran.inputs[1].default_value = 2.0 * contrast
    gran.inputs[2].default_value = 1.0 - contrast
    nt.links.new(gran_mix.outputs["Value"], gran.inputs[0])

    strg = nt.nodes.new("ShaderNodeMath")
    strg.operation = "MULTIPLY"
    strg.inputs[1].default_value = float(strength)
    nt.links.new(limb.outputs["Value"], strg.inputs[0])
    final = nt.nodes.new("ShaderNodeMath")
    final.operation = "MULTIPLY"
    nt.links.new(strg.outputs["Value"], final.inputs[0])
    nt.links.new(gran.outputs["Value"], final.inputs[1])
    nt.links.new(final.outputs["Value"], emit.inputs["Strength"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_regolith_material(
    name: str,
    color_hex: str = "#8A8378",
    albedo_path: Path | str | None = None,
    normal_path: Path | str | None = None,
    normal_strength: float = 0.35,
    ambient_emission: float = 0.01,
    insolation_factor: float = 1.0,
) -> Any:
    """Airless-body surface: Oren-Nayar diffuse (Blender's Diffuse BSDF) at full roughness.

    Supports optional 2K albedo + tangent-space normal maps and an
    ``InsolationFactor`` shader value node for dynamic 1/r^2 flux modulation.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.inputs["Roughness"].default_value = 1.0

    alb_p = Path(albedo_path) if albedo_path is not None else None
    if alb_p is not None and alb_p.exists():
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = b.data.images.load(str(alb_p), check_existing=True)
        base_socket = tex_node.outputs["Color"]
    else:
        rgb_node = nt.nodes.new("ShaderNodeRGB")
        rgb_node.outputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
        base_socket = rgb_node.outputs["Color"]

    insol_val = nt.nodes.new("ShaderNodeValue")
    insol_val.name = "InsolationFactor"
    insol_val.outputs[0].default_value = float(insolation_factor)
    insol_scale = nt.nodes.new("ShaderNodeVectorMath")
    insol_scale.operation = "SCALE"
    nt.links.new(base_socket, insol_scale.inputs[0])
    nt.links.new(insol_val.outputs["Value"], insol_scale.inputs["Scale"])
    nt.links.new(insol_scale.outputs["Vector"], diffuse.inputs["Color"])

    norm_p = Path(normal_path) if normal_path is not None else None
    if norm_p is not None and norm_p.exists():
        norm_img = nt.nodes.new("ShaderNodeTexImage")
        norm_img.image = _load_image_non_color(b, norm_p)
        norm_map = nt.nodes.new("ShaderNodeNormalMap")
        norm_map.inputs["Strength"].default_value = float(normal_strength)
        nt.links.new(norm_img.outputs["Color"], norm_map.inputs["Color"])
        nt.links.new(norm_map.outputs["Normal"], diffuse.inputs["Normal"])

    if ambient_emission > 0.0:
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = float(ambient_emission)
        nt.links.new(insol_scale.outputs["Vector"], emit.inputs["Color"])
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(diffuse.outputs["BSDF"], add.inputs[0])
        nt.links.new(emit.outputs["Emission"], add.inputs[1])
        nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(diffuse.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_atmosphere_rim_material(
    name: str,
    color_hex: str = "#4CC9F0",
    power: float = 3.0,
    strength: float = 2.0,
    sun_direction: tuple[float, float, float] | None = None,
) -> Any:
    """Fresnel/LayerWeight rim shell material for atmosphere-bearing worlds.

    Apply to a sphere scaled ~1.025x the body. Emission strength is
    LayerWeight.Facing raised to ``power``, masked by sun incidence
    NdotL (smooth day/terminator band, Rig v6 Phase 1) so the crescent
    glows on the sunlit limb only, never as a fake 360-degree ring
    around the night side. ``sun_direction`` is the unit vector toward
    the Sun; the CombineXYZ node is named ``SunDirection`` so
    scene_runner can rewrite it per frame from ``sun_dir_scene``.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    pow_node = nt.nodes.new("ShaderNodeMath")
    pow_node.operation = "POWER"
    pow_node.inputs[1].default_value = float(power)
    nt.links.new(layer.outputs["Facing"], pow_node.inputs[0])

    # Sun-incidence mask: NdotL mapped through a smooth terminator band
    # (full day at NdotL >= 0.35, zero on the night side below -0.15).
    sun_vec = tuple(float(v) for v in sun_direction) if sun_direction is not None else (1.0, 0.0, 0.0)
    sun_len = math.sqrt(sum(v * v for v in sun_vec)) or 1.0
    sun_vec = tuple(v / sun_len for v in sun_vec)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sun_xyz = nt.nodes.new("ShaderNodeCombineXYZ")
    sun_xyz.name = "SunDirection"
    sun_xyz.inputs["X"].default_value = sun_vec[0]
    sun_xyz.inputs["Y"].default_value = sun_vec[1]
    sun_xyz.inputs["Z"].default_value = sun_vec[2]
    ndotl = nt.nodes.new("ShaderNodeVectorMath")
    ndotl.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Normal"], ndotl.inputs[0])
    nt.links.new(sun_xyz.outputs["Vector"], ndotl.inputs[1])
    day_mask = nt.nodes.new("ShaderNodeMapRange")
    day_mask.clamp = True
    day_mask.inputs["From Min"].default_value = -0.15
    day_mask.inputs["From Max"].default_value = 0.35
    day_mask.inputs["To Min"].default_value = 0.0
    day_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(ndotl.outputs["Value"], day_mask.inputs["Value"])
    rim_masked = nt.nodes.new("ShaderNodeMath")
    rim_masked.operation = "MULTIPLY"
    nt.links.new(pow_node.outputs["Value"], rim_masked.inputs[0])
    nt.links.new(day_mask.outputs["Result"], rim_masked.inputs[1])

    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = hex_to_linear_rgba(color_hex, alpha=1.0)
    strg = nt.nodes.new("ShaderNodeMath")
    strg.operation = "MULTIPLY"
    strg.inputs[1].default_value = float(strength)
    nt.links.new(rim_masked.outputs["Value"], strg.inputs[0])
    nt.links.new(strg.outputs["Value"], emit.inputs["Strength"])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(transparent.outputs["BSDF"], add.inputs[0])
    nt.links.new(emit.outputs["Emission"], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_black_hole_lens_material(name: str) -> Any:
    """Billboard lens disc for a non-sheet black hole.

    A camera-facing disc whose radial ramp paints the honest picture:
    a pure black shadow disc (impact parameter below about 2.6
    Schwarzschild radii, here the inner 0.80 of the disc radius; the
    disc edge is the lens-glow extent past the shadow), a thin bright
    photon ring just outside it, and a fading glow to the disc edge.
    This is a 2D billboard approximation of the lensing picture, not
    a ray-traced deflection; the docstring and the film scripts must
    describe it as such.

    The ramp coordinate is the Generated XY radius normalized to the
    disc bounding box, so the shadow/ring fractions hold at any disc
    radius. Object coordinates are in scene units: a 0.55-unit disc
    never reached the 0.84 ramp stop and rendered as a plain black
    disc with no photon ring (three-body film, Mac occupancy 0.30
    percent), and a 2.6-unit disc put the ring at 0.9 units instead
    of 0.9 of the radius.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    # Generated coords span the disc bounding box [0, 1] in X/Y at
    # any radius; q = 2 * |(x, y) - 0.5| is 0 at the centre and 1
    # at the rim, which is what the ramp stops below are fractions
    # of.
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    dx = _math_node(nt, "SUBTRACT", [sep.outputs["X"], 0.5])
    dy = _math_node(nt, "SUBTRACT", [sep.outputs["Y"], 0.5])
    len2 = _math_node(
        nt, "ADD",
        [_math_node(nt, "MULTIPLY", [dx, dx]),
         _math_node(nt, "MULTIPLY", [dy, dy])],
    )
    radius = _math_node(
        nt, "MULTIPLY",
        [_math_node(nt, "SQRT", [len2]), 2.0],
        clamp=True,
    )

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.0, 0.0, 0.0, 1.0)
    elems[1].position = 1.0
    elems[1].color = (0.0, 0.0, 0.0, 0.0)
    e_shadow = elems.new(0.80)
    e_shadow.color = (0.0, 0.0, 0.0, 1.0)
    e_ring = elems.new(0.90)
    e_ring.color = (1.0, 0.95, 0.85, 1.0)
    e_halo = elems.new(0.97)
    e_halo.color = (0.55, 0.40, 0.25, 0.45)

    nt.links.new(radius, ramp.inputs["Fac"])
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 3.0
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(ramp.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _math_node(nt: Any, operation: str, inputs: Any, clamp: bool = False) -> Any:
    """One ShaderNodeMath; inputs are sockets or float constants."""
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = operation
    node.use_clamp = bool(clamp)
    for i, value in enumerate(inputs):
        if isinstance(value, (int, float)):
            node.inputs[i].default_value = float(value)
        else:
            nt.links.new(value, node.inputs[i])
    return node.outputs["Value"]


def _transparent_emission_mix(
    nt: Any, out: Any, color_socket: Any, strength_socket: Any, alpha_socket: Any
) -> None:
    """Emission mixed over transparency by alpha; shared shell finish."""
    emit = nt.nodes.new("ShaderNodeEmission")
    if isinstance(color_socket, tuple):
        emit.inputs["Color"].default_value = color_socket
    else:
        nt.links.new(color_socket, emit.inputs["Color"])
    if isinstance(strength_socket, (int, float)):
        emit.inputs["Strength"].default_value = float(strength_socket)
    else:
        nt.links.new(strength_socket, emit.inputs["Strength"])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(alpha_socket, mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def make_corona_shell_material(
    name: str,
    teff_k: float = 5778.0,
    strength: float = STAR_CORONA_STRENGTH,
    power: float = 2.6,
    alpha_scale: float = 0.85,
) -> Any:
    """Translucent corona shell material for a 1.45x R sphere.

    LayerWeight.Facing raised to ``power`` makes the shell transparent
    face-on (the granulated photosphere stays crisp) and luminous at
    the limb, matching corona_shell_profile's quadratic falloff.
    Colour is the slightly cooled blackbody tint of the star.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    rim = _math_node(nt, "POWER", [layer.outputs["Facing"], float(power)], clamp=True)
    alpha = _math_node(nt, "MULTIPLY", [rim, float(alpha_scale)], clamp=True)
    tint = blackbody_rgb(float(teff_k) * 0.92)
    _transparent_emission_mix(
        nt, out, (tint[0], tint[1], tint[2], 1.0), float(strength), alpha
    )
    return mat


HALO_SHELL_RADIUS_FACTOR = 1.6


def make_halo_shell_material(
    name: str,
    teff_k: float = 5778.0,
    strength: float = 0.095,
    power: float = 2.0,
    alpha_scale: float = 0.45,
) -> Any:
    """Decaying halo shell for a 1.6x R sphere around a star.

    Alpha is (1 - LayerWeight.Facing) ** power: brightest where
    the shell faces the camera and falling to zero at the shell
    limb, so projected brightness decays monotonically outward
    from the photosphere. The corona shell material does the
    opposite (luminous limb ring); measured Dec 18, 2026 it gave
    V4 halo profile [0.119, 0.226, 0.010] on Venus frame 0, a
    ring, not a halo. Bloom cannot carry this instead: the look
    contract caps bloom halo strength at the house 0.35.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    facing = _math_node(
        nt, "SUBTRACT", [1.0, layer.outputs["Facing"]], clamp=True)
    falloff = _math_node(nt, "POWER", [facing, float(power)], clamp=True)
    alpha = _math_node(
        nt, "MULTIPLY", [falloff, float(alpha_scale)], clamp=True)
    tint = blackbody_rgb(float(teff_k) * 0.92)
    _transparent_emission_mix(
        nt, out, (tint[0], tint[1], tint[2], 1.0), float(strength), alpha
    )
    return mat


def make_accretion_disc_material(name: str, strength_scale: float = 1.0) -> Any:
    """Attribute-driven relativistic accretion disc material.

    Per-vertex attributes carry the physics computed by the pure
    helpers: ``disc_color`` (temperature ramp), ``disc_strength``
    (T(r) falloff times delta^3 Doppler beaming times spiral shear)
    and ``disc_alpha`` (soft inner/outer edges). The shader only
    multiplies by ``strength_scale`` and mixes over transparency, so
    headless tests assert the exact numbers the render uses.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr_color = nt.nodes.new("ShaderNodeAttribute")
    attr_color.attribute_name = "disc_color"
    attr_color.attribute_type = "GEOMETRY"
    attr_strength = nt.nodes.new("ShaderNodeAttribute")
    attr_strength.attribute_name = "disc_strength"
    attr_strength.attribute_type = "GEOMETRY"
    attr_alpha = nt.nodes.new("ShaderNodeAttribute")
    attr_alpha.attribute_name = "disc_alpha"
    attr_alpha.attribute_type = "GEOMETRY"
    strength = _math_node(
        nt, "MULTIPLY", [attr_strength.outputs["Fac"], float(strength_scale)]
    )
    _transparent_emission_mix(
        nt, out, attr_color.outputs["Color"], strength, attr_alpha.outputs["Fac"]
    )
    return mat


def make_lensing_arch_material(
    name: str,
    strength: float = 3.0,
    color: tuple[float, float, float] = (1.0, 0.78, 0.48),
    arch_half_span: float = 2.91,
) -> Any:
    """Lensed far-side disc arch material (upper/lower photon arch).

    Fade is derived in-shader from object-space X: with arch points at
    x = arch_half_span * cos(theta), sqrt(1 - (x / span)^2) equals
    sin(theta), the lensing_arch_fade shape, so the arch fades where
    it meets the disc and peaks over the shadow with no vertex
    attribute needed on the bevelled curve. This is the standard
    visual approximation of the lensed far side, not a ray-traced
    deflection; film scripts must describe it as such.
    """
    b = _require_bpy()
    if arch_half_span <= 0:
        raise ValueError("arch_half_span must be positive")
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    x_norm = _math_node(nt, "DIVIDE", [sep.outputs["X"], float(arch_half_span)])
    x_sq = _math_node(nt, "MULTIPLY", [x_norm, x_norm])
    fade_base = _math_node(nt, "SUBTRACT", [1.0, x_sq], clamp=True)
    fade = _math_node(
        nt, "POWER", [_math_node(nt, "SQRT", [fade_base]), 0.7], clamp=True
    )
    strength_socket = _math_node(nt, "MULTIPLY", [fade, float(strength)])
    _transparent_emission_mix(
        nt,
        out,
        (float(color[0]), float(color[1]), float(color[2]), 1.0),
        strength_socket,
        fade,
    )
    return mat


def make_relativistic_jet_material(
    name: str,
    strength: float = 3.2,
    color: tuple[float, float, float] = (0.55, 0.75, 1.0),
) -> Any:
    """Collimated blue-white plasma jet cone material.

    Bright through the cone axis, fading at the silhouette edge
    ((1 - Facing)^1.5), with object-space noise streaks along the
    cone. Only built for pinned active objects; the guard lives in
    blender_kit.morphology.black_hole_jet_allowed.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    facing_inv = _math_node(
        nt, "SUBTRACT", [1.0, layer.outputs["Facing"]], clamp=True
    )
    core = _math_node(nt, "POWER", [facing_inv, 1.5], clamp=True)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 3.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    streak = _math_node(
        nt, "MULTIPLY_ADD", [noise.outputs["Fac"], 0.5, 0.75]
    )
    alpha = _math_node(nt, "MULTIPLY", [core, 0.8], clamp=True)
    strength_socket = _math_node(
        nt, "MULTIPLY", [streak, float(strength)]
    )
    _transparent_emission_mix(
        nt,
        out,
        (float(color[0]), float(color[1]), float(color[2]), 1.0),
        strength_socket,
        alpha,
    )
    return mat


def make_dust_torus_material(
    name: str,
    strength: float = 0.35,
    color: tuple[float, float, float] = (0.45, 0.28, 0.14),
) -> Any:
    """Dusty torus material: dim warm brown, noise-broken alpha.

    Only built for pinned active objects (M87*, TON 618); dormant
    black holes and Sgr A* get no torus.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    alpha = _math_node(
        nt, "MULTIPLY_ADD", [noise.outputs["Fac"], 0.45, 0.2], clamp=True
    )
    _transparent_emission_mix(
        nt,
        out,
        (float(color[0]), float(color[1]), float(color[2]), 1.0),
        float(strength),
        alpha,
    )
    return mat


def make_luminous_spiral_disk_material(
    name: str,
    radius_units: float = 1.0,
    arms: int = 2,
    strength: float = 1.6,
    pitch_deg: float = 18.0,
) -> Any:
    """Procedural luminous spiral galaxy disk material.

    Replaces the flat cream oval: a radial colour/alpha ramp (gold
    core to blue-white rim to transparent edge) modulated by the
    logarithmic spiral-arm factor spiral_arm_factor, computed in the
    shader from object-space polar coordinates. ``radius_units`` is
    the disk plane half-size, used to normalize object coordinates.
    Layered under the 3D bulge/spiral star cloud, the galaxy reads as
    a glowing spiral from oblique angles with no texture dependency.
    Production builds prefer the textured galaxy_disk plane; this
    procedural material is the fallback when textures are absent,
    and no occupancy claim may cite its alpha as the drawn path.
    """
    b = _require_bpy()
    if radius_units <= 0:
        raise ValueError("radius_units must be positive")
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    xx = _math_node(nt, "MULTIPLY", [sep.outputs["X"], sep.outputs["X"]])
    yy = _math_node(nt, "MULTIPLY", [sep.outputs["Y"], sep.outputs["Y"]])
    r_len = _math_node(nt, "SQRT", [_math_node(nt, "ADD", [xx, yy])])
    r_norm = _math_node(
        nt, "DIVIDE", [r_len, float(radius_units)], clamp=True
    )
    theta = _math_node(nt, "ARCTAN2", [sep.outputs["Y"], sep.outputs["X"]])
    r_floor = _math_node(nt, "MAXIMUM", [r_norm, 0.03])
    log_r = _math_node(nt, "LOGARITHM", [r_floor, math.e])
    winding = int(arms) / max(math.tan(math.radians(float(pitch_deg))), 0.05)
    phase = _math_node(
        nt,
        "SUBTRACT",
        [
            _math_node(nt, "MULTIPLY", [theta, float(int(arms))]),
            _math_node(nt, "MULTIPLY", [log_r, winding]),
        ],
    )
    wave = _math_node(
        nt,
        "MULTIPLY_ADD",
        [_math_node(nt, "SINE", [phase]), 0.5, 0.5],
        clamp=True,
    )
    arm_factor = _math_node(nt, "POWER", [wave, 3.0], clamp=True)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (1.0, 0.86, 0.58, 1.0)  # gold core
    elems[1].position = 1.0
    elems[1].color = (0.45, 0.60, 0.95, 0.0)  # transparent blue rim
    e_mid = elems.new(0.28)
    e_mid.color = (0.98, 0.80, 0.58, 0.65)
    # Outer alpha 0.36 (was 0.22): the disk edge past 0.62 of the
    # radius fell under the visual-craft luma floor, so a widening
    # shot measured only the inner disk (Milky Way halo film mid
    # occupancy 2.17 percent). The stellar disk does extend to the
    # drawn radius; this keeps its outer third readable, still
    # fading to transparent at the rim.
    e_outer = elems.new(0.62)
    e_outer.color = (0.62, 0.72, 1.0, 0.36)
    nt.links.new(r_norm, ramp.inputs["Fac"])

    arm_mix = nt.nodes.new("ShaderNodeMix")
    arm_mix.data_type = "RGBA"
    arm_mix.inputs[7].default_value = (0.62, 0.76, 1.0, 1.0)
    nt.links.new(
        _math_node(nt, "MULTIPLY", [arm_factor, 0.55], clamp=True),
        arm_mix.inputs["Factor"],
    )
    nt.links.new(ramp.outputs["Color"], arm_mix.inputs[6])

    alpha = _math_node(
        nt,
        "MULTIPLY",
        [
            ramp.outputs["Alpha"],
            _math_node(
                nt, "MULTIPLY_ADD", [arm_factor, 0.75, 0.30], clamp=True
            ),
        ],
        clamp=True,
    )
    strength_socket = _math_node(
        nt,
        "MULTIPLY",
        [
            _math_node(nt, "MULTIPLY_ADD", [arm_factor, 1.1, 0.6]),
            float(strength),
        ],
    )
    _transparent_emission_mix(
        nt, out, arm_mix.outputs[2], strength_socket, alpha
    )
    return mat



# ---------------------------------------------------------------------------
# Rig v6 Phase 3 part B: hero worlds. Earth hero texture stack, Europa
# cutaway surface and walls, aurora curtains, glowing dipole loops,
# magnetopause bow edge, solar-wind streaks, eclipse umbra track.
# Pure helpers first; bpy builders below stay lazy through _require_bpy.
# ---------------------------------------------------------------------------

#: Earth hero texture stack, role -> file in data/textures. Day map,
#: cloud deck, ocean specular, relief normal and night lights are the
#: five layers make_planet_pbr_material already composites; the hero
#: material pins them on with hero roughness and reports any missing
#: layer instead of silently dropping to a flat blue ball.
EARTH_HERO_TEXTURE_ROLES: dict[str, str] = {
    "day": PLANET_TEXTURES["Earth"],
    "clouds": PLANET_AUX_TEXTURES["Earth"]["clouds"],
    "specular": PLANET_AUX_TEXTURES["Earth"]["specular"],
    "normal": PLANET_AUX_TEXTURES["Earth"]["normal"],
    "night": PLANET_AUX_TEXTURES["Earth"]["night"],
}

#: Aurora curtain colours, linear RGB: green oxygen base, teal
#: mid-curtain, violet nitrogen top.
AURORA_COLOR_STOPS: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.00, (0.10, 1.00, 0.38)),
    (0.45, (0.10, 0.85, 0.70)),
    (1.00, (0.52, 0.28, 1.00)),
)


def earth_hero_texture_plan(
    textures_dir: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Role -> {file, path, exists} for the Earth hero texture stack."""
    tex_root = Path(textures_dir) if textures_dir is not None \
        else default_textures_dir()
    return {
        role: {"file": fname, "path": str(tex_root / fname),
               "exists": (tex_root / fname).exists()}
        for role, fname in EARTH_HERO_TEXTURE_ROLES.items()
    }


def earth_hero_missing_textures(
    textures_dir: Path | str | None = None,
) -> list[str]:
    """Hero roles with no file on disk; empty means the stack is whole."""
    return [role for role, info in earth_hero_texture_plan(textures_dir).items()
            if not info["exists"]]


def aurora_color(
    height_frac: float, storm: float = 0.0,
) -> tuple[float, float, float]:
    """Aurora colour at curtain height 0 (base) to 1 (top).

    Green base through teal to violet top. ``storm`` in [0, 1] pulls
    the violet down the curtain (storm aurora shows more purple at
    lower altitude) by remapping height before the ramp.
    """
    h = min(max(float(height_frac), 0.0), 1.0)
    s = min(max(float(storm), 0.0), 1.0)
    h = min(1.0, h * (1.0 + 0.45 * s))
    stops = AURORA_COLOR_STOPS
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if h <= p1:
            frac = 0.0 if p1 == p0 else (h - p0) / (p1 - p0)
            return tuple(c0[i] + (c1[i] - c0[i]) * frac  # type: ignore[return-value]
                         for i in range(3))
    return stops[-1][1]


def aurora_alpha(height_frac: float) -> float:
    """Curtain alpha profile: bright base, fading top.

    Matches the per-vertex aurora_alpha morphology bakes (base ray
    factor times this profile, top row at 0.12 of base).
    """
    h = min(max(float(height_frac), 0.0), 1.0)
    return (1.0 - h) ** 1.5 * 0.88 + 0.12


def dipole_glow_strength(l_shell: float) -> float:
    """Emission strength for a dipole loop at L shell.

    Inner loops glow brightest (2.6 at L 2, above the bloom core so
    loops read as light, the Phase 3 fix for invisible dipole lines);
    outer loops fall as 1/sqrt(L) so the cage does not white out.
    """
    if l_shell < 1.0:
        raise ValueError("l_shell must be >= 1")
    return min(2.8, max(0.7, 2.6 * math.sqrt(2.0 / float(l_shell))))


def bow_edge_alpha(theta_deg: float) -> float:
    """Magnetopause shell alpha by angle from the Sun-Earth line.

    Faint at the nose (the Earth and loops stay readable through it),
    brightest near the terminator flank where the bow edge ring sits,
    fading down the tail.
    """
    theta = min(max(float(theta_deg), 0.0), 180.0)
    return 0.06 + 0.30 * math.exp(-((theta - 82.0) / 38.0) ** 2)


def solar_wind_streak_strength(speed_km_s: float) -> float:
    """Streak emission by wind speed: 0.8 at 300 km/s, 2.2 at 900."""
    v = min(max(float(speed_km_s), 300.0), 900.0)
    return 0.8 + 1.4 * (v - 300.0) / 600.0


def make_earth_hero_material(
    name: str = "Mat_Earth_Hero",
    textures_dir: Path | str | None = None,
    sun_direction: tuple[float, float, float] | None = (1.0, 0.0, 0.0),
    ambient_emission: float = 0.01,
    night_emission_strength: float = 0.85,
    normal_strength: float = 0.45,
) -> Any:
    """Textured hero Earth: day map, clouds, ocean spec, relief, night.

    Raises FileNotFoundError naming every missing hero layer rather
    than degrading to the flat blue sphere the magnetosphere builder
    used before Phase 3. Ocean roughness comes from the specular map
    (0.42 water, 0.90 land), clouds blend at 0.72, night lights mask
    to the dark side of ``sun_direction``.
    """
    missing = earth_hero_missing_textures(textures_dir)
    if missing:
        raise FileNotFoundError(
            f"Earth hero texture stack incomplete, missing roles: {missing}")
    mat = make_planet_pbr_material(
        "Earth", textures_dir=textures_dir, roughness=0.62,
        ambient_emission=ambient_emission, use_normal_map=True,
        normal_strength=float(normal_strength), use_cloud_layer=True,
        use_night_lights=True,
        night_emission_strength=night_emission_strength,
        sun_direction=sun_direction)
    mat.name = name
    return mat


def make_europa_cutaway_material(
    name: str = "Mat_Europa_Cutaway",
    textures_dir: Path | str | None = None,
    ambient_emission: float = 0.03,
) -> Any:
    """Cracked-ice Europa surface for the cutaway's outer shell.

    Uses the pinned 2k USGS Europa mosaic through the planet PBR stack
    when present; the cutaway mesh UVs keep the texture seam inside
    the removed wedge. Falls back to pale emissive ice only when the
    texture file is absent in a custom directory, so a missing asset
    never renders black.
    """
    resolved = resolve_pinned_surface_maps("Europa", textures_dir=textures_dir)
    if resolved["albedo_path"] is not None:
        mat = make_planet_pbr_material(
            "Europa", textures_dir=textures_dir, roughness=0.55,
            ambient_emission=ambient_emission, use_cloud_layer=False,
            use_night_lights=False)
        mat.name = name
        return mat
    return make_emissive_material(name, (0.82, 0.89, 1.0), strength=0.35)


def make_cutaway_wall_material(
    name: str,
    rgba: tuple[float, float, float, float],
    emission: float = 0.35,
    roughness: float = 0.38,
) -> Any:
    """Cross-section wall material: lit solid with a low self-glow.

    Walls are real planar faces, so they take the SunLight like any
    surface; the small emission keeps the ocean and core readable
    when the wall turns away from the Sun. Ocean walls pass a low
    roughness for a wet glisten, core walls a higher emission.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    nt = ensure_node_tree(mat)
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = tuple(float(v) for v in rgba)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Emission Color"].default_value = tuple(float(v) for v in rgba)
    bsdf.inputs["Emission Strength"].default_value = float(emission)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_aurora_curtain_material(
    name: str = "Mat_Aurora",
    strength: float = 2.4,
    storm: float = 0.0,
) -> Any:
    """Aurora curtain: green-to-violet emission by vertex height.

    Reads morphology's aurora_height / aurora_alpha attributes. The
    colour ramp stops are aurora_color's stops, with the storm remap
    baked as a height scale before the ramp.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr_height = nt.nodes.new("ShaderNodeAttribute")
    attr_height.attribute_name = "aurora_height"
    attr_height.attribute_type = "GEOMETRY"
    attr_alpha = nt.nodes.new("ShaderNodeAttribute")
    attr_alpha.attribute_name = "aurora_alpha"
    attr_alpha.attribute_type = "GEOMETRY"
    height = _math_node(
        nt, "MULTIPLY",
        [attr_height.outputs["Fac"], 1.0 + 0.45 * min(max(float(storm), 0.0), 1.0)],
        clamp=True)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = AURORA_COLOR_STOPS[0][0]
    elems[0].color = (*AURORA_COLOR_STOPS[0][1], 1.0)
    elems[1].position = AURORA_COLOR_STOPS[-1][0]
    elems[1].color = (*AURORA_COLOR_STOPS[-1][1], 1.0)
    mid = elems.new(AURORA_COLOR_STOPS[1][0])
    mid.color = (*AURORA_COLOR_STOPS[1][1], 1.0)
    nt.links.new(height, ramp.inputs["Fac"])
    alpha = _math_node(nt, "MULTIPLY", [attr_alpha.outputs["Fac"], 0.85],
                       clamp=True)
    _transparent_emission_mix(
        nt, out, ramp.outputs["Color"], float(strength), alpha)
    return mat


def make_dipole_loop_material(
    name: str,
    l_shell: float = 2.0,
    color: tuple[float, float, float] = (0.35, 0.80, 1.00),
) -> Any:
    """Glowing dipole loop emission, strength by L shell."""
    return make_emissive_material(
        name, color, strength=dipole_glow_strength(l_shell))


def make_magnetopause_bow_material(
    name: str = "Mat_MagnetopauseBow",
    strength: float = 1.15,
    color: tuple[float, float, float] = (0.30, 0.76, 0.94),
) -> Any:
    """Translucent magnetopause shell with a readable bow edge.

    Fresnel-facing alpha: near-transparent face-on at the nose so
    Earth and the dipole cage stay crisp, luminous at the silhouette
    where the shell turns to the flank. The bow-edge ring curve drawn
    on the surface carries the hard readable edge.

    Alpha is Facing^2 with a 0.05 floor: the shell veil is real
    scene content and counts toward occupancy. An earlier
    Facing^8 / 0.0008 curve hid the veil under the visual-craft
    luma floor to pass occupancy; that was gate gaming. Films
    whose shell fills the frame carry a counted occupancy waiver
    or frame wider instead.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    rim = _math_node(nt, "POWER", [layer.outputs["Facing"], 2.0], clamp=True)
    alpha = _math_node(nt, "MULTIPLY_ADD", [rim, 0.50, 0.05], clamp=True)
    _transparent_emission_mix(
        nt, out, (float(color[0]), float(color[1]), float(color[2]), 1.0),
        float(strength), alpha)
    return mat


def make_solar_wind_streak_material(
    name: str = "Mat_SolarWind",
    speed_km_s: float = 400.0,
    color: tuple[float, float, float] = (1.00, 0.86, 0.55),
) -> Any:
    """Solar-wind streak emission, brighter in a fast storm wind."""
    return make_emissive_material(
        name, color, strength=solar_wind_streak_strength(speed_km_s))


def make_umbra_track_material(
    name: str = "Mat_UmbraTrack",
    darkness: float = 0.02,
) -> Any:
    """Eclipse shadow spot: near-black where umbra_alpha is 1.

    Mixes transparency to a near-black emission by the spot mesh's
    umbra_alpha attribute, so the spot darkens the textured Earth
    under it with a hard umbra edge and a soft penumbra halo from the
    wider cap.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "umbra_alpha"
    attr.attribute_type = "GEOMETRY"
    d = min(max(float(darkness), 0.0), 0.2)
    _transparent_emission_mix(
        nt, out, (d, d, d * 1.4, 1.0), 1.0, attr.outputs["Fac"])
    return mat


# ------------------------------------------------- Rig v6 Phase 6 (P6.3/P6.6)
# MRI disc strands, Einstein lensing halo, photon subrings, pulsar
# beams. Pure factor helpers first (headless-testable, the numbers
# the shaders use); builders stay lazy-bpy. Optically thin pieces
# use additive emission (AddShader over transparency) so EEVEE
# sorting between halo, strands and beams cannot depth-pop; only
# the shadow core and neutron-star sphere write opaque depth.


def mri_strand_factor(r_rs: float, theta_rad: float, shell: int = 0,
                      phase_rad: float = 0.0) -> float:
    """Anisotropic MRI filament brightness at (r, theta), 0..1.

    Azimuthally stretched flux-tube pattern: high azimuthal
    wavenumber, low radial wavenumber, so strands read as long
    shearing filaments, not blobs. ``phase_rad`` is the advected
    phase Omega(r, a*) * t the caller computed, so inner shells
    shear ahead of outer ones. Each of the 5 shells carries its
    own phase offset.
    """
    if r_rs <= 0:
        raise ValueError("r_rs must be positive")
    stretched = math.sin(
        14.0 * (float(theta_rad) - float(phase_rad))
        + 2.2 * math.log(float(r_rs))
        + 1.7 * int(shell))
    fine = math.sin(
        31.0 * (float(theta_rad) - float(phase_rad))
        - 4.0 * math.log(float(r_rs))
        + 0.9 * int(shell))
    return min(1.0, max(0.0, 0.62 + 0.30 * stretched + 0.16 * fine)) ** 1.6


def einstein_halo_alpha(b_rs: float, shadow_rs: float = 2.598076211353316,
                        halo_outer_rs: float = 6.5) -> float:
    """Counter-image halo alpha at impact parameter b, 0..1.

    Zero inside the shadow, peaks hard against the shadow edge
    where the strong-field deflection diverges, then falls off
    to zero at the halo shell radius. Mirrors the magnification
    shape of sim_core.geodesics.einstein_halo_lookup.
    """
    b = float(b_rs)
    if b <= shadow_rs or b >= halo_outer_rs:
        return 0.0
    x = (b - shadow_rs) / (float(halo_outer_rs) - shadow_rs)
    return min(1.0, (1.0 - x) ** 1.8 * (0.35 + 0.65 * math.exp(-6.0 * x)))


def subring_display_width_rs(width_rs: float,
                             floor_rs: float = 0.004) -> float:
    """Drawn subring width with a declared visibility floor.

    True widths shrink 23.1x per order and vanish past n = 1;
    the floor keeps orders 2..3 visible as hairlines. The floor
    is a display value and the film script declares it.
    """
    if width_rs <= 0 or floor_rs <= 0:
        raise ValueError("widths must be positive")
    return max(float(width_rs), float(floor_rs))


def pulsar_beam_fade(axial_frac: float, rim_frac: float = 0.0) -> float:
    """Beam cone fade: bright core at the pole, soft sheath.

    axial_frac 0 at the star, 1 at the cone tip; rim_frac 0 on the
    cone axis, 1 at the silhouette edge. Axial falloff plus a
    Fresnel-style rim term so the cone reads volumetric.
    """
    a = min(max(float(axial_frac), 0.0), 1.0)
    r = min(max(float(rim_frac), 0.0), 1.0)
    return (1.0 - a) ** 1.5 * (1.0 - 0.75 * r * r)


def _additive_emission(nt: Any, out: Any, color: tuple,
                       strength_socket: Any) -> None:
    """AddShader emission over transparency: order-independent."""
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (
        float(color[0]), float(color[1]), float(color[2]), 1.0)
    if isinstance(strength_socket, (int, float)):
        emit.inputs["Strength"].default_value = float(strength_socket)
    else:
        nt.links.new(strength_socket, emit.inputs["Strength"])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(transparent.outputs["BSDF"], add.inputs[0])
    nt.links.new(emit.outputs["Emission"], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Surface"])


def make_mri_strand_material(name: str, strength_scale: float = 1.0) -> Any:
    """MRI strand shell material, attribute-driven like the disc.

    Per-vertex disc_color / disc_strength / disc_alpha carry the
    temperature ramp, delta^3 beaming, strand factor and edge
    fades computed by morphology.mri_disc_strand_mesh_data.
    Additive so the 5 shells stack without sorting pops.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr_color = nt.nodes.new("ShaderNodeAttribute")
    attr_color.attribute_name = "disc_color"
    attr_color.attribute_type = "GEOMETRY"
    attr_strength = nt.nodes.new("ShaderNodeAttribute")
    attr_strength.attribute_name = "disc_strength"
    attr_strength.attribute_type = "GEOMETRY"
    attr_alpha = nt.nodes.new("ShaderNodeAttribute")
    attr_alpha.attribute_name = "disc_alpha"
    attr_alpha.attribute_type = "GEOMETRY"
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(attr_color.outputs["Color"], emit.inputs["Color"])
    strength = _math_node(
        nt, "MULTIPLY",
        [_math_node(nt, "MULTIPLY",
                    [attr_strength.outputs["Fac"],
                     attr_alpha.outputs["Fac"]]),
         float(strength_scale)])
    nt.links.new(strength, emit.inputs["Strength"])
    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(transparent.outputs["BSDF"], add.inputs[0])
    nt.links.new(emit.outputs["Emission"], add.inputs[1])
    nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_einstein_halo_material(
    name: str,
    strength: float = 0.85,
    color: tuple[float, float, float] = (0.82, 0.88, 1.0),
) -> Any:
    """Einstein star-lensing halo: additive, halo_alpha attribute.

    The annulus mesh (morphology.einstein_halo_mesh_data) carries
    per-vertex halo_alpha from einstein_halo_alpha and the
    deflection lookup; the shader only scales it. Background
    stars bend tangentially into the counter-image ring outside
    the 2.598 r_s shadow.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "halo_alpha"
    attr.attribute_type = "GEOMETRY"
    strength_socket = _math_node(
        nt, "MULTIPLY", [attr.outputs["Fac"], float(strength)])
    _additive_emission(nt, out, color, strength_socket)
    return mat


def make_subring_material(
    name: str,
    order: int = 0,
    strength: float = 5.0,
    color: tuple[float, float, float] = (1.0, 0.82, 0.55),
) -> Any:
    """Photon subring hairline emission, dimmer per order.

    Brightness follows the same demagnification as the width:
    each order emits e^-pi of the last, floored so orders 2..3
    stay visible. The floor is declared in the film script.
    """
    if int(order) < 0:
        raise ValueError("order must be non-negative")
    dimming = max(math.exp(-math.pi * int(order)), 0.02)
    return make_emissive_material(
        name, color, strength=float(strength) * dimming)


def make_pulsar_beam_material(
    name: str,
    strength: float = 3.4,
    color: tuple[float, float, float] = (0.62, 0.90, 1.0),
) -> Any:
    """Volumetric Fresnel beam cone, additive.

    Bright through the cone axis, fading at the silhouette edge
    ((1 - Facing)^1.5) and along the axis via the beam_axial
    vertex attribute (0 at the pole, 1 at the tip), matching
    pulsar_beam_fade. Core plus sheath in one cone.
    """
    b = _require_bpy()
    mat = b.data.materials.new(name)
    mat.use_nodes = True
    set_material_render_method(mat, "BLENDED")
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    layer = nt.nodes.new("ShaderNodeLayerWeight")
    layer.inputs["Blend"].default_value = 0.5
    facing_inv = _math_node(
        nt, "SUBTRACT", [1.0, layer.outputs["Facing"]], clamp=True)
    core = _math_node(nt, "POWER", [facing_inv, 1.5], clamp=True)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "beam_axial"
    attr.attribute_type = "GEOMETRY"
    axial = _math_node(
        nt, "POWER",
        [_math_node(nt, "SUBTRACT", [1.0, attr.outputs["Fac"]],
                    clamp=True), 1.5],
        clamp=True)
    strength_socket = _math_node(
        nt, "MULTIPLY",
        [_math_node(nt, "MULTIPLY", [core, axial]), float(strength)])
    _additive_emission(nt, out, color, strength_socket)
    return mat


def make_light_cylinder_material(
    name: str,
    strength: float = 0.9,
    color: tuple[float, float, float] = (0.45, 0.75, 1.0),
) -> Any:
    """Dashed light-cylinder boundary ring emission (reference)."""
    return make_emissive_material(name, color, strength=float(strength))
