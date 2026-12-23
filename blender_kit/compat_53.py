"""Verified Blender 5.3 API wrappers for EEVEE, AgX, Fog Glow, and Metal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import bpy
except ImportError:  # Allow pure-math helpers to run outside Blender.
    bpy = None  # type: ignore[assignment]


# Observatory Dark house palette (decision D2).
PALETTE_HEX: dict[str, str] = {
    "space_bg": "#05070B",
    "core_gold": "#FFD27D",
    "core_white": "#FFF6E5",
    "cyan_wave": "#4CC9F0",
    "trail_coral": "#FF5964",
    "trail_amber": "#F7A072",
    "label_white": "#F4F7FA",
    "hook_mint": "#A8E6CF",
}


def srgb_to_linear(channel: float) -> float:
    """Convert one sRGB color channel in [0, 1] to linear light."""
    c = max(0.0, min(1.0, float(channel)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_srgb_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Parse a #RRGGBB hex string into normalized sRGB RGBA floats."""
    cleaned = hex_str.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-digit hex color, got '{hex_str}'")
    r = int(cleaned[0:2], 16) / 255.0
    g = int(cleaned[2:4], 16) / 255.0
    b = int(cleaned[4:6], 16) / 255.0
    return (r, g, b, float(alpha))


def hex_to_linear_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Parse a #RRGGBB hex string into linear-space RGBA floats for Blender shaders."""
    r, g, b, a = hex_to_srgb_rgba(hex_str, alpha=alpha)
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a)


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError("This function must run inside Blender (bpy is unavailable).")
    return bpy


def reset_scene() -> Any:
    """Reset Blender to an empty factory scene and return the active scene."""
    b = _require_bpy()
    b.ops.wm.read_factory_settings(use_empty=True)
    return b.context.scene


def configure_eevee_render(
    scene: Any,
    width: int = 1080,
    height: int = 1920,
    samples: int = 16,
    fps: int = 30,
    color_mode: str = "RGB",
    color_depth: str = "16",
    dither_intensity: float = 1.0,
    use_motion_blur: bool = False,
    motion_blur_shutter: float = 0.35,
) -> None:
    """Configure Blender 5.3 BLENDER_EEVEE with AgX High Contrast and 16-bit dithered PNG output."""
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.render.image_settings.color_depth = str(color_depth)
    scene.render.dither_intensity = float(dither_intensity)
    scene.render.use_motion_blur = bool(use_motion_blur)
    scene.render.motion_blur_shutter = float(motion_blur_shutter)
    scene.eevee.taa_render_samples = int(samples)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"
    scene.view_settings.exposure = 0.0


def configure_cycles_metal_render(
    scene: Any,
    width: int = 1080,
    height: int = 1920,
    samples: int = 12,
    fps: int = 30,
    color_mode: str = "RGB",
    color_depth: str = "16",
    dither_intensity: float = 1.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Configure Blender 5.3 Cycles on Apple Silicon Metal GPU with OIDN denoising."""
    from blender_kit.volume_builders import configure_cycles_metal_render as _cfg

    return _cfg(
        scene,
        width=width,
        height=height,
        samples=samples,
        fps=fps,
        color_mode=color_mode,
        color_depth=color_depth,
        dither_intensity=dither_intensity,
        **kwargs,
    )


def camera_angular_velocity_deg_s(
    cam_pos_prev: Any,
    target_prev: Any,
    cam_pos_cur: Any,
    target_cur: Any,
    dt_sec: float,
) -> float:
    """Compute camera look-vector angular speed in deg/s between two frames."""
    if float(dt_sec) <= 1e-9:
        return 0.0
    f0 = np.asarray(target_prev, dtype=np.float64) - np.asarray(cam_pos_prev, dtype=np.float64)
    f1 = np.asarray(target_cur, dtype=np.float64) - np.asarray(cam_pos_cur, dtype=np.float64)
    n0 = float(np.linalg.norm(f0))
    n1 = float(np.linalg.norm(f1))
    if n0 < 1e-9 or n1 < 1e-9:
        return 0.0
    dot = max(-1.0, min(1.0, float(np.dot(f0 / n0, f1 / n1))))
    return math.degrees(math.acos(dot)) / float(dt_sec)


def update_clamped_motion_blur(
    scene: Any,
    enabled: bool,
    cam_ang_vel_deg_s: float,
    max_ang_vel_deg_s: float = 25.0,
    shutter: float = 0.35,
) -> bool:
    """Enable EEVEE motion blur only when camera angular speed stays below max_ang_vel_deg_s."""
    active = bool(enabled) and (float(cam_ang_vel_deg_s) <= float(max_ang_vel_deg_s))
    scene.render.use_motion_blur = active
    scene.render.motion_blur_shutter = float(shutter)
    return active


def update_motion_blur_for_frame(
    scene: Any,
    camera_settings: Any,
    frames: Any,
    frame_idx: int,
    fps: int,
) -> bool:
    """Per-frame opt-in motion blur driven by the manifest camera block (Fix 13).

    camera_settings is frame_manifest.json's "camera" dict. Motion blur stays
    off unless the spec opted in (camera.motion_blur); when on, blur is
    enabled only while the camera's angular speed between the previous and
    current manifest frames stays under max_ang_vel_deg_s.
    """
    if not camera_settings or not camera_settings.get("motion_blur"):
        if scene.render.use_motion_blur:
            scene.render.use_motion_blur = False
        return False
    vel = 0.0
    if frame_idx > 0 and fps:
        prev = frames[frame_idx - 1]
        cur = frames[frame_idx]
        vel = camera_angular_velocity_deg_s(
            prev["cam_pos"],
            prev["cam_target"],
            cur["cam_pos"],
            cur["cam_target"],
            1.0 / float(fps),
        )
    return update_clamped_motion_blur(
        scene,
        True,
        vel,
        float(camera_settings.get("max_ang_vel_deg_s", 25.0)),
        float(camera_settings.get("motion_blur_shutter", 0.35)),
    )


def setup_observatory_world(
    scene: Any,
    bg_hex: str = PALETTE_HEX["space_bg"],
    strength: float = 1.0,
    starfield_exr_path: Any = None,
    starfield_strength: float = 1.0,
) -> Any:
    """Create or update the dark Observatory space background world.

    When ``starfield_exr_path`` is provided, samples the equirectangular HDR
    HYG starfield EXR in linear Rec.709 and adds it over the ``bg_hex`` base
    sky color so deep-space background chroma is preserved beneath crisp stars.
    When ``starfield_exr_path`` is None (``look.starfield=false`` or custom
    3D starfield), wires the flat ``bg_hex`` Background shader unchanged.
    """
    b = _require_bpy()
    world = scene.world
    if world is None:
        world = b.data.worlds.new("ObservatoryDark")
        scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.name = "Background"
    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.name = "World Output"
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    base_rgba = hex_to_linear_rgba(bg_hex, alpha=1.0)
    bg.inputs["Color"].default_value = base_rgba
    bg.inputs["Strength"].default_value = float(strength)

    if starfield_exr_path is not None:
        from pathlib import Path

        exr_p = Path(starfield_exr_path)
        if not exr_p.exists() or exr_p.stat().st_size <= 0:
            raise FileNotFoundError(f"Starfield EXR not found: {exr_p}")
        img = b.data.images.load(str(exr_p.resolve()), check_existing=True)
        try:
            img.colorspace_settings.name = "Linear Rec.709"
        except Exception:
            pass

        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        tex_coord.name = "HYG_Starfield_TexCoord"
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.name = "HYG_Starfield_Env"
        env_tex.projection = "EQUIRECTANGULAR"
        env_tex.interpolation = "Linear"
        env_tex.image = img

        star_scale = nt.nodes.new("ShaderNodeVectorMath")
        star_scale.name = "HYG_Starfield_Strength"
        star_scale.operation = "SCALE"
        star_scale.inputs["Scale"].default_value = float(starfield_strength)

        base_rgb = nt.nodes.new("ShaderNodeRGB")
        base_rgb.name = "ObservatoryBaseSky"
        base_rgb.outputs["Color"].default_value = base_rgba

        sky_add = nt.nodes.new("ShaderNodeVectorMath")
        sky_add.name = "ObservatorySkyAdd"
        sky_add.operation = "ADD"

        nt.links.new(tex_coord.outputs["Generated"], env_tex.inputs["Vector"])
        nt.links.new(env_tex.outputs["Color"], star_scale.inputs[0])
        nt.links.new(base_rgb.outputs["Color"], sky_add.inputs[0])
        nt.links.new(star_scale.outputs["Vector"], sky_add.inputs[1])
        nt.links.new(sky_add.outputs["Vector"], bg.inputs["Color"])
    return world


def setup_fog_glow_compositor(
    scene: Any,
    threshold: float = 0.85,
    strength: float = 0.70,
    size: float = 0.70,
    quality: str = "High",
    device: str = "GPU",
    dual_scale: bool = True,
    core_size: float = 0.35,
    halo_size: float = 0.80,
    halo_strength: float = 0.35,
    halo_quality: str = "Medium",
) -> Any:
    """Set up Blender 5.3 GPU dual-scale Fog Glow compositor node group on bright emissive sources."""
    b = _require_bpy()
    scene.render.use_compositing = True
    scene.render.compositor_device = device

    nt = b.data.node_groups.new("FogGlowCompositor", "CompositorNodeTree")
    nt.interface.new_socket(
        name="Image",
        in_out="OUTPUT",
        socket_type="NodeSocketColor",
    )
    scene.compositing_node_group = nt

    rl = nt.nodes.new("CompositorNodeRLayers")
    out = nt.nodes.new("NodeGroupOutput")

    glare_core = nt.nodes.new("CompositorNodeGlare")
    glare_core.inputs["Type"].default_value = "Fog Glow"
    glare_core.inputs["Quality"].default_value = quality
    glare_core.inputs["Threshold"].default_value = float(threshold)
    glare_core.inputs["Strength"].default_value = float(strength)
    glare_core.inputs["Size"].default_value = float(core_size if dual_scale else size)
    nt.links.new(rl.outputs["Image"], glare_core.inputs["Image"])

    if not dual_scale:
        nt.links.new(glare_core.outputs["Image"], out.inputs["Image"])
        return glare_core

    glare_halo = nt.nodes.new("CompositorNodeGlare")
    glare_halo.inputs["Type"].default_value = "Fog Glow"
    # Fix 12: the halo is a broad low-frequency pass; running it at High made
    # it a second full-res FFT glare pass (+0.24 to +0.29 s/frame). Medium is
    # visually indistinguishable for the halo and much cheaper.
    glare_halo.inputs["Quality"].default_value = halo_quality
    glare_halo.inputs["Threshold"].default_value = max(0.2, float(threshold) * 0.85)
    glare_halo.inputs["Strength"].default_value = float(halo_strength)
    glare_halo.inputs["Size"].default_value = float(halo_size)
    nt.links.new(rl.outputs["Image"], glare_halo.inputs["Image"])

    # Combine core-glow Image + halo-only Glare pass so base scene pixels are never double-brightened.
    mix_add = nt.nodes.new("ShaderNodeMix")
    mix_add.data_type = "RGBA"
    mix_add.blend_type = "ADD"
    mix_add.inputs[0].default_value = 1.0  # Factor
    nt.links.new(glare_core.outputs["Image"], mix_add.inputs[6])   # RGBA A
    nt.links.new(glare_halo.outputs["Glare"], mix_add.inputs[7])   # RGBA B
    nt.links.new(mix_add.outputs[2], out.inputs["Image"])          # RGBA Result
    return glare_core


def ensure_node_tree(mat: Any) -> Any:
    """Return a material's node tree, enabling nodes only if needed."""
    if not mat.use_nodes:
        mat.use_nodes = True
    return mat.node_tree


def set_material_render_method(mat: Any, method: str = "DITHERED") -> None:
    """Set Blender 5.x surface render method without deprecated use_transparency."""
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = method


def update_scene_frame(scene: Any, frame: int) -> None:
    """Set the current scene frame and flush dependency graph updates."""
    b = _require_bpy()
    scene.frame_set(int(frame))
    b.context.view_layer.update()
