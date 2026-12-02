"""Verified Blender 5.3 API wrappers for EEVEE, AgX, Fog Glow, and Metal."""

from __future__ import annotations

from typing import Any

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
) -> None:
    """Configure Blender 5.3 BLENDER_EEVEE with AgX High Contrast for portrait PNG frames."""
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.eevee.taa_render_samples = int(samples)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"
    scene.view_settings.exposure = 0.0


def setup_observatory_world(
    scene: Any,
    bg_hex: str = PALETTE_HEX["space_bg"],
    strength: float = 1.0,
) -> Any:
    """Create or update the dark Observatory space background world."""
    b = _require_bpy()
    world = scene.world
    if world is None:
        world = b.data.worlds.new("ObservatoryDark")
        scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.get("World Output")
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = hex_to_linear_rgba(bg_hex, alpha=1.0)
    bg.inputs["Strength"].default_value = float(strength)
    return world


def setup_fog_glow_compositor(
    scene: Any,
    threshold: float = 0.85,
    strength: float = 0.70,
    size: float = 0.70,
    quality: str = "High",
    device: str = "GPU",
) -> Any:
    """Set up Blender 5.3 GPU compositor Fog Glow node group on bright emissive sources."""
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
    glare = nt.nodes.new("CompositorNodeGlare")
    out = nt.nodes.new("NodeGroupOutput")

    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Quality"].default_value = quality
    glare.inputs["Threshold"].default_value = float(threshold)
    glare.inputs["Strength"].default_value = float(strength)
    glare.inputs["Size"].default_value = float(size)

    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], out.inputs["Image"])
    return glare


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
