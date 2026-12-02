"""Headless 10-frame 1080x1920 EEVEE plus Compositor Fog Glow benchmark for Blender 5.3 on Apple Silicon."""

import json
import math
import os
import time
from pathlib import Path

import bpy


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_world(scene: bpy.types.Scene) -> None:
    world = bpy.data.worlds.new("ObservatoryDark")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is None:
        bg = nt.nodes.new("ShaderNodeBackground")
    # Observatory Dark #05070B in linear RGB
    bg.inputs["Color"].default_value = (0.0015, 0.0021, 0.0037, 1.0)
    bg.inputs["Strength"].default_value = 1.0


def setup_compositor(scene: bpy.types.Scene) -> bpy.types.Node:
    scene.render.use_compositing = True
    scene.render.compositor_device = "GPU"

    nt = bpy.data.node_groups.new("FogGlowCompositor", "CompositorNodeTree")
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
    glare.inputs["Quality"].default_value = "High"
    glare.inputs["Threshold"].default_value = 0.8
    glare.inputs["Strength"].default_value = 0.85
    glare.inputs["Size"].default_value = 0.75

    nt.links.new(rl.outputs["Image"], glare.inputs["Image"])
    nt.links.new(glare.outputs["Image"], out.inputs["Image"])
    return glare


def build_scene() -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Node]:
    clear_scene()
    scene = bpy.context.scene

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1920
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"

    setup_world(scene)
    glare = setup_compositor(scene)

    # Emissive gold sphere (#FFD27D linearized)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(0.0, 0.0, 0.0))
    sphere = bpy.context.active_object
    sphere.name = "EmissiveStar"

    mat = bpy.data.materials.new("WarmGoldEmission")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_mat = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (1.0, 0.65, 0.20, 1.0)
    emit.inputs["Strength"].default_value = 18.0
    nt.links.new(emit.outputs["Emission"], out_mat.inputs["Surface"])
    sphere.data.materials.append(mat)

    # Camera looking at origin
    cam_data = bpy.data.cameras.new("BenchCamera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("BenchCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = bpy.data.objects.new("Target", None)
    target.location = (0.0, 0.0, 0.0)
    scene.collection.objects.link(target)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    cam_obj.location = (0.0, -10.0, 0.0)
    return scene, cam_obj, glare


def main() -> None:
    out_dir = Path(os.environ.get("BENCH_OUT_DIR", "bench_tmp"))
    out_dir.mkdir(parents=True, exist_ok=True)

    scene, cam_obj, glare = build_scene()

    # Warm up shader compilation with a control render (glare muted) so frame 0..9 measure steady render
    glare.mute = True
    cam_obj.location = (0.0, -10.0, 0.0)
    scene.render.filepath = str(out_dir / "control_no_glare.png")
    t_ctrl_0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    t_ctrl = time.perf_counter() - t_ctrl_0

    # Active Fog Glow 10-frame benchmark
    glare.mute = False
    frame_times: list[float] = []
    t_total_0 = time.perf_counter()
    for frame in range(10):
        angle = 0.08 * frame
        cam_obj.location = (
            1.2 * math.sin(angle),
            -10.0 + 0.3 * math.cos(angle),
            0.4 * math.sin(angle * 0.5),
        )
        scene.frame_set(frame)
        scene.render.filepath = str(out_dir / f"frame_{frame:04d}.png")
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        frame_times.append(dt)
    t_total = time.perf_counter() - t_total_0

    summary = {
        "blender_version": bpy.app.version_string,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "engine": scene.render.engine,
        "taa_render_samples": scene.eevee.taa_render_samples,
        "compositor_device": scene.render.compositor_device,
        "control_no_glare_sec": round(t_ctrl, 4),
        "frame_times_sec": [round(x, 4) for x in frame_times],
        "total_10_frames_sec": round(t_total, 4),
        "sum_frame_times_sec": round(sum(frame_times), 4),
        "mean_frame_sec": round(sum(frame_times) / len(frame_times), 4),
        "min_frame_sec": round(min(frame_times), 4),
        "max_frame_sec": round(max(frame_times), 4),
    }
    print("BENCHMARK_JSON:" + json.dumps(summary))


if __name__ == "__main__":
    main()
