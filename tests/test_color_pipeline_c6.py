"""Phase 1 Proposal C6 tests: 16-bit PNGs, dual-scale glare, clamped blur, TPDF dithering, dark-AQ encode."""

from __future__ import annotations

import struct
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from blender_kit.compat_53 import camera_angular_velocity_deg_s
from tests.blender_env import require_blender_ok
from hud_overlay.composite import encode_frames_dir_dithered, encode_ig_mp4
from hud_overlay.draw_hud import composite_hud_over_3d, read_png_float
from verify.verify_film import check_moov_before_mdat, probe_media

REPO_ROOT = Path(__file__).resolve().parent.parent


def _png_bit_depth(path: Path) -> int:
    hdr = path.read_bytes()[:26]
    assert hdr[:8] == b"\x89PNG\r\n\x1a\n"
    assert hdr[12:16] == b"IHDR"
    return int(hdr[24])


def test_blender_16bit_dual_glare_and_clamped_blur(tmp_path: Path) -> None:
    single_png = tmp_path / "single.png"
    dual_png = tmp_path / "dual.png"
    script_path = tmp_path / "check_c6_blender.py"
    script_path.write_text(
        f"""import sys
sys.path.insert(0, {str(REPO_ROOT)!r})

import bpy
from blender_kit.compat_53 import (
    configure_eevee_render,
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_clamped_motion_blur,
)
from blender_kit.camera_rigs import apply_camera_pose, create_camera
from blender_kit.materials import make_emissive_material

for dual, out_p in ((False, {str(single_png)!r}), (True, {str(dual_png)!r})):
    scene = reset_scene()
    configure_eevee_render(scene, width=320, height=540, samples=8)
    assert scene.render.image_settings.color_depth == "16"
    assert scene.render.dither_intensity == 1.0

    # Test clamped motion blur logic
    assert update_clamped_motion_blur(scene, enabled=True, cam_ang_vel_deg_s=10.0) is True
    assert scene.render.use_motion_blur is True
    assert update_clamped_motion_blur(scene, enabled=True, cam_ang_vel_deg_s=60.0) is False
    assert scene.render.use_motion_blur is False

    setup_observatory_world(scene, bg_hex="#05070B")
    setup_fog_glow_compositor(scene, threshold=0.8, strength=0.7, size=0.35, dual_scale=dual)
    if dual:
        glare_nodes = [n for n in scene.compositing_node_group.nodes if n.type == "GLARE"]
        assert len(glare_nodes) == 2
        assert any(n.inputs["Quality"].default_value == "Medium" for n in glare_nodes)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.4, location=(0.0, 0.0, 0.0))
    star = bpy.context.active_object
    star.data.materials.append(make_emissive_material("Star", "#FFD27D", strength=16.0))

    cam = create_camera(scene, lens_mm=50.0)
    apply_camera_pose(cam, (0.0, -10.0, 0.0), (0.0, 0.0, 0.0))
    scene.render.filepath = out_p
    bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["blender", "-b", "--python-use-system-env", "--python", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    require_blender_ok(proc, "Blender C6 check")

    assert _png_bit_depth(single_png) == 16
    assert _png_bit_depth(dual_png) == 16

    f_single = read_png_float(single_png)
    f_dual = read_png_float(dual_png)
    assert f_dual.shape == (540, 320, 3)
    # Dual-scale halo adds gentle wide halo glow around dark perimeter without blowing out corners
    halo_diff = float(np.mean(f_dual - f_single))
    assert halo_diff > 1e-4, f"Dual glare produced insufficient halo boost: {halo_diff}"
    # Corner pixel remains dark Observatory background (#05070B ~ 0.02..0.04)
    assert float(np.mean(f_dual[0, 0])) < 0.08


def test_camera_angular_velocity_and_tpdf_16bit_composite(tmp_path: Path) -> None:
    ang_vel = camera_angular_velocity_deg_s(
        (0.0, -10.0, 0.0), (0.0, 0.0, 0.0),
        (5.0, -8.660254, 0.0), (0.0, 0.0, 0.0),
        dt_sec=1.0,
    )
    assert 29.0 < ang_vel < 31.0

    # Create a smooth 16-bit dark gradient RGB PNG (0..0.06 linear gradient) via ffmpeg
    w, h = 512, 64
    ramp = np.linspace(0, 4096, w, dtype="<u2")
    rgb16 = np.zeros((h, w, 3), dtype="<u2")
    rgb16[..., 0] = ramp[None, :]
    rgb16[..., 1] = ramp[None, :]
    rgb16[..., 2] = (ramp * 3 // 2)[None, :]
    png16 = tmp_path / "grad16.png"
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-i", "-",
            str(png16),
        ],
        input=rgb16.tobytes(),
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert _png_bit_depth(png16) == 16

    arr_f = read_png_float(png16)
    assert len(np.unique(arr_f[..., 0])) > 256

    hud = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(hud)
    d.rectangle([20, 10, 80, 50], fill=(244, 247, 250, 255))
    out_png = composite_hud_over_3d(png16, hud, tmp_path / "comp.png", dither=True, dither_seed=42)
    out_arr = np.asarray(Image.open(out_png), dtype=np.uint8)
    assert out_arr[30, 50, 0] == 244


def test_dark_aq_encode_master_and_ig(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(6):
        arr = np.full((320, 180, 3), 6 + i * 2, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(frames_dir / f"frame_{i:04d}.png")

    wav_path = tmp_path / "silence.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00" * 48000)

    master = encode_frames_dir_dithered(frames_dir, wav_path, tmp_path / "master.mp4", fps=30, width=180, height=320)
    ig = encode_ig_mp4(master, tmp_path / "ig.mp4", duration_sec=0.2)
    assert check_moov_before_mdat(master)
    assert check_moov_before_mdat(ig)
    info = probe_media(master)
    assert info["codec"] == "h264"
    assert info["pix_fmt"] == "yuv420p10le"
    ig_info = probe_media(ig)
    assert ig_info["codec"] == "h264"
    assert ig_info["pix_fmt"] == "yuv420p"
