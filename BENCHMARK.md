# Blender 5.3 Headless Metal EEVEE Benchmark

**Date:** December 1, 2026  
**Branch:** `phase0-setup`  
**Script:** `scripts/benchmark_eevee_metal.py`

## Environment

- **Machine:** Apple M4 Max (14-core CPU, 36 GB unified memory, macOS 27.2.1, arm64)
- **Blender:** `Blender 5.3.0` (`hash 02f0899d78e3`, `Mach-O 64-bit executable arm64`)
- **Engine:** `BLENDER_EEVEE` (`taa_render_samples = 16`)
- **Resolution:** `1080x1920` (100% scale, PNG output)
- **Color management:** `AgX` (`AgX - High Contrast`)
- **Compositor:** GPU (`compositor_device = 'GPU'`), `CompositorNodeGlare` (`Type = 'Fog Glow'`, `Quality = 'High'`, `Threshold = 0.8`, `Strength = 0.85`, `Size = 0.75`)
- **Scene:** Emissive warm-gold UV sphere (`Strength = 18.0`) against `#05070B` Observatory Dark world with moving camera

## Per-frame render times

Warm-up control frame (glare muted, `control_no_glare.png`) took `2.4359 s` including first-frame shader setup. The 10 measured benchmark frames with active Fog Glow took:

| Frame | Wall time (s) |
|---|---|
| 0 | 0.5032 |
| 1 | 0.4358 |
| 2 | 0.3937 |
| 3 | 0.3976 |
| 4 | 0.3950 |
| 5 | 0.3737 |
| 6 | 0.3811 |
| 7 | 0.3939 |
| 8 | 0.3922 |
| 9 | 0.3858 |

- **Total 10-frame render time:** `4.0530 s` (sum of per-frame times: `4.0521 s`)
- **Mean per frame:** `0.4052 s`
- **Min / Max per frame:** `0.3737 s` / `0.5032 s`

## Bloom verification

Compared `frame_0000.png` (Fog Glow enabled) against `control_no_glare.png` (glare muted) at `1080x1920`:

- **Background pixels in control (mean RGB < 15):** `1,846,556`
- **Bloom halo pixels (control < 15 and bloom > 25):** `661,614`
- **Mean luminance boost across halo:** `+63.16` (0 to 255 scale)
- **Max luminance boost on background:** `+255.00`

## Phase 0 exit gate verdict

- `blender -b --version` prints `Blender 5.3.0` and binary is `Mach-O 64-bit executable arm64`: **PASS**
- `uv run pytest --collect-only` collects cleanly with `pytest 9.2.0` on Python `3.12.16`: **PASS**
- 10-frame `1080x1920` Metal EEVEE + Fog Glow renders in `< 20 s` (`4.0530 s`) with visible bloom: **PASS**
