# Generated-video base + rig overlay

`tools/hybrid_overlay.py` puts the rig's borderless HUD, counter and scale
overlay on a generated video clip. The older restyle route (`flow_pack`,
`veo_api`) was never used by a shipped film and has been removed.

```yaml
hybrid:
  enabled: true
  transport: hybrid_overlay
```

- Run it with `make hybrid-overlay BASE=<clip.mp4>`.
- The clip must match the film's aspect ratio and length. A mismatch fails;
  frames are never cloned or cropped to fit (`TRIM=1` allows a longer clip).
- Both the clip and the master must pass the motion gate, so a still with
  pan and zoom is rejected.
- `upload_pack.json` always carries the AI labels for these films, and needs
  `out/hybrid_overlay_report.json` bound to the current spec and master.
- `hybrid.enabled: false` is the rig-only state. Disabled blocks from older
  specs still load, including their retired keys.
