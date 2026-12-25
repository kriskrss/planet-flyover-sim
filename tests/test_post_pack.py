import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from tools import post_pack as pp

RULES = json.loads(pp.CREDITS.read_text())["rules"]


def test_credits_are_sorted_by_need():
    must, thanks, unknown = pp.credits_for(
        ["data/textures/2k_earth_clouds.jpg", "data/textures/2k_saturn.jpg", "data/textures/nasa_black_marble_2016_3km.jpg",
         "data/fonts/Play-Bold.ttf", "data/textures/2k_saturn_ring_radial.png", "data/new_map.png"], RULES)
    assert must == ["Planet textures: Solar System Scope, CC BY 4.0"]
    assert thanks == ["Earth images: NASA Earth Observatory"]
    assert unknown == ["data/new_map.png"]


def test_private_map_and_star_list_must_be_credited():
    must, _, _ = pp.credits_for(["data/local-only/2mrs/x.npz", "data/hyg_v44.csv.gz", "films/a/out/bg_stars_hyg.npz"], RULES)
    assert len(must) == 2 and "Huchra" in must[0] and "CC BY-SA" in must[1]


def test_every_tracked_data_file_has_a_rule():
    files = subprocess.run(["git", "ls-files", "data"], capture_output=True, text=True, check=True).stdout.split()
    files = [f for f in files if not re.search(r"\.md$|manifest|/legacy/", f)]
    assert files and pp.credits_for(files, RULES)[2] == []


def test_notes_are_checked_across_line_breaks():
    assert pp.missing(["Star data: X, CC BY"], "credit star data:  X,\nCC by please") == []
    assert pp.missing(["Star data: X"], "nothing") == ["Star data: X"]


def test_music_table_and_caption():
    notes = "## Voice\n| 0:01 | no |\n## Music\n\n| Time | Music |\n|---|---|\n| 0:27-0:31 | swell |\n\n## Levels\n| x |\n"
    assert pp.music_rows(notes)[-1] == "| 0:27-0:31 | swell |" and len(pp.music_rows(notes)) == 3
    spec = {"packaging": {"title": "T"}, "hook_opening": {"question": "Why\nnow?"},
            "hud": {"minimal_beats": [{"text": "It moves"}, {"text": "Is it big?"}]}}
    text = pp.caption(spec, ["Credit A"], [])
    assert text.startswith("Why now?\n\nIt moves. Is it big?\n") and text.endswith("Credit A\n")


def test_covers_are_the_strongest_pictures_and_spread_out(tmp_path):
    video = tmp_path / "v.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "270x480", "-r", "30",
                          "-i", "-", "-pix_fmt", "yuv420p", str(video)], stdin=subprocess.PIPE)
    for i in range(360):
        im = np.zeros((480, 270), np.uint8)
        cv2.circle(im, (135, 240), 90 if 200 <= i < 230 else 12, 255, -1)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    found = pp.covers(video, tmp_path, 2.0, 10.0)
    times = [t for _, t in found]
    assert found[0][0] == "cover-1.jpg" and 6.6 <= times[0] < 7.7 and len(found) == 2
    assert abs(times[0] - times[1]) >= 3 and max(times) < 10
    assert (tmp_path / "covers-in-the-grid.jpg").exists() and Path(tmp_path / "cover-1.jpg").exists()
