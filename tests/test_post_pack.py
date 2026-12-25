import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from tools import cover_words as cw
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


def test_cover_moments_are_strong_and_spread_out(tmp_path):
    video = tmp_path / "v.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "270x480", "-r", "30",
                          "-i", "-", "-pix_fmt", "yuv420p", str(video)], stdin=subprocess.PIPE)
    for i in range(360):
        im = np.zeros((480, 270), np.uint8)
        cv2.circle(im, (135, 240), 90 if 200 <= i < 230 else 12, 255, -1)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0
    times = pp.strongest(video, 2.0, 10.0)
    assert len(times) == 2 and 6.6 <= times[0] < 7.7
    assert abs(times[0] - times[1]) >= 3 and max(times) < 10


def test_cover_words_stay_in_the_grid_and_off_the_bright_part():
    im = np.zeros((1920, 1080, 3), np.uint8)
    im[:1000] = 230
    cover, (x0, y0, x1, y1), contrast = cw.write(Image.fromarray(im), "How many sunrises do astronauts see in a day?")
    assert y0 >= 1000 and x0 >= 60 and x1 <= 1020 and y1 <= 1680 and contrast > cw.CONTRAST_MIN
    assert (np.asarray(cover)[y0:y1, x0:x1].max(axis=2) > 200).mean() > 0.05


def test_cover_on_a_white_picture_is_called_hard_to_read():
    assert cw.write(Image.new("RGB", (1080, 1920), "white"), "Why?")[2] < cw.CONTRAST_MIN


def test_every_question_fits_at_a_readable_size():
    for f in Path("films").glob("*/spec.yaml"):
        q = (yaml.safe_load(f.read_text()).get("hook_opening") or {}).get("question")
        if q:
            px, lines = cw.fit(q)
            assert px * 130 / 1080 >= 11 and " ".join(lines) == " ".join(q.split())


def test_no_lonely_last_word():
    assert cw.fit("Where will our galaxy end up?")[1][-1] != "up?"
