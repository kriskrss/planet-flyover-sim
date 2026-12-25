import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_core.spec_schema import load_spec
from tools import second_opening as so

FILM = Path("films/what-pulls-our-galaxy")
SPEC = load_spec(FILM / "spec.yaml")
PLAN = yaml.safe_load((FILM / "opening-b.yaml").read_text())


def test_only_the_start_of_the_camera_path_changes():
    new = so.second_spec(SPEC, PLAN)
    meet = so.meeting_frame(SPEC, new)
    assert 3.5 * 30 < meet <= 7.0 * 30 + 2  # one camera point after the first that stays
    assert new.camera.keyframes[-1] == SPEC.camera.keyframes[-1]
    assert new.hud == SPEC.hud and new.hook_opening == SPEC.hook_opening
    assert SPEC.camera.keyframes[0].dist == 0.55


def test_a_new_question_changes_only_until_the_first_line():
    new = so.second_spec(SPEC, {"question": "Where are we all falling?"})
    assert so.meeting_frame(SPEC, new) == round(0.157 * 35 * 30) + 2
    assert new.camera == SPEC.camera


def test_same_film_has_nothing_to_draw():
    assert so.meeting_frame(SPEC, SPEC) == 1


@pytest.mark.parametrize("plan", [
    {}, {**PLAN, "question": "Both?"}, {**PLAN, "keep_from": 3.4}, {**PLAN, "colour": "red"},
    {**PLAN, "keyframes": PLAN["keyframes"][1:]}])
def test_bad_plans_are_refused(plan):
    with pytest.raises(SystemExit):
        so.second_spec(SPEC, plan)


def _video(path, value, seconds):
    raw = b"".join(np.full((96, 64, 3), (value + 3 * i) % 256, np.uint8).tobytes() for i in range(int(30 * seconds)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x96", "-r", "30", "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-video_track_timescale", "15360", str(path)],
                   input=raw, check=True)


def test_the_rest_is_copied_bit_for_bit(tmp_path):
    film, first, out = tmp_path / "film.mp4", tmp_path / "a.mp4", tmp_path / "out.mp4"
    _video(film, 10, 4)
    _video(first, 120, 2)
    assert 2.0 in so.keyframes(film)
    so.splice(first, film, 2.0, out)
    was, now = so.picture_md5(film), so.picture_md5(out)
    assert len(now) == 120 and now[60:] == was[60:] and now[:60] == so.picture_md5(first)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mp4", "film.mp4", "out.mp4"]


def test_frames_are_read_at_the_right_time(tmp_path):
    film = tmp_path / "film.mp4"
    _video(film, 10, 4)
    got = so.decode(film, 45, 3, 30, (64, 96))
    assert got.shape == (3, 96, 64, 3) and abs(int(got[0].mean()) - (10 + 135)) <= 2
