import json
import subprocess

import cv2
import numpy as np
import pytest

from tools import grab_reel, reel_reader


def star_field(seed_offset=0, size=1400):
    rng = np.random.default_rng(5 + seed_offset)
    im = np.zeros((size, size), np.uint8)
    for x, y, r, b in zip(*rng.integers(0, size, (2, 2500)), rng.integers(1, 5, 2500), rng.integers(80, 255, 2500)):
        cv2.circle(im, (int(x), int(y)), int(r), int(b), -1)
    return im


def view(sky, zoom, w=360, h=640):
    c = sky.shape[0] / 2
    return cv2.warpAffine(sky, np.float32([[zoom, 0, w / 2 - zoom * c], [0, zoom, h / 2 - zoom * c]]), (w, h))


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Four seconds: growing 20% a second, with a cut at 2.0 s and a white flash at 3.0 s."""
    path = tmp_path_factory.mktemp("reel") / "reel.mp4"
    skies = star_field(), star_field(9) // 2 + 90
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "360x640", "-r", "30",
                          "-i", "-", "-pix_fmt", "yuv420p", "-crf", "12", str(path)], stdin=subprocess.PIPE)
    for i in range(120):
        im = view(skies[i >= 60], 1.2 ** (i / 30))
        p.stdin.write((np.full_like(im, 255) if i == 90 else im).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return path


@pytest.fixture(scope="module")
def reel(video, tmp_path_factory):
    out = tmp_path_factory.mktemp("grabs") / "40-test-reel"
    grab_reel.sys.argv = ["grab_reel", str(video), str(out)]
    assert grab_reel.main() == 0
    return out


def test_grabs_are_named_by_their_time(reel):
    names = sorted(p.name for p in reel.glob("frame-*.jpg"))
    assert names[0] == "frame-001-t0000.0s.jpg" and names[3] == "frame-004-t0001.5s.jpg"
    assert (reel / "contact-sheet-1.jpg").exists() and (reel / "motion-bursts.jpg").exists()


def test_finds_the_cut_but_not_the_flash_and_measures_the_zoom(reel):
    m = json.loads((reel / "motion.json").read_text())
    assert m["cuts"] == [2.0]
    grow = [h["grow"] for h in m["half_seconds"] if h["grow"]]
    assert len(grow) >= 5 and abs(np.median(grow) - 1.2) < 0.03


def test_never_overwrites_grabs(reel, video):
    grab_reel.sys.argv = ["grab_reel", str(video), str(reel)]
    with pytest.raises(SystemExit, match="already has grabs"):
        grab_reel.main()


def test_reader_uses_the_whole_video_and_lists_gaps(reel, tmp_path):
    (reel / "NOTES.md").write_text("# 40\n- On-screen text, in order:\n  1. 0.5s: \"Hello\" with a countdown\n  2. 2.5s: \"Bye\"\n"
                                   "- Shot by shot:\n  - 0-2s: a purple nebula, no trails\n- Planet lesson: add a canyon\n")
    text = reel_reader.read_reel(reel, tmp_path).read_text()
    assert "Measured on the whole video" in text and "Likely cuts: 1, at 2.0 s" in text
    assert "First words at 0.5 s. New words about every 2.0 s." in text
    assert "| Realistic nebula clouds | no |" in text and "| Counter or countdown | yes |" in text
    assert "Glowing trails" not in text and "Ground or sky" not in text


def test_reader_works_from_pictures_alone(reel, tmp_path):
    motion = (reel / "motion.json").read_text()
    (reel / "motion.json").unlink()
    try:
        assert "one every 0.5 s" in reel_reader.read_reel(reel, tmp_path).read_text()
    finally:
        (reel / "motion.json").write_text(motion)
