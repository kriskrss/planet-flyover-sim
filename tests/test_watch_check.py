import numpy as np

from tools.watch_check import advice, frame_stats

RNG = np.random.default_rng(3)
SKY = RNG.integers(20, 200, (60, 200)).astype(np.uint8)


def film(speed, n=120):
    """A textured picture sliding sideways, `speed(i)` pixels on frame i."""
    x = np.cumsum([speed(i) for i in range(n)]).astype(int)
    return [np.roll(SKY, k, axis=1)[:, :80] for k in x]


def notes(frames):
    return " ".join(advice(frame_stats(frames, 30)))


def test_steady_film_has_nothing_to_flag():
    assert notes(film(lambda i: 1)) == ""


def test_slow_start_is_flagged():
    text = notes(film(lambda i: 0 if i < 20 else 1))
    assert "Slow start" in text and "Still picture from 0.0 s" in text


def test_freeze_in_the_middle_is_flagged_once():
    text = notes(film(lambda i: 0 if 60 <= i < 90 else 1))
    assert text.count("Still picture") == 1 and "Slow start" not in text


def test_black_ending_is_flagged():
    f = film(lambda i: 1)
    text = notes(f[:90] + [np.zeros_like(f[0])] * 30)
    assert "Dark ending" in text and "Plain ending" in text
