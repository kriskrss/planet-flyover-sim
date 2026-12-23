"""Rig v6 Phase 5 Part A: compilation execute concat.

Execute joins episode masters and 1.2s bridge cards in plan order
under one continuous score mastered to -16 LUFS. Dry-run stays the
default and runs no score build and no ffmpeg. The execute path is
tested with the score builder and subprocess mocked; the ffmpeg
command itself is pure construction and pinned directly.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tools import build_compilation
from tools.build_compilation import build, ffmpeg_command, plan_compilation


def _episodes(tmp_path: Path, durations=(40.0, 40.0, 40.0),
              create: bool = False) -> list[dict]:
    episodes = []
    for i, dur in enumerate(durations):
        master = tmp_path / f"ep{i}.mp4"
        if create:
            master.write_bytes(b"not a real master; ffmpeg is mocked")
        episodes.append({"slug": f"ep{i}", "title": f"Episode {i}",
                         "master": str(master), "duration_sec": dur})
    return episodes


def _inputs(cmd: list[str]) -> list[str]:
    return [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-i"]


def _filter_graph(cmd: list[str]) -> str:
    return cmd[cmd.index("-filter_complex") + 1]


def test_plan_counts_bridges_and_one_continuous_score(tmp_path):
    plan = plan_compilation(_episodes(tmp_path))
    assert plan["total_sec"] == pytest.approx(122.4)
    assert [s["kind"] for s in plan["segments"]] == [
        "episode", "bridge", "episode", "bridge", "episode"]
    bridges = [s for s in plan["segments"] if s["kind"] == "bridge"]
    assert [s["duration_sec"] for s in bridges] == [1.2, 1.2]
    assert [s["next_slug"] for s in bridges] == ["ep1", "ep2"]
    assert plan["climax_timestamps_sec"] == pytest.approx(
        [38.0, 79.2, 120.4])
    score = plan["score"]
    assert score["kind"] == "continuous"
    assert score["duration_sec"] == pytest.approx(122.4)
    assert score["target_lufs"] == -16.0
    assert score["true_peak_ceiling_dbtp"] == -1.2
    assert score["segment_times_sec"] == pytest.approx([0.0, 41.2, 82.4])
    assert score["episode_audio"] == "muted"


def test_dry_run_is_default_and_runs_no_score_or_ffmpeg(
        tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("dry-run must not build a score or run ffmpeg")

    monkeypatch.setattr(build_compilation, "build_continuous_score", explode)
    monkeypatch.setattr(build_compilation.subprocess, "run", explode)
    out = tmp_path / "comp" / "master.mp4"
    plan = build(_episodes(tmp_path), out)  # dry-run default
    assert plan["executed"] is False
    assert not out.exists()
    assert not Path(plan["score_path"]).exists()
    assert len(plan["bridge_cards"]) == 2
    assert all(Path(card).exists() for card in plan["bridge_cards"])
    # The recorded command is the real execute command, bridges and
    # score included, so a dry-run shows exactly what execute runs.
    inputs = _inputs(plan["ffmpeg_command"])
    assert inputs[1] == plan["bridge_cards"][0]
    assert inputs[3] == plan["bridge_cards"][1]
    assert inputs[-1] == plan["score_path"]


def test_ffmpeg_command_construction(tmp_path):
    episodes = _episodes(tmp_path)
    plan = plan_compilation(episodes)
    for seg in plan["segments"]:
        if seg["kind"] == "bridge":
            seg["card_path"] = str(tmp_path / f"bridge_{seg['next_slug']}.png")
    out = tmp_path / "master.mp4"
    score = tmp_path / "master.score.wav"
    cmd = ffmpeg_command(plan, out, score)

    # Inputs in plan order: episode, bridge, episode, bridge,
    # episode, then the one continuous score last.
    assert _inputs(cmd) == [
        episodes[0]["master"], plan["segments"][1]["card_path"],
        episodes[1]["master"], plan["segments"][3]["card_path"],
        episodes[2]["master"], str(score)]
    # Each bridge still loops for exactly 1.2s at the output fps.
    assert cmd.count("-loop") == 2
    for i, arg in enumerate(cmd):
        if arg == "-loop":
            assert cmd[i:i + 6] == ["-loop", "1", "-framerate", "30",
                                    "-t", "1.200"]
    graph = _filter_graph(cmd)
    assert "trim=duration=40.000" in graph
    assert graph.count("trim=duration=1.200") == 2
    assert graph.count("scale=1080:1920") == 5
    assert "concat=n=5:v=1:a=0[vout]" in graph
    # Only the score (input 5) is mapped as audio; episode audio
    # streams are never referenced.
    assert "[5:a]atrim=0:122.400" in graph
    assert "apad=whole_dur=122.400" in graph
    assert "[0:a]" not in graph and "[2:a]" not in graph
    assert cmd[cmd.index("-map"):cmd.index("-map") + 4] == [
        "-map", "[vout]", "-map", "[aout]"]
    assert cmd[cmd.index("-crf") + 1] == "18"
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-ar") + 1] == "48000"
    assert cmd[cmd.index("-t", cmd.index("-movflags")) + 1] == "122.400"
    assert cmd[-1] == str(out)
    assert "concat" not in [cmd[i + 1] for i, a in enumerate(cmd)
                            if a == "-f"]


def test_ffmpeg_command_fails_loud_without_bridge_card(tmp_path):
    plan = plan_compilation(_episodes(tmp_path))
    with pytest.raises(ValueError, match="card_path"):
        ffmpeg_command(plan, tmp_path / "master.mp4",
                       tmp_path / "master.score.wav")
    with pytest.raises(ValueError, match="continuous score"):
        ffmpeg_command(plan, tmp_path / "master.mp4", "")


def test_execute_mocked_score_and_ffmpeg(tmp_path, monkeypatch):
    episodes = _episodes(tmp_path, create=True)
    score_calls = []

    def fake_score(plan, score_path, source_score=None, key=None,
                   bpm=None, seed=None):
        score_calls.append({"plan": plan, "score_path": str(score_path),
                            "source_score": source_score, "key": key,
                            "bpm": bpm, "seed": seed})
        return {"path": str(score_path), "target_lufs": -16.0,
                "integrated_lufs": -16.1, "lra_lu": 5.0,
                "true_peak_dbtp": -1.3}

    ffmpeg_calls = []

    def fake_run(cmd, capture_output, text, check):
        ffmpeg_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(build_compilation, "build_continuous_score",
                        fake_score)
    monkeypatch.setattr(build_compilation.subprocess, "run", fake_run)
    monkeypatch.setattr(
        build_compilation, "verify_compilation",
        lambda out, plan: {"duration_sec": plan["total_sec"],
                           "integrated_lufs": -16.0,
                           "true_peak_dbtp": -1.3,
                           "banding": {"score": 0.0}})
    out = tmp_path / "comp" / "master.mp4"
    plan = build(episodes, out, execute=True)

    assert plan["executed"] is True
    assert len(score_calls) == 1
    assert score_calls[0]["plan"]["score"]["duration_sec"] == \
        pytest.approx(122.4)
    assert score_calls[0]["plan"]["score"]["target_lufs"] == -16.0
    assert score_calls[0]["score_path"] == plan["score_path"]
    assert plan["score_measurement"]["integrated_lufs"] == \
        pytest.approx(-16.1)
    assert ffmpeg_calls == [plan["ffmpeg_command"]]
    inputs = _inputs(ffmpeg_calls[0])
    assert inputs[1] == plan["bridge_cards"][0]
    assert inputs[-1] == plan["score_path"]


def test_execute_missing_master_fails_before_score_and_ffmpeg(
        tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("missing inputs must fail before any build")

    monkeypatch.setattr(build_compilation, "build_continuous_score", explode)
    monkeypatch.setattr(build_compilation.subprocess, "run", explode)
    with pytest.raises(FileNotFoundError, match="inputs missing"):
        build(_episodes(tmp_path), tmp_path / "master.mp4", execute=True)


def test_execute_ffmpeg_failure_is_loud(tmp_path, monkeypatch):
    monkeypatch.setattr(
        build_compilation, "build_continuous_score",
        lambda *a, **k: {"integrated_lufs": -16.0})
    monkeypatch.setattr(
        build_compilation.subprocess, "run",
        lambda cmd, **k: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="boom"))
    with pytest.raises(RuntimeError, match="compilation ffmpeg failed"):
        build(_episodes(tmp_path, create=True), tmp_path / "master.mp4",
              execute=True)


def test_build_continuous_score_generates_then_masters_to_minus16(
        tmp_path, monkeypatch):
    from audio_kit import loudness, score_gen

    generated = {}

    def fake_generate(out_wav, duration_sec, climax_timestamps_sec,
                      segment_times_sec, key, bpm, seed):
        generated.update(duration_sec=duration_sec,
                         climaxes=climax_timestamps_sec,
                         segments=segment_times_sec,
                         key=key, bpm=bpm, seed=seed)
        Path(out_wav).write_bytes(b"raw score")
        return Path(out_wav)

    mastered = {}

    def fake_master(in_wav, out_wav, target_lufs,
                    true_peak_ceiling_dbtp):
        mastered.update(in_wav=str(in_wav), out_wav=str(out_wav),
                        target_lufs=target_lufs,
                        true_peak=true_peak_ceiling_dbtp)
        Path(out_wav).write_bytes(b"mastered score")
        return SimpleNamespace(integrated_lufs=-16.05, lra_lu=4.5,
                               true_peak_dbtp=-1.25)

    monkeypatch.setattr(score_gen, "generate_continuous_score",
                        fake_generate)
    monkeypatch.setattr(loudness, "master_continuous_score", fake_master)
    plan = plan_compilation(_episodes(tmp_path))
    score_path = tmp_path / "comp" / "master.score.wav"
    result = build_compilation.build_continuous_score(
        plan, score_path, key="A_minor", bpm=66, seed=7)

    assert generated["duration_sec"] == pytest.approx(122.4)
    assert generated["climaxes"] == pytest.approx([38.0, 79.2, 120.4])
    assert generated["segments"] == pytest.approx([0.0, 41.2, 82.4])
    assert (generated["key"], generated["bpm"], generated["seed"]) == \
        ("A_minor", 66, 7)
    assert mastered["target_lufs"] == -16.0
    assert mastered["true_peak"] == -1.2
    assert mastered["out_wav"] == str(score_path)
    # Raw generated score is an intermediate and is removed.
    assert not Path(mastered["in_wav"]).exists()
    assert result["integrated_lufs"] == pytest.approx(-16.05)


def test_build_continuous_score_source_skips_generation(
        tmp_path, monkeypatch):
    from audio_kit import loudness, score_gen

    def explode(*args, **kwargs):
        raise AssertionError("source score must skip generation")

    monkeypatch.setattr(score_gen, "generate_continuous_score", explode)
    monkeypatch.setattr(
        loudness, "master_continuous_score",
        lambda in_wav, out_wav, **k: SimpleNamespace(
            integrated_lufs=-15.9, lra_lu=3.0, true_peak_dbtp=-1.4))
    source = tmp_path / "licensed.wav"
    source.write_bytes(b"score")
    plan = plan_compilation(_episodes(tmp_path))
    result = build_compilation.build_continuous_score(
        plan, tmp_path / "master.score.wav", source_score=source)
    assert result["target_lufs"] == -16.0
    with pytest.raises(FileNotFoundError, match="continuous score"):
        build_compilation.build_continuous_score(
            plan, tmp_path / "master.score.wav",
            source_score=tmp_path / "missing.wav")


def test_continuous_score_helper_one_piece_with_climax_sync(monkeypatch):
    from audio_kit import score_gen

    calls = []
    monkeypatch.setattr(
        score_gen, "generate_score",
        lambda **kwargs: calls.append(kwargs) or Path(kwargs["out_wav"]))
    out = score_gen.generate_continuous_score(
        "score.wav", duration_sec=122.4,
        climax_timestamps_sec=[120.4, 38.0, 79.2, 38.0],
        segment_times_sec=[82.4, 0.0, 41.2], seed=3)
    assert out == Path("score.wav")
    assert len(calls) == 1
    assert calls[0]["duration_sec"] == pytest.approx(122.4)
    assert calls[0]["sync_events"] == pytest.approx([38.0, 79.2, 120.4])
    assert calls[0]["segment_times"] == pytest.approx([0.0, 41.2, 82.4])
    assert calls[0]["intensity_build"] is True
    with pytest.raises(ValueError, match="climax"):
        score_gen.generate_continuous_score(
            "score.wav", duration_sec=60.0, climax_timestamps_sec=[60.0])
    with pytest.raises(ValueError, match="duration"):
        score_gen.generate_continuous_score("score.wav", duration_sec=0.0)


def test_master_continuous_score_pins_house_target(monkeypatch):
    from audio_kit import loudness

    assert loudness.TARGET_LUFS == -16.0
    assert loudness.TRUE_PEAK_CEILING_DBTP == -1.2
    calls = []
    monkeypatch.setattr(
        loudness, "normalize_audio",
        lambda in_wav, out_wav, **k: calls.append((in_wav, out_wav, k))
        or SimpleNamespace(integrated_lufs=-16.0))
    loudness.master_continuous_score("raw.wav", "score.wav")
    assert calls == [("raw.wav", "score.wav",
                      {"target_lufs": -16.0,
                       "true_peak_ceiling_dbtp": -1.2})]
    with pytest.raises(ValueError, match="target_lufs"):
        loudness.master_continuous_score("raw.wav", "score.wav",
                                         target_lufs=-8.0)
    with pytest.raises(ValueError, match="must differ"):
        loudness.master_continuous_score("same.wav", "same.wav")


def test_16x9_bridge_cards_and_command_size(tmp_path):
    out = tmp_path / "wide" / "master.mp4"
    plan = build(_episodes(tmp_path), out, aspect="16:9")
    assert (plan["width"], plan["height"]) == (1920, 1080)
    with Image.open(plan["bridge_cards"][0]) as card:
        assert card.size == (1920, 1080)
    assert "scale=1920:1080" in _filter_graph(plan["ffmpeg_command"])


def test_cli_dry_run_default(tmp_path, capsys):
    episodes_file = tmp_path / "episodes.json"
    episodes_file.write_text(json.dumps(_episodes(tmp_path)),
                             encoding="utf-8")
    out = tmp_path / "comp" / "master.mp4"
    rc = build_compilation.main(
        ["--episodes", str(episodes_file), "--out", str(out)])
    printed = capsys.readouterr().out
    assert rc == 0
    assert '"executed": false' in printed
    assert "dry-run" in printed
    assert not out.exists()
