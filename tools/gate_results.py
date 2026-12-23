"""Publish-gate writer and binding validation (Rig v7 fix, Dec 18 2026).

Before this module, ``out/gate_results.json`` had no writer in the
pipeline at all, and ``tools.gate_record.compile_pack`` accepted any
seven truthy values under any names, plus any
``hybrid_report.json`` claiming ``verification.passed``. A hand-made
file with gates ``g0``..``g6``, a one-byte master and an unbound
hybrid report compiled ``publish_approved: true``.

Now the only writer is this module, run by ``make build`` and
``make verify`` after the master exists. It executes the real
verifier modules as subprocesses, records each named gate with its
checks, commands and return codes, and binds the record to the
sha256 of ``spec.yaml`` and ``out/master.mp4``. ``compile_pack``
recomputes both hashes and fails closed on any mismatch, so a
record copied from another film, left over from an older master or
spec, or invented with arbitrary gate names cannot approve publish.

Trust boundary, stated plainly: this is integrity binding, not a
signature. Someone with write access to ``out/`` who copies the
exact schema, names, commands and current hashes can still fabricate
a record; no secret exists in this repo to sign with. What binding
removes is the accidental and stale paths: no writer, arbitrary
names, unbound hybrid claims, and approval surviving a rebuild.

The seven named gates are the automated pipeline gates. Caption,
AI-label and posting-operations checks from the approval rubric run
at posting time (account verification cannot pass before posting),
so they are not recorded here and ``publish_approved`` means the
automated gates passed on this exact master and spec with zero
waivers and, for hybrid films, a bound hybrid verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

SCHEMA = "gate_results/v1"
HYBRID_SCHEMA = "hybrid_report/v1"
HYBRID_OVERLAY_SCHEMA = "hybrid_overlay_report/v1"
WRITER = "tools.gate_results"

# gate name -> {check name: verifier module}. Conditional checks may
# record not_applicable only where compile can cross-check the spec
# (schema_version / script_contract / black-hole presence).
GATES: dict[str, dict[str, str]] = {
    "spec_a": {"verify_spec": "verify.verify_spec"},
    "truth_b1": {"verify_truth": "verify.verify_truth"},
    "visibility_b0": {"verify_visibility": "verify.verify_visibility"},
    "claims_a2": {
        "verify_claims": "verify.verify_claims",
        "verify_bh_shadow": "verify.verify_bh_shadow",
    },
    "hud_b2": {"verify_hud_bounds": "verify.verify_hud_bounds"},
    "film_cd": {
        "verify_film": "verify.verify_film",
        "verify_motion": "verify.verify_motion",
        "verify_pixel_gate": "verify.verify_pixel_gate",
    },
    "visual_craft": {
        "verify_visual_craft": "verify.verify_visual_craft",
        "verify_hook_and_loop": "verify.verify_hook_and_loop",
    },
}
REQUIRED_GATES = tuple(GATES)
CONDITIONAL_CHECKS = {"verify_claims", "verify_bh_shadow",
                      "verify_hook_and_loop"}


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sha(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


_BH_BODY_NAMES = {
    "black hole", "ton 618", "ton618", "m87*", "m87", "sgr a*",
    "gaia bh1", "gaia bh2", "gaia bh3", "cygnus x-1",
}


def _raw_has_black_hole(spec_raw: dict) -> bool:
    """Raw-spec mirror of verify_bh_shadow.spec_has_black_hole.

    Writer and validator must agree on applicability without loading
    the full schema (compile_pack stays a pure yaml read), so both
    scan the raw spec: black-hole ladder, tidal/capture actors,
    BH body/parent/hero names, declared jets or dust torus.
    """
    look = spec_raw.get("look") or {}
    if look.get("black_hole_jets") or look.get("black_hole_dust_torus"):
        return True
    for actor in spec_raw.get("actors") or []:
        if not isinstance(actor, dict):
            continue
        if actor.get("kind") == "scale_journey" \
                and actor.get("ladder") == "black_holes":
            return True
        td = actor.get("tidal_disruption") or {}
        if isinstance(td, dict) and td.get("bh_body"):
            return True
        if actor.get("capture") is not None:
            return True
        names = []
        for body in actor.get("bodies") or []:
            names.append(body.get("name") if isinstance(body, dict)
                         else body)
        names += [actor.get("parent_body"), actor.get("hero")]
        if any(name and str(name).strip().lower() in _BH_BODY_NAMES
               for name in names):
            return True
    return False


def _applicability(spec_raw: dict, spec_path: Path | None = None) -> dict:
    """Which conditional checks apply to this spec, from the spec."""
    schema = spec_raw.get("schema_version") or 0
    contract = (spec_raw.get("packaging") or {}).get("script_contract")
    return {
        "verify_claims": schema >= 3,
        "verify_bh_shadow": _raw_has_black_hole(spec_raw),
        "verify_hook_and_loop": schema >= 3 or contract == "v6",
    }


def validate_gate_results(payload, *, slug, spec_sha256, master_sha256,
                          spec_raw: dict, spec_path=None):
    """(passed, blockers) for a gate_results payload against live hashes."""
    blockers: list[str] = []
    if not isinstance(payload, dict) or not payload:
        return False, ["gate_results.json missing or unreadable"]
    if payload.get("schema") != SCHEMA:
        blockers.append(f"gate_results schema is not {SCHEMA}")
    if payload.get("writer") != WRITER:
        blockers.append("gate_results writer is not tools.gate_results")
    if payload.get("passed") is not True:
        blockers.append("gate_results overall passed is not true")
    if payload.get("binding_stable_during_run") is not True:
        blockers.append("spec or master changed while gates ran")
    if payload.get("slug") != slug:
        blockers.append("gate_results slug does not match spec slug")
    if not _is_sha(payload.get("spec_sha256")) \
            or payload.get("spec_sha256") != spec_sha256:
        blockers.append("gate_results spec_sha256 does not match "
                        "current spec.yaml (stale or forged)")
    if not _is_sha(payload.get("master_sha256")) \
            or payload.get("master_sha256") != master_sha256:
        blockers.append("gate_results master_sha256 does not match "
                        "current out/master.mp4 (stale or forged)")
    gates = payload.get("gates")
    if not isinstance(gates, dict):
        return False, blockers + ["gate_results gates is not an object"]
    if set(gates) != set(REQUIRED_GATES):
        blockers.append(
            "gate_results gate names must be exactly "
            + ", ".join(REQUIRED_GATES)
            + f"; got {sorted(gates)}")
    applicable = _applicability(spec_raw, spec_path)
    for gate_name, checks_spec in GATES.items():
        gate = gates.get(gate_name)
        if not isinstance(gate, dict):
            blockers.append(f"gate {gate_name} missing")
            continue
        if gate.get("passed") is not True:
            blockers.append(f"gate {gate_name} not passed")
        checks = gate.get("checks")
        if not isinstance(checks, dict) \
                or set(checks) != set(checks_spec):
            blockers.append(
                f"gate {gate_name} checks must be exactly "
                + ", ".join(sorted(checks_spec)))
            continue
        for check_name, module in checks_spec.items():
            check = checks[check_name]
            if not isinstance(check, dict):
                blockers.append(f"check {check_name} malformed")
                continue
            status = check.get("status")
            if check_name in CONDITIONAL_CHECKS \
                    and not applicable[check_name]:
                if status != "not_applicable" or not check.get("reason"):
                    blockers.append(
                        f"check {check_name} must record "
                        "not_applicable with a reason for this spec")
                continue
            if status != "passed":
                blockers.append(f"check {check_name} status is "
                                f"{status!r}, not passed")
            if check.get("returncode") != 0:
                blockers.append(f"check {check_name} returncode is "
                                f"{check.get('returncode')!r}, not 0")
            commands = check.get("commands")
            if not isinstance(commands, list) or not commands or not any(
                    isinstance(c, list) and len(c) >= 3
                    and c[1] == "-m" and c[2] == module
                    for c in commands):
                blockers.append(
                    f"check {check_name} has no recorded "
                    f"python -m {module} command")
    return not blockers, blockers


def validate_hybrid_report(payload, *, slug, spec_sha256, master_sha256):
    """(passed, blockers): hybrid verification bound to spec + master."""
    blockers: list[str] = []
    if not isinstance(payload, dict) or not payload:
        return False, ["hybrid_report.json missing or unreadable"]
    if payload.get("schema") != HYBRID_SCHEMA:
        blockers.append(f"hybrid_report schema is not {HYBRID_SCHEMA}")
    if payload.get("slug") != slug:
        blockers.append("hybrid_report slug does not match spec slug")
    if payload.get("generation_route") != "hybrid_restyle":
        blockers.append("hybrid_report generation_route is not "
                        "hybrid_restyle")
    if payload.get("instagram_ai_label") is not True:
        blockers.append("hybrid_report instagram_ai_label is not true")
    if not _is_sha(payload.get("spec_sha256")) \
            or payload.get("spec_sha256") != spec_sha256:
        blockers.append("hybrid_report spec_sha256 does not match "
                        "current spec.yaml (stale or forged)")
    if not _is_sha(payload.get("master_sha256")) \
            or payload.get("master_sha256") != master_sha256:
        blockers.append("hybrid_report master_sha256 does not match "
                        "current out/master.mp4 (stale, forged, or "
                        "restyle never composited into this master)")
    if (payload.get("verification") or {}).get("passed") is not True:
        blockers.append("hybrid verification did not pass")
    return not blockers, blockers


def validate_hybrid_overlay_report(payload, *, slug, spec_sha256, master_sha256):
    """(passed, blockers): hybrid_overlay report bound to spec + master (Rig v8 M1.4)."""
    blockers: list[str] = []
    if not isinstance(payload, dict) or not payload:
        return False, ["hybrid_overlay_report.json missing or unreadable"]
    if payload.get("schema") != HYBRID_OVERLAY_SCHEMA:
        blockers.append(
            f"hybrid_overlay_report schema is not {HYBRID_OVERLAY_SCHEMA}"
        )
    if payload.get("slug") != slug:
        blockers.append("hybrid_overlay_report slug does not match spec slug")
    if payload.get("generation_route") != "hybrid_overlay":
        blockers.append(
            "hybrid_overlay_report generation_route is not hybrid_overlay"
        )
    if payload.get("instagram_ai_label") is not True:
        blockers.append("hybrid_overlay_report instagram_ai_label is not true")
    if payload.get("tpad_used") is not False:
        blockers.append("hybrid_overlay_report tpad_used must be false")
    if int(payload.get("cloned_frames") or 0) != 0:
        blockers.append("hybrid_overlay_report detected cloned frames")
    if float(payload.get("aspect_drift_pct", 999.0)) > 0.5:
        blockers.append("hybrid_overlay_report aspect_drift_pct exceeds 0.5%")
    if not _is_sha(payload.get("spec_sha256")) \
            or payload.get("spec_sha256") != spec_sha256:
        blockers.append("hybrid_overlay_report spec_sha256 does not match "
                        "current spec.yaml (stale or forged)")
    if not _is_sha(payload.get("master_sha256")) \
            or payload.get("master_sha256") != master_sha256:
        blockers.append("hybrid_overlay_report master_sha256 does not match "
                        "current out/master.mp4 (stale or forged)")
    if payload.get("passed") is not True:
        blockers.append("hybrid_overlay_report passed is not true")
    mg_base = payload.get("motion_gate_base")
    if not isinstance(mg_base, dict) or mg_base.get("passed") is not True:
        blockers.append("hybrid_overlay_report motion_gate_base did not pass")
    mg = payload.get("motion_gate_master")
    if not isinstance(mg, dict) or mg.get("passed") is not True:
        blockers.append("hybrid_overlay_report motion_gate_master did not pass")
    return not blockers, blockers


def _run(command: list[str], cwd: Path, repo_root: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    proc = subprocess.run(
        [sys.executable, *command[1:]], cwd=cwd, env=env,
        capture_output=True, text=True, timeout=3600)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-8:]
    return {"command": command, "returncode": proc.returncode,
            "output_tail": tail}


def _check(commands: list[list[str]], cwd: Path, repo_root: Path) -> dict:
    runs = [_run(c, cwd, repo_root) for c in commands]
    passed = all(r["returncode"] == 0 for r in runs)
    return {
        "status": "passed" if passed else "failed",
        "returncode": 0 if passed else
        next(r["returncode"] for r in runs if r["returncode"] != 0),
        "commands": [r["command"] for r in runs],
        "output_tail": [line for r in runs for line in r["output_tail"]][-12:],
    }


def _na(reason: str) -> dict:
    return {"status": "not_applicable", "reason": reason,
            "returncode": None, "commands": [], "output_tail": []}


def write_gate_results(film_dir: Path, *, out_dir: Path | None = None,
                       spec_path: Path | None = None) -> dict:
    """Run every named gate on the current master and record the result.

    Paths in recorded commands are film-relative so the record is
    portable; execution runs with cwd=film_dir and the repo root on
    PYTHONPATH. The record is written even when gates fail (passed
    false), so a failed run replaces any older passing record.
    """
    film_dir = Path(film_dir).resolve()
    out_dir = Path(out_dir).resolve() if out_dir else film_dir / "out"
    spec_path = Path(spec_path).resolve() if spec_path \
        else film_dir / "spec.yaml"
    repo_root = Path(__file__).resolve().parent.parent
    spec_raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    slug = spec_raw.get("slug") or film_dir.name
    master = out_dir / "master.mp4"

    def rel(p: Path) -> str:
        return os.path.relpath(p, film_dir)

    spec_rel, out_rel, master_rel = rel(spec_path), rel(out_dir), rel(master)
    spec_sha_before = sha256_file(spec_path)
    master_sha_before = sha256_file(master)
    applicable = _applicability(spec_raw, spec_path)

    film_cmd = ["python", "-m", "verify.verify_film", master_rel,
                "--spec", spec_rel,
                "--extract-dir", f"{out_rel}/gate_frames"]
    if (out_dir / "ig.mp4").is_file():
        film_cmd += ["--ig-mp4", f"{out_rel}/ig.mp4"]
    if (out_dir / "frames_comp").is_dir():
        film_cmd += ["--frames-dir", f"{out_rel}/frames_comp"]

    motion_cmds = [["python", "-m", "verify.verify_motion", master_rel]]
    pixel_cmds = [[
        "python", "-m", "verify.verify_pixel_gate", master_rel,
        "--spec", spec_rel]]
    if (out_dir / "ig.mp4").is_file():
        motion_cmds.append(["python", "-m", "verify.verify_motion",
                            f"{out_rel}/ig.mp4"])
        pixel_cmds.append([
            "python", "-m", "verify.verify_pixel_gate",
            f"{out_rel}/ig.mp4", "--spec", spec_rel])

    plan: dict[str, dict[str, dict | list]] = {
        "spec_a": {"verify_spec": [[
            "python", "-m", "verify.verify_spec", spec_rel,
            "--script", "SCRIPT.md"]]},
        "truth_b1": {"verify_truth": [[
            "python", "-m", "verify.verify_truth", out_rel,
            "--spec", spec_rel]]},
        "visibility_b0": {"verify_visibility": [[
            "python", "-m", "verify.verify_visibility", out_rel,
            "--spec", spec_rel]]},
        "claims_a2": {
            "verify_claims": [[
                "python", "-m", "verify.verify_claims", spec_rel,
                f"{out_rel}/truth_summary.json"]]
            if applicable["verify_claims"] else
            _na("schema_version < 3: no A2 claims contract"),
            "verify_bh_shadow": [[
                "python", "-m", "verify.verify_bh_shadow",
                "--spec", spec_rel, "--out-dir", out_rel]]
            if applicable["verify_bh_shadow"] else
            _na("no black-hole actor, body, parent or ladder in spec"),
        },
        "hud_b2": {"verify_hud_bounds": [[
            "python", "-m", "verify.verify_hud_bounds",
            f"{out_rel}/screen_anchors.json", "--spec", spec_rel,
            "--truth", f"{out_rel}/truth_frames.npz"]]},
        "film_cd": {
            "verify_film": [film_cmd],
            "verify_motion": motion_cmds,
            "verify_pixel_gate": pixel_cmds,
        },
        "visual_craft": {
            "verify_visual_craft": [[
                "python", "-m", "verify.verify_visual_craft",
                "--out-dir", out_rel, "--spec", spec_rel,
                "--master", master_rel]],
            "verify_hook_and_loop": [
                ["python", "-m", "tools.hook_report", "--spec", spec_rel,
                 "--out-dir", out_rel],
                ["python", "-m", "verify.verify_hook_and_loop",
                 f"{out_rel}/hook_report.json"]]
            if applicable["verify_hook_and_loop"] else
            _na("legacy film: no hook or loop claim"),
        },
    }

    gates: dict[str, dict] = {}
    for gate_name, checks_plan in plan.items():
        checks = {}
        for check_name, entry in checks_plan.items():
            checks[check_name] = entry if isinstance(entry, dict) \
                else _check(entry, film_dir, repo_root)
        gates[gate_name] = {
            "passed": all(c["status"] in ("passed", "not_applicable")
                          for c in checks.values()),
            "checks": checks,
        }

    spec_sha_after = sha256_file(spec_path)
    master_sha_after = sha256_file(master)
    binding_stable = (spec_sha_before == spec_sha_after
                      and master_sha_before == master_sha_after
                      and master_sha_after is not None)
    record = {
        "schema": SCHEMA,
        "writer": WRITER,
        "slug": slug,
        "spec_sha256": spec_sha_after,
        "master_sha256": master_sha_after,
        "binding_stable_during_run": binding_stable,
        "passed": binding_stable
        and all(g["passed"] for g in gates.values()),
        "gates": gates,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "gate_results.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(out_dir / "gate_results.json")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("film_dir", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="variant out dir (default films/<slug>/out)")
    ap.add_argument("--spec", type=Path, default=None,
                    help="variant spec (default films/<slug>/spec.yaml)")
    args = ap.parse_args(argv)
    record = write_gate_results(args.film_dir, out_dir=args.out_dir,
                                spec_path=args.spec)
    for name, gate in record["gates"].items():
        print(f"{name}: {'PASS' if gate['passed'] else 'FAIL'}")
        for check_name, check in gate["checks"].items():
            if check["status"] == "failed":
                print(f"  {check_name} failed rc={check['returncode']}")
                for line in check["output_tail"]:
                    print(f"    {line}")
    print(f"gate_results passed: {record['passed']} "
          f"(spec {str(record['spec_sha256'])[:12]}, "
          f"master {str(record['master_sha256'])[:12]})")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
