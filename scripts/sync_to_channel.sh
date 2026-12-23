#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <slug> [--dry-run]" >&2
  exit 1
fi

SLUG="$1"
DRY_RUN="${2:-}"
FILM_DIR="films/${SLUG}"
GATE_MD="${FILM_DIR}/GATE.md"
OUT_DIR="${FILM_DIR}/out"
UPLOAD_PACK="${OUT_DIR}/upload_pack.json"
MASTER_MP4="${OUT_DIR}/master.mp4"
IG_MP4="${OUT_DIR}/ig.mp4"
DEST="${MUSE_SYNC_TARGET:-muse:~/channel-deliverables/${SLUG}/}"

if [ ! -f "${UPLOAD_PACK}" ]; then
  echo "ERROR: Missing upload pack ${UPLOAD_PACK}; refusing sync." >&2
  exit 1
fi

if [ ! -f "${MASTER_MP4}" ]; then
  echo "ERROR: Missing deliverable ${MASTER_MP4}; refusing sync." >&2
  exit 1
fi

# Gate on upload_pack.json directly (publish_approved == true) and verify
# SHA-256 digests recorded in upload_pack.json['artefacts'] for master.mp4
# (and ig.mp4 when present).
python3 - "${UPLOAD_PACK}" "${MASTER_MP4}" "${IG_MP4}" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

pack_path = Path(sys.argv[1])
master_path = Path(sys.argv[2])
ig_path = Path(sys.argv[3])
sha_re = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


try:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
except (OSError, ValueError) as exc:
    print(f"ERROR: Unparseable upload pack {pack_path}: {exc}; refusing sync.", file=sys.stderr)
    sys.exit(1)

if not isinstance(pack, dict):
    print(f"ERROR: Upload pack {pack_path} must be a JSON object; refusing sync.", file=sys.stderr)
    sys.exit(1)

if pack.get("publish_approved") is not True:
    blockers = pack.get("publish_blockers") or []
    detail = f" (blockers: {blockers})" if blockers else ""
    print(
        f"ERROR: {pack_path} has publish_approved={pack.get('publish_approved')!r}{detail}; refusing sync.",
        file=sys.stderr,
    )
    sys.exit(1)

artefacts = pack.get("artefacts")
if isinstance(artefacts, dict):
    for label, target in (("master.mp4", master_path), ("ig.mp4", ig_path)):
        if not target.is_file():
            continue
        rec = artefacts.get(label)
        if not isinstance(rec, dict):
            continue
        expected = rec.get("sha256")
        if expected is None:
            continue
        if not isinstance(expected, str) or not sha_re.match(expected):
            print(
                f"ERROR: {pack_path} records malformed SHA-256 for {label}: {expected!r}; refusing sync.",
                file=sys.stderr,
            )
            sys.exit(1)
        actual = sha256_file(target)
        if actual != expected:
            print(
                f"ERROR: {label} SHA-256 {actual} does not match {pack_path} record {expected}; refusing sync.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"{label} SHA-256 verified against {pack_path}")
PY

echo "Verified ${UPLOAD_PACK} (publish_approved=true) for ${SLUG}"

if [ -f "${OUT_DIR}/deliverables.sha256" ]; then
  (cd "${OUT_DIR}" && shasum -a 256 -c deliverables.sha256)
fi

RSYNC_FILES=("${MASTER_MP4}")
if [ -f "${IG_MP4}" ]; then
  RSYNC_FILES+=("${IG_MP4}")
fi
RSYNC_FILES+=("${UPLOAD_PACK}")
if [ -f "${GATE_MD}" ]; then
  RSYNC_FILES+=("${GATE_MD}")
fi

RSYNC_CMD=(rsync -avz "${RSYNC_FILES[@]}" "${DEST}")

if [ "${DRY_RUN}" = "--dry-run" ]; then
  echo "DRY RUN: ${RSYNC_CMD[*]}"
  exit 0
fi

"${RSYNC_CMD[@]}"
echo "Synced ${SLUG} to ${DEST}"
