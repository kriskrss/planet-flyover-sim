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
MASTER_MP4="${OUT_DIR}/master.mp4"
IG_MP4="${OUT_DIR}/ig.mp4"
DEST="${MUSE_SYNC_TARGET:-muse:~/channel-deliverables/${SLUG}/}"

if [ ! -f "${GATE_MD}" ]; then
  echo "ERROR: Missing gate record ${GATE_MD}" >&2
  exit 1
fi

# Structured GATE.md verdict parsing (Fix 15). The old whole-file grep for
# FAIL/FAILED/BLOCKED false-rejected passing films whose prose mentions a
# failed draft ("An initial build ... failed the eye check; rebuilt and
# verified PASS"). Only structured verdicts count now:
#   1. the "Overall Verdict" line,
#   2. verdict cells of gate-table rows (first cell names a Gate),
#   3. standalone section verdict lines ("PASS. ..." / "FAIL. ...").
# Any FAIL-family structured verdict refuses the sync; at least one
# PASS-family structured verdict is required.
verdict_fail=0
verdict_pass=0
classify_verdict_text() {
  local kw
  kw="$(printf '%s' "$1" | grep -oiE '\b(FAIL|FAILED|BLOCKED|PASS)\b' | head -1 | tr '[:lower:]' '[:upper:]' || true)"
  case "${kw}" in
    FAIL|FAILED|BLOCKED) verdict_fail=1 ;;
    PASS) verdict_pass=1 ;;
  esac
}

overall_line="$(grep -i "overall verdict" "${GATE_MD}" | head -1 || true)"
if [ -n "${overall_line}" ]; then
  classify_verdict_text "${overall_line}"
fi

while IFS= read -r cell; do
  classify_verdict_text "${cell}"
done < <(awk -F'|' '/^\|/ { c1 = $2; gsub(/[*` ]/, "", c1); if (c1 ~ /Gate/) print $4 }' "${GATE_MD}")

while IFS= read -r line; do
  classify_verdict_text "${line}"
done < <(grep -E '^\*{0,2}(PASS|FAIL|FAILED|BLOCKED)(\*{0,2})(\.| WITH NOTES|:)' "${GATE_MD}" || true)

if [ "${verdict_fail}" -eq 1 ]; then
  echo "ERROR: ${GATE_MD} records a FAIL/BLOCKED gate verdict; refusing sync." >&2
  exit 1
fi
if [ "${verdict_pass}" -eq 0 ]; then
  echo "ERROR: ${GATE_MD} has no structured PASS verdict (Overall line, gate table, or section verdict); refusing sync." >&2
  exit 1
fi

if [ ! -f "${MASTER_MP4}" ]; then
  echo "ERROR: Missing deliverable ${MASTER_MP4}" >&2
  exit 1
fi

echo "Verified GATE.md for ${SLUG}"
if [ -f "${OUT_DIR}/deliverables.sha256" ]; then
  (cd "${OUT_DIR}" && shasum -a 256 -c deliverables.sha256)
else
  # Verify deliverables against the SHA-256 digests recorded in GATE.md
  # ("Master SHA-256: ..." / "IG SHA-256: ..." in Finished Deliverables).
  gate_master_sha="$(grep -oiE 'master sha-256: *[0-9a-f]{64}' "${GATE_MD}" | grep -oE '[0-9a-f]{64}' | head -1 || true)"
  actual_master_sha="$(shasum -a 256 "${MASTER_MP4}" | awk '{print $1}')"
  if [ -n "${gate_master_sha}" ]; then
    if [ "${gate_master_sha}" != "${actual_master_sha}" ]; then
      echo "ERROR: master.mp4 SHA-256 ${actual_master_sha} does not match GATE.md record ${gate_master_sha}; refusing sync." >&2
      exit 1
    fi
    echo "master.mp4 SHA-256 verified against GATE.md"
  else
    echo "WARNING: GATE.md records no Master SHA-256; computed ${actual_master_sha}" >&2
  fi
  if [ -f "${IG_MP4}" ]; then
    gate_ig_sha="$(grep -oiE 'ig sha-256: *[0-9a-f]{64}' "${GATE_MD}" | grep -oE '[0-9a-f]{64}' | head -1 || true)"
    actual_ig_sha="$(shasum -a 256 "${IG_MP4}" | awk '{print $1}')"
    if [ -n "${gate_ig_sha}" ]; then
      if [ "${gate_ig_sha}" != "${actual_ig_sha}" ]; then
        echo "ERROR: ig.mp4 SHA-256 ${actual_ig_sha} does not match GATE.md record ${gate_ig_sha}; refusing sync." >&2
        exit 1
      fi
      echo "ig.mp4 SHA-256 verified against GATE.md"
    else
      echo "WARNING: GATE.md records no IG SHA-256; computed ${actual_ig_sha}" >&2
    fi
  fi
fi

RSYNC_CMD=(rsync -avz "${MASTER_MP4}" "${GATE_MD}" "${DEST}")
if [ -f "${IG_MP4}" ]; then
  RSYNC_CMD=(rsync -avz "${MASTER_MP4}" "${IG_MP4}" "${GATE_MD}" "${DEST}")
fi

if [ "${DRY_RUN}" = "--dry-run" ]; then
  echo "DRY RUN: ${RSYNC_CMD[*]}"
  exit 0
fi

"${RSYNC_CMD[@]}"
echo "Synced ${SLUG} to ${DEST}"
