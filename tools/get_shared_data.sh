#!/bin/bash
# A new worktree has no maps, textures or Python tools, because git ignores them.
# This takes them from another worktree of this project. On a Mac the copies share disk space, so they cost almost nothing.
#   bash tools/get_shared_data.sh /path/to/the/other/worktree
set -euo pipefail
from="${1:?give the path of a worktree that has the data}"
[ -d "$from/data" ] || { echo "no data folder in $from"; exit 1; }
for f in .venv data/de421.bsp data/de440s.bsp data/dem data/fonts data/horizons_pinned/peg-visitor.json data/hyg-repo \
         data/hyg_v44.csv.gz data/legacy data/local-only data/moons data/soundfonts data/starfield_hyg_8k.exr \
         data/starfield_hyg_8k.json data/stars_6d_cache.npz data/textures; do
  if [ -e "$f" ]; then continue; fi
  if [ ! -e "$from/$f" ]; then echo "missing in the other worktree: $f"; continue; fi
  mkdir -p "$(dirname "$f")"; cp -Rc "$from/$f" "$f"; echo "got $f"
done
git status --short | grep '^??' | grep -E ' (data|\.venv)' && { echo "Stop: git would commit these. Do not add them."; exit 1; } || true
