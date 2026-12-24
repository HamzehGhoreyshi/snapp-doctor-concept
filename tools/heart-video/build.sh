#!/bin/bash
# Rebuilds public/hero.mp4 from brain.mp4: the view goes from the brain in the glass head down to a heart beating in the
# chest, and back. Needs Blender and ffmpeg, takes about ten minutes. Timing and framing are in scene.py.
# WORK=folder keeps the in-between files there; after a change in glass.py or in the framing, only the last step is needed.
set -euo pipefail
cd "$(dirname "$0")"
out=${OUT:-../../public/hero.mp4}
blender=/Applications/Blender.app/Contents/MacOS/Blender
py=$(ls /Applications/Blender.app/Contents/Resources/*/python/bin/python3.* | head -1) # has numpy, OpenVDB and OpenImageIO
if [ -z "${WORK:-}" ]; then WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT; fi
mkdir -p "$WORK"
export PYTHONDONTWRITEBYTECODE=1

together() { for pid in "$@"; do wait "$pid"; done; }

"$py" heart_mesh.py "$WORK/heart.npz" & a=$!
"$py" body_mesh.py "$WORK/body.npz" & b=$!
"$py" -W ignore matte.py brain.mp4 "$WORK" & c=$!
together $a $b $c
pids=()
for i in 0 1 2; do
  "$blender" -b --factory-startup --python-exit-code 1 -t 3 -P render.py -- "$WORK" $i 3 >"$WORK/render$i.log" & pids+=($!)
done
together "${pids[@]}"
"$py" palette.py "$WORK"
"$py" glass.py "$WORK" "$out"
