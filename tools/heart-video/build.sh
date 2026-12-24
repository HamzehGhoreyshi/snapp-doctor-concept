#!/bin/bash
# Rebuilds public/hero.mp4: takes the brain out of brain.mp4 for half of the turn and puts a 3D heart in its place.
# Needs Blender and ffmpeg. When the heart shows and how it beats: timing.py. Its shape: heart_mesh.py.
set -euo pipefail
cd "$(dirname "$0")"
out=${OUT:-../../public/hero.mp4}
blender=/Applications/Blender.app/Contents/MacOS/Blender
py=$(ls /Applications/Blender.app/Contents/Resources/*/python/bin/python3.* | head -1) # has numpy, OpenVDB and OpenImageIO
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PYTHONDONTWRITEBYTECODE=1

"$py" heart_mesh.py "$tmp/heart.npz" & mesh=$!
"$py" head.py brain.mp4 "$tmp/head.npz"
wait $mesh
"$blender" -b --factory-startup --python-exit-code 1 -P heart_render.py -- "$tmp/heart.npz" "$tmp/head.npz" "$tmp/h_" 108 239 >/dev/null
"$py" palette.py brain.mp4 "$tmp"
"$py" comp.py brain.mp4 "$tmp/head.npz" "$tmp" "$out"
