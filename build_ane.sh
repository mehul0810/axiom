#!/bin/sh
# Local build only. Do not import the converter into the inference process.
set -eu
umask 077
cd "$(dirname "$0")"
if test -e local/ane59 || test -L local/ane59; then
    echo "Existing local/ane59 preserved. Move it aside before rebuilding." >&2
    exit 1
fi
tmp=$(mktemp -d local/ane59.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
/usr/bin/clang -O2 -fobjc-arc -mmacosx-version-min=15.0 -framework Foundation -framework CoreML \
    src/axiom/runtime/ane.m -o "$tmp/score"
local/qwen-env/bin/python -IB evals/build_ane.py "$tmp"
# Publish only a complete, matching set.
mv "$tmp" local/ane59
trap - EXIT
