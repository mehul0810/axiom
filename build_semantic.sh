#!/bin/sh
# Optional, offline English sentence embedding helper. Requires the macOS SDK.
set -eu
umask 077
cd "$(dirname "$0")"
mkdir -p local/semantic
tmp=$(mktemp -d local/semantic/build.XXXXXX)
trap 'rm -f "$tmp/embed"; rmdir "$tmp"' EXIT
/usr/bin/clang -O2 -fobjc-arc -framework Foundation -framework NaturalLanguage \
    src/axiom/runtime/embed.m -o "$tmp/embed"
mv "$tmp/embed" local/semantic/
