#!/bin/sh
# Run from the repo root. Use a fresh private output stem for each arm.
set -euC
umask 077
stem=${1:?Usage: sh evals/runtime_sample.sh OUTPUT_STEM ENGINE [OPTIONS]}
shift
for suffix in swap json log; do
    test ! -e "$stem.$suffix" || exit 1
done
(
    while true; do
        date +%s
        sysctl -n vm.swapusage
        /usr/sbin/ioreg -r -c IOAccelerator -d 1 | grep PerformanceStatistics |
            grep -oE '"Device Utilization %"=[0-9]+' || true
        sleep 1
    done
) >"$stem.swap" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
local/qwen-env/bin/python -IB evals/open_public.py "$@" --expanded >"$stem.json" 2>"$stem.log"
