#!/bin/sh
# Optional local extension for the pinned Apple Silicon MLX environment.
set -eu
umask 077
cd "$(dirname "$0")"
py=local/qwen-env/bin/python
nb=$PWD/local/metal-build/nanobind
test -f "$nb/src/nb_combined.cpp" && test -d local/metal-build/nanobind-3.1.0.dist-info || {
    echo "Install nanobind 3.1.0 in local/metal-build as documented in evals/RUNTIME55.md" >&2
    exit 1
}
mlx=$("$py" -IB -c 'from importlib.metadata import version,distribution
import platform
if platform.machine() != "arm64" or version("mlx") != "0.33.0":
    raise SystemExit("Expected arm64 MLX 0.33.0")
print(distribution("mlx").locate_file("mlx").resolve())')
pyinc=$("$py" -IB -c "import sysconfig; print(sysconfig.get_path('include'))")
mkdir -p local/metal
tmp=$(mktemp -d local/metal/build.XXXXXX)
trap 'rm -f "$tmp/_axiom_gather.so"; rmdir "$tmp"' EXIT
clang++ -std=c++20 -O3 -DNDEBUG -DNB_DOMAIN=mlx -fvisibility=hidden -fPIC \
    -I"$mlx/include" -I"$mlx/include/metal_cpp" -I"$pyinc" \
    -I"$nb/include" -I"$nb/ext/robin_map/include" \
    -bundle -undefined dynamic_lookup -framework Metal -framework Foundation \
    -L"$mlx/lib" -Wl,-rpath,"$mlx/lib" -lmlx "$nb/src/nb_combined.cpp" \
    src/axiom/runtime/metal/gather.cpp src/axiom/runtime/metal/power.mm -o "$tmp/_axiom_gather.so"
mv "$tmp/_axiom_gather.so" local/metal/
