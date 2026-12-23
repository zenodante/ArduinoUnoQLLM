#!/bin/sh
set -eu
if [ "$#" -ne 2 ] || [ ! -f src/kernels/neon/lfm3_kernels.cpp ]; then
    echo 'From the gpu repo root, run sh /path/to/run.sh tiles|chunks /path/to/LFM3-1.7B-QAD-Q4_0.gguf' >&2
    exit 2
fi
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/lfm3-ffn.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cp src/kernels/neon/lfm3_kernels.cpp "$tmp/"
case "$1" in
    tiles) (cd "$tmp" && patch -s -p0 < "$here/ffn-tiles.diff") ;;
    chunks) ;;
    *) exit 2 ;;
esac
"${CXX:-clang++}" -std=c++17 -O3 -Isrc -pthread -fno-fast-math -ffp-contract=off \
    "$here/$1.cpp" src/lfm3/model_view.cpp src/lfm3/text.cpp src/lfm3/session.cpp \
    src/lfm3/forward.cpp "$tmp/lfm3_kernels.cpp" -o "$tmp/bench"
"$tmp/bench" "$2"
