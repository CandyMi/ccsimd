#!/bin/sh
# Verify that the x86, NEON and scalar backends expose the same public
# functions and function-like macros.  Run from the repository root.
set -eu

CC=${CC:-cc}
CROSS_CC=${CROSS_CC:-aarch64-linux-gnu-gcc}
tmp=${TMPDIR:-/tmp}/ccsimd-api-$$
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT

printf '#include "ccsimd.h"\n' > "$tmp/api.c"

compiler_is_clang() {
    $1 --version 2>/dev/null | grep -qi clang
}

build_obj() {
    cc=$1; flags=$2; out=$3
    # GCC emits out-of-line copies of unused static inline functions.
    # Clang ignores the flag (we detect the empty result below).
    if compiler_is_clang "$cc"; then
        keep="-fkeep-inline-functions -Wno-ignored-optimization-argument"
    else
        keep="-fkeep-inline-functions"
    fi
    # shellcheck disable=SC2086
    $cc -std=c11 -O0 $keep $flags -I. -c "$tmp/api.c" -o "$tmp/$out.o"
}

funcs() {
    nm -a "$1" | awk '$2 ~ /^[tT]$/ {print $3}' | sed 's/^_//' |
        grep '^simd_' | grep -v '^simd_priv_' | grep -v '_impl$' | LC_ALL=C sort -u
}

macros() {
    cc=$1; flags=$2
    # shellcheck disable=SC2086
    $cc -dM -E $flags -I. "$tmp/api.c" | awk '$1 == "#define" {print $2}' |
        grep '^simd_' | grep -v '^simd_priv_' | LC_ALL=C sort -u
}

build_obj "$CC" "-msse4.1" x86
build_obj "$CC" "-DCCSIMD_FORCE_SCALAR" scalar
funcs "$tmp/x86.o" > "$tmp/x86.funcs"
funcs "$tmp/scalar.o" > "$tmp/scalar.funcs"
macros "$CC" "-msse4.1" > "$tmp/x86.macros"
macros "$CC" "-DCCSIMD_FORCE_SCALAR" > "$tmp/scalar.macros"

have_neon=0
if command -v "$CROSS_CC" >/dev/null 2>&1; then
    build_obj "$CROSS_CC" "" neon
    funcs "$tmp/neon.o" > "$tmp/neon.funcs"
    macros "$CROSS_CC" "" > "$tmp/neon.macros"
    have_neon=1
fi

fail=0
compare() {
    label=$1; a=$2; b=$3
    if ! diff -u "$a" "$b" > "$tmp/diff.txt"; then
        echo "API mismatch: $label" >&2
        cat "$tmp/diff.txt" >&2
        fail=1
    fi
}

skip_funcs=0
if [ ! -s "$tmp/x86.funcs" ]; then
    if compiler_is_clang "$CC"; then
        echo "note: clang does not emit unused static inline functions;" >&2
        echo "      skipping the function comparison (CI runs this with gcc)" >&2
        skip_funcs=1
    else
        echo "error: $CC emitted no simd_ function symbols" >&2
        exit 1
    fi
fi

if [ "$skip_funcs" -eq 0 ]; then
    compare "x86 vs scalar functions" "$tmp/x86.funcs" "$tmp/scalar.funcs"
    [ "$have_neon" -eq 1 ] && compare "x86 vs NEON functions" "$tmp/x86.funcs" "$tmp/neon.funcs"
fi
compare "x86 vs scalar macros"    "$tmp/x86.macros" "$tmp/scalar.macros"
if [ "$have_neon" -eq 1 ]; then
    compare "x86 vs NEON macros"    "$tmp/x86.macros" "$tmp/neon.macros"
else
    echo "note: $CROSS_CC not found, skipping the ARM64 comparison" >&2
fi

[ "$fail" -eq 0 ] || exit 1
echo "API sets match: $(wc -l < "$tmp/x86.funcs") functions, $(wc -l < "$tmp/x86.macros") macros"
