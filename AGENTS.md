# AGENTS.md

Single-header 128-bit SIMD wrapper for x86 (SSE4.1+) and AArch64 NEON, with a
scalar reference backend. C11 and C++17.

## Project

- `ccsimd.h` — the whole library: type typedefs, load/store, arithmetic,
  bitwise, min/max, saturating ops, shifts, compare/select, shuffle/movemask,
  lane access and runtime ISA probes.
- `test.c` — differential + boundary + guard-page tests and micro-benchmarks.
  `--no-bench` runs the correctness suite only.
- `premake5.lua` — build description: Release/Debug/Asan/Scalar ×
  x86/x86_64/ARM64.
- `README.md` / `README.zh-CN.md` — English and Simplified Chinese entry
  points.  They must stay structurally in sync; `API.md` is the single
  English API reference.
- `API.md` — types, operations and the semantic contract.
- `.github/workflows/ci-x86.yml`, `ci-x86_64.yml`, `ci-arm64.yml` — Windows,
  Linux, FreeBSD and cross-ARM coverage split by architecture; the x86_64
  workflow also produces x86_64/scalar lcov coverage and checks the
  bilingual README structure, the ARM64 workflow checks API consistency
  across backends.
- `tools/check_api.sh` — compares the public function and macro sets of the
  x86, NEON and scalar backends (needs GCC and the aarch64 cross compiler).
- `tools/check_docs.py` — checks that the two READMEs have matching headings,
  code blocks, tables, links and coverage values.
- `tools/check_coverage.py` — compares the README coverage baseline with the
  measured CI values and enforces the minimum thresholds.

## Commands

```sh
premake5 gmake                 # Linux / FreeBSD / MinGW / clang
premake5 vs2022                # Windows MSVC
premake5 --cc=mingw gmake      # Windows MinGW
premake5 --cc=clang gmake      # Windows / Linux clang

make -C build config=release_x86_64
make -C build config=scalar_x86_64
make -C build config=asan_x86_64

./bin/Release_x86_64/ccsimd-test
./bin/Scalar_x86_64/ccsimd-test

python3 tools/check_docs.py
python3 tools/check_coverage.py coverage.json README.md README.zh-CN.md
```

Windows: `msbuild build\ccsimd.sln /p:Configuration=Release /p:Platform=x64`.
The test binary exits non-zero on any failed check.

## Architecture

Three backends, selected at compile time by target macros:

- x86 — SSE4.1 (`__SSE4_1__`; MSVC needs `/arch:AVX`).
- ARM — AArch64 NEON (`__ARM_NEON__` with `__aarch64__` or `__ARM_ARCH >= 8`).
- scalar — portable reference; `CCSIMD_FORCE_SCALAR` forces it.

The public surface is `simd_`-prefixed `static inline` functions; the type
suffix encodes the element type (`simd_add_u8`, `simd_add_i32`, ...). Vector
types are typedefs over native intrinsics, so raw intrinsics remain usable.

## Conventions

- Add every operation to all three backends; scalar is the reference.
- x86 uses SSE4.1 only. MSVC has no `/arch:SSE4.1` — use `/arch:AVX`
  (it defines `__AVX__`, enabling the x86 backend).
- NEON is AArch64-only; ARMv7 falls back to scalar (`vqtbl1q_u8` is missing).
- No runtime dispatch inside the header. `simd_runtime_has_sse41()` and
  `simd_runtime_has_neon()` let callers choose between separately compiled
  SIMD and scalar translation units.
- Partial loads must never read past `p[n-1]`. Aligned and streaming stores
  require 16-byte alignment from the caller.
- `select` keys off the element sign bit (bit 7/15/31), not each byte.
  Integer arithmetic wraps; `adds`/`subs` saturate. `min`/`max` are
  integer-only (f32 NaN and signed-zero semantics differ across ISAs).
- Shift counts are compile-time constants below the element width.
- Macro lane access needs a constant lane on x86/NEON; use `_var` forms for
  runtime lanes.
- Any new operator needs differential + boundary tests in `test.c`, an
  ASan/UBSan run, and compile checks for x86, scalar and ARM64.

## Testing notes

- `-Wall -Wextra` must stay clean; the scalar fallback `#warning` is expected.
- Benchmarks are order-of-magnitude indicators, not end-to-end speed-ups;
  scalar builds may be auto-vectorized.
- CI must pass on Windows (MSVC/MinGW/clang), Ubuntu (x86_64/ARM64) and
  FreeBSD. macOS is intentionally out of scope.

## Documentation

- `README.md` and `README.zh-CN.md` must be updated together.  Heading
  levels, code blocks, tables, links and coverage values are checked by
  `tools/check_docs.py`; run it before committing.
- Keep the API reference in `API.md` only (English).  The Chinese README
  links to it instead of duplicating the operation list.
- The coverage baseline lives in the `<!-- coverage:start/end -->` block of
  both READMEs.  CI measures the x86_64 and scalar backends and runs
  `tools/check_coverage.py`; update both tables together when coverage
  changes.
- Compatibility and consistency tables must match the real CI matrix and
  the API consistency job.

## Commits

Conventional Commits, English only: `feat(simd): ...`, `build: ...`,
`ci: ...`, `docs: ...`, `chore: ...`.

## Notes
