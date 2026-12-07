# AGENTS.md

Portable SIMD semantic layering for x86 and AArch64, written in C11 and
C++17.  `ccsimd.h` is the 128-bit layer (SSE4.1 / AArch64 NEON / scalar);
`ccsimd2.h` is the 256-bit layer (AVX2 / AArch64 NEON as two 128-bit halves,
no scalar fallback).

## Project

- `ccsimd.h` — 128-bit library: type typedefs, load/store, arithmetic,
  bitwise, min/max, saturating ops, shifts, compare/select, shuffle/movemask,
  lane access and runtime ISA probes.
- `ccsimd2.h` — 256-bit layer built on `ccsimd.h`: `simd256_*` functions,
  32-byte types, AVX2 native and AArch64 2×128.  No scalar fallback.
- `test.c` — 128-bit differential + boundary + guard-page tests and
  micro-benchmarks.  `--no-bench` runs correctness only.
- `test2.c` — 256-bit tests and benchmarks, intentionally independent from
  `test.c`.  In configurations without a 256-bit backend it builds a skip
  `main`; `ccsimd2.h` itself remains a hard `#error`.
- `premake5.lua` — build description: Release/Debug/Asan/Scalar ×
  x86/x86_64/ARM64.  `test2` gets AVX2 flags (`-mavx2` or MSVC
  `/arch:AVX2`) only for x86_64 Release/Debug/Asan.
- `README.md` / `README.zh-CN.md` — short entry points describing what the
  two headers are for, how to build and where the API references live.
  They must stay structurally in sync.
- `API.md` — 128-bit types, operations and the semantic contract.
- `API2.md` — 256-bit types, operations, semantic contract and performance
  classes.
- `docs/ccsimd2-design.md` — 256-bit design notes: support matrix, per-lane
  semantics, A/B/C performance classes, testing and CI plan.
- `docs/sve2-evaluation.md` — evaluation of SVE/SVE2 for the 256-bit
  operators: scalable-type constraints, candidate wins and weak spots.
- `.github/workflows/ci-x86.yml`, `ci-x86_64.yml`, `ci-arm64.yml` — Windows,
  Linux, FreeBSD and cross-ARM coverage split by architecture; the x86_64
  workflow builds gcc/clang × Release/Debug/Scalar, produces x86_64/scalar
  lcov coverage and runs the bilingual README and API-doc checks; the ARM64
  workflow covers baseline, DotProd+I8MM, SVE, `SIMD256_NO_SVE` and a native
  ARM64 ASan/UBSan job, and checks 128-bit/256-bit API consistency.
- `.github/actions/install-premake`, `.github/actions/windows-msvc` —
  reusable composite actions for installing the pinned premake5 binary and
  building/testing the MSVC x86/x64/ARM64 configurations.
- `tools/check_api.sh` — compares the public function and macro sets of the
  128-bit x86, NEON and scalar backends (needs GCC and the aarch64 cross
  compiler).
- `tools/check_api2.sh` — compares the 256-bit AVX2 and NEON2 `simd256_`
  function and macro sets; scalar is not part of 256-bit.
- `tools/check_docs.py` — checks that the two READMEs have matching headings,
  code blocks, tables, links and coverage values, and that relative link
  targets exist.
- `tools/check_api_docs.py` — expands the documented `{...}` notation and
  verifies that API.md/API2.md names exist in the preprocessed headers.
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
./bin/Release_x86_64/ccsimd-test2
./bin/Release_x86_64/ccsimd-test2 --no-bench
./bin/Scalar_x86_64/ccsimd-test

sh tools/check_api2.sh
python3 tools/check_docs.py
python3 tools/check_api_docs.py
python3 tools/check_coverage.py coverage.json README.md README.zh-CN.md
```

Windows: `msbuild build\ccsimd.sln /p:Configuration=Release /p:Platform=x64`.
The test binaries exit non-zero on any failed check.  `ccsimd-test2` prints
`SKIP` and returns 0 when built without a 256-bit backend (scalar/x86).

## Architecture

128-bit layer, selected at compile time by target macros:

- x86 — SSE4.1 (`__SSE4_1__`; MSVC needs `/arch:AVX`).
- ARM — AArch64 NEON (`__ARM_NEON__` with `__aarch64__` or `__ARM_ARCH >= 8`).
- scalar — portable reference; `CCSIMD_FORCE_SCALAR` forces it.

256-bit layer (`ccsimd2.h`):

- x86_64 — AVX2 (`__AVX2__`, `-mavx2`, MSVC `/arch:AVX2`), native `__m256i`.
- AArch64 — NEON2: two 128-bit halves (`lo` / `hi`), no native 256-bit
  registers.
- scalar / x86 without AVX2 / ARMv7 — `#error`; there is no scalar 256-bit
  path.

The public surface is `simd_`-prefixed `static inline` functions for 128-bit
and `simd256_`-prefixed functions for 256-bit.  The type suffix encodes the
element type (`simd_add_u8`, `simd256_add_u8`, ...).  Vector types are
typedefs over native intrinsics, so raw intrinsics remain usable.

## Conventions

128-bit:

- Add every operation to all three backends; scalar is the reference.
- x86 uses SSE4.1 only. MSVC has no `/arch:SSE4.1` — use `/arch:AVX`
  (it defines `__AVX__`, enabling the x86 backend).
- NEON is AArch64-only; ARMv7 falls back to scalar (`vqtbl1q_u8` is missing).
- Partial loads must never read past `p[n-1]`. Aligned and streaming stores
  require 16-byte alignment from the caller.
- `select` keys off the element sign bit (bit 7/15/31), not each byte.
  Integer arithmetic wraps; `adds`/`subs` saturate. `min`/`max` are
  integer-only (f32 NaN and signed-zero semantics differ across ISAs).
- Shift counts are compile-time constants below the element width.
- Macro lane access needs a constant lane on x86/NEON; use `_var` forms for
  runtime lanes.

256-bit:

- Add every operation to both AVX2 and AArch64 NEON2; there is no scalar
  reference backend.  Run `tools/check_api2.sh`.
- Use `simd256_` function prefixes, `simd256_v*` types and `SIMD256_`
  constants.  Do not redefine `SIMD_LANES_*` or reuse `simd_` names.
- `shuffle_u8`, `unpack*`, `packus_i16`, `maddubs_u8`, `madd_i16` and
  `sad_u8` are per-128-lane, matching AVX2.  Do not describe them as 32-byte
  global operations.
- Partial loads/stores use element counts and must not read/write past
  `p[n-1]`; the half split is 16/16 (u8), 8/8 (u16), 4/4 (i32/f32).
- Aligned and streaming stores require 32-byte alignment.  x86 AVX2 faults
  on misalignment; NEON2 does not check, but the contract is identical.
  NEON2 streaming stores degrade to regular stores.
- `sad_u8` returns `simd256_v64u_4`; `hsum_f32`/`hsum_f64` are defined as
  `hsum128(lo) + hsum128(hi)`; shifts take a runtime count below the element
  width.
- Keep the performance classes in `API2.md` up to date: A (core), B
  (select/shuffle/unpack/packus, `sad_u8` with DotProd, `maddubs_u8` with
  I8MM) and C (baseline NEON2 `sad_u8`/`maddubs_u8`, `movemask_u8`).
- NEON2 has two optional compile-time fast paths: `__ARM_FEATURE_DOTPROD`
  uses `vdotq_u32` for `sad_u8`; `__ARM_FEATURE_MATMUL_INT8` (I8MM) uses
  `vusdotq_s32` for `maddubs_u8`.  Keep the baseline fallback and exercise
  both with `-march=armv8.2-a+dotprod+i8mm` plus qemu `-cpu max`.
- NEON2 also has an optional SVE fast path for partial load/store and
  streaming store: enabled by `__ARM_FEATURE_SVE` (opt out with
  `SIMD256_NO_SVE`), used only when `svcntb() >= 32`, and falling back to
  NEON2 on VL=128.  Keep the public `struct{lo,hi}` types and ABI; exercise
  it with `-march=armv8.5-a+sve2` and qemu `sve-max-vq=2` plus
  `sve-max-vq=1`.
- Private helpers use the `simd256_priv_` prefix and are excluded from
  `tools/check_api2.sh`; they are not part of the public API surface.
- Any new 256-bit operator needs differential tests in `test2.c`, an
  ASan/UBSan run, and compile checks for x86_64 AVX2 and AArch64 NEON.

## Testing notes

- `-Wall -Wextra` must stay clean; the scalar fallback `#warning` is expected.
- `test.c` covers 128-bit; `test2.c` covers 256-bit.  `test2.c` is
  independent and may copy small helpers rather than sharing a test header.
- `test2.c` builds a skip `main` in unsupported configurations; this is a
  build-matrix convenience, not a scalar 256-bit fallback.  `ccsimd2.h`
  itself still errors.
- Benchmarks are order-of-magnitude indicators, not end-to-end speed-ups;
  scalar builds may be auto-vectorized, and qemu ARM64 timings are not a
  performance gate.  Measure NEON2 on real AArch64 hardware.
- The ARM64 CI builds the baseline, `-march=armv8.2-a+dotprod+i8mm` and
  `-march=armv8.5-a+sve2`, plus a `-DSIMD256_NO_SVE` opt-out build.  The
  optimized run asserts the `NEON2: dotprod path enabled` /
  `NEON2: i8mm path enabled` lines, and the SVE runs assert the VL=256/128
  output.
- A native `ubuntu-24.04-arm` job runs `test` and `test2` under ASan+UBSan;
  the x86_64 sanitizer job remains the AVX2 counterpart.
- `ci-x86` covers gcc and clang 32-bit builds and asserts the `test2` skip
  output.  `ci-x86_64` covers Release/Debug/Scalar for gcc/clang and uses
  `-Werror` (scalar adds `-Wno-error=cpp` for the expected fallback warning).
- CI must pass on Windows (MSVC/MinGW/clang), Ubuntu (x86_64/ARM64) and
  FreeBSD. macOS is intentionally out of scope.

## Documentation

- `README.md` and `README.zh-CN.md` must be updated together.  Heading
  levels, code blocks, tables, links, coverage values and relative link
  targets are checked by `tools/check_docs.py`; run it before committing.
- Keep the 128-bit API reference in `API.md` and the 256-bit reference in
  `API2.md`, both English.  The Chinese README links to them instead of
  duplicating operation lists.  Run `tools/check_api_docs.py` when adding or
  renaming an operation so the references cannot drift from the headers.
- Design rationale for the 256-bit layer lives in
  `docs/ccsimd2-design.md`; update it when the support matrix or semantics
  change.
- The coverage baseline lives in the `<!-- coverage:start/end -->` block of
  both READMEs.  CI measures the x86_64 and scalar 128-bit backends and runs
  `tools/check_coverage.py`; update both tables together when coverage
  changes.  256-bit coverage is not part of that baseline yet.
- Compatibility and consistency tables must match the real CI matrix and the
  API consistency jobs.

## Commits

Conventional Commits, English only: `feat(simd): ...`, `feat(simd2): ...`,
`test(simd2): ...`, `build: ...`, `ci: ...`, `docs: ...`, `chore: ...`.

## Notes
