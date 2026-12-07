# ccsimd — portable 128-bit SIMD semantic layer

[English](README.md) | [简体中文](README.zh-CN.md)

[![x86](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml)
[![x86_64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml)
[![ARM64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml)

A single-header C11 SIMD wrapper: one source, three backends.

| Backend | Requires |
|---|---|
| x86 | SSE4.1+ (`-msse4.1`, or MSVC `/arch/AVX` or newer) |
| ARM | AArch64 NEON (baseline on ARM64; ARMv7 falls back to scalar) |
| scalar | portable reference, used for differential testing |

The backend is selected at compile time from the target macros the compiler
already defines; there is no runtime dispatch inside the library. Define
`CCSIMD_FORCE_SCALAR` before including the header to force the portable path.

For one binary that also runs on machines without SSE4.1, compile two
translation units (one with `-msse4.1`, one with `CCSIMD_FORCE_SCALAR`) and
use `simd_runtime_has_sse41()` / `simd_runtime_has_neon()` to pick the entry
points at start-up.

## Quick start

```c
#include "ccsimd.h"

simd_v8u_16 a = simd_load_u8(input);
simd_v8u_16 b = simd_set1_u8(1);
simd_store_u8(output, simd_adds_u8(a, b));
```

```sh
cc -std=c11 -O2 -msse4.1 your_file.c
```

## Build and test

Requirements: `premake5` (5.0.0-beta2 or newer) and a C11 compiler.

```sh
premake5 gmake                  # Linux / FreeBSD / MinGW / clang
premake5 vs2022                 # Windows MSVC

make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test
```

Configuration names are `<config>_<platform>` (`Release`, `Debug`, `Asan`,
`Scalar` × `x86`, `x86_64`, `ARM64`). On Windows the platforms are `Win32`,
`x64` and `ARM64`; build with `msbuild build\ccsimd.sln /p:Configuration=Release
/p:Platform=x64`.

The test binary runs differential correctness tests against scalar reference
implementations, boundary and guard-page tests, then prints a micro-benchmark
table. Pass `--no-bench` to run the correctness suite only.

## CI

| Workflow | Jobs |
|---|---|
| `ci-x86.yml` | Linux x86, MSVC Win32 |
| `ci-x86_64.yml` | Linux gcc/clang, ASan+UBSan, lcov coverage, MSVC x64 + clang-cl, MinGW gcc/clang, FreeBSD, C++17, docs |
| `ci-arm64.yml` | Linux cross gcc + qemu, MSVC ARM64 (compile only), API consistency |

## Compatibility

| Dimension | Verified |
|---|---|
| Architectures | x86, x86_64, ARM64 |
| Operating systems | Linux, Windows, FreeBSD |
| Compilers | GCC, Clang, MSVC, clang-cl, MinGW GCC/Clang |
| Language level | C11 header, C++17 include check |
| Configurations | Release, Debug, ASan+UBSan, Scalar |

## Consistency

* The public function and macro sets are compared across the x86, NEON and
  scalar backends; any mismatch fails CI.
* Every operator is tested differentially against the scalar reference, with
  boundary, guard-page and ASan/UBSan coverage.
* Linux release, ARM64 cross and C++17 builds are compiled with
  `-Werror -pedantic`.
* 32-bit x86 uses `-mfpmath=sse` so float results match the 64-bit builds.
* `select` masks, saturating arithmetic and partial-load bounds have the same
  contract on every backend (see [API.md](API.md#semantics-and-contracts)).

## Coverage

Measured by the `coverage` job on the `debug_x86_64` build with gcov/lcov,
running the correctness suite only (`--no-bench`). NEON is exercised by the
ARM64 differential tests and is not counted here.

<!-- coverage:start -->
| Backend | Lines | Functions |
|---|---:|---:|
| x86_64 | 100.0% | 100.0% |
| scalar | 100.0% | 100.0% |
<!-- coverage:end -->

CI fails if the measured values diverge from this table or fall below the
configured thresholds.

## Performance

Run the Release and Scalar binaries to compare the tables:

```sh
premake5 gmake
make -C build config=release_x86_64 && ./bin/Release_x86_64/ccsimd-test
make -C build config=scalar_x86_64  && ./bin/Scalar_x86_64/ccsimd-test
```

The numbers are order-of-magnitude indicators: there is no CPU pinning or
frequency control, and a scalar build may be auto-vectorized. Measure your own
hot loop before drawing conclusions.

## Limitations

* Fixed 128-bit width; no AVX2/AVX-512 or SVE paths.
* No runtime dispatch inside the header (see the two-TU pattern above).
* MSVC x64 targets SSE2 by default; use `/arch:AVX` or newer for the x86
  backend.
* ARMv7 NEON lacks `vqtbl1q_u8`, so 32-bit ARM uses the scalar path.

## Documentation

* [API.md](API.md) — types, operations and semantic contract.
* [AGENTS.md](AGENTS.md) — repository layout and contributor rules.
* [LICENSE](LICENSE) — BSD 3-Clause.

## License

BSD 3-Clause — see [LICENSE](LICENSE).
