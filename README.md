# ccsimd — portable SIMD semantic layer (128-bit + 256-bit)

[English](README.md) | [简体中文](README.zh-CN.md)

[![x86](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml)
[![x86_64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml)
[![ARM64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml)

`ccsimd.h` is the 128-bit layer: one C11 header, x86 SSE4.1, AArch64 NEON and
a portable scalar reference.  `ccsimd2.h` is the 256-bit layer: x86 AVX2 and
AArch64 NEON as two 128-bit halves.  There is no scalar fallback for 256-bit.

## Headers

| Header | Width | Backends |
|---|---|---|
| `ccsimd.h` | 128-bit | x86 SSE4.1, AArch64 NEON, scalar |
| `ccsimd2.h` | 256-bit | x86 AVX2, AArch64 NEON (2×128) |

Including `ccsimd2.h` without AVX2 or AArch64 NEON is a compile error by
design.  Use `ccsimd.h` when a portable 128-bit fallback is required.
AArch64 builds can opt into DotProd/I8MM fast paths for `sad_u8` and
`maddubs_u8` with `-march=armv8.2-a+dotprod+i8mm`; see [API2.md](API2.md).

## Quick start

```c
#include "ccsimd.h"

simd_v8u_16 a = simd_load_u8(input);
simd_v8u_16 b = simd_set1_u8(1);
simd_store_u8(output, simd_adds_u8(a, b));
```

```c
#include "ccsimd2.h"

simd256_v8u_32 a = simd256_load_u8(input);
simd256_v8u_32 b = simd256_set1_u8(1);
simd256_store_u8(output, simd256_adds_u8(a, b));
```

```sh
cc -std=c11 -O2 -msse4.1 your_128bit_file.c
cc -std=c11 -O2 -mavx2  your_256bit_file.c
```

## Build and test

```sh
premake5 gmake                  # Linux / FreeBSD / MinGW / clang
premake5 vs2022                 # Windows MSVC

make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test   --no-bench
./bin/Release_x86_64/ccsimd-test2  --no-bench
```

`ccsimd-test` runs the 128-bit correctness suite; `ccsimd-test2` runs the
256-bit suite.  `--no-bench` skips the micro-benchmarks.  Configuration names
are `<config>_<platform>` (`Release`, `Debug`, `Asan`, `Scalar` × `x86`,
`x86_64`, `ARM64`); on Windows use `msbuild build\ccsimd.sln
/p:Configuration=Release /p:Platform=x64`.

## Compatibility

| Dimension | Verified |
|---|---|
| Architectures | x86, x86_64, ARM64 |
| Operating systems | Linux, Windows, FreeBSD |
| Compilers | GCC, Clang, MSVC, clang-cl, MinGW GCC/Clang |
| Language level | C11 header, C++17 include check |
| 128-bit backends | x86 SSE4.1, AArch64 NEON, scalar |
| 256-bit backends | x86_64 AVX2, AArch64 NEON (2×128) |

## Limitations

* `ccsimd.h` is fixed 128-bit; `ccsimd2.h` is 256-bit and requires AVX2 or
  AArch64 NEON.
* `ccsimd2.h` has no scalar fallback.
* No runtime dispatch inside the headers.  Use two translation units and
  `simd_runtime_has_*` / `simd256_runtime_has_*` to choose an entry point.
* MSVC x64 needs `/arch:AVX` for the 128-bit layer and `/arch:AVX2` for the
  256-bit layer.
* ARMv7 runs the 128-bit scalar fallback and cannot use `ccsimd2.h`.
* NEON2 is two 128-bit halves; `maddubs_u8`, `sad_u8` and `movemask_u8` are
  slow paths (see [API2.md](API2.md)).

## Coverage

<!-- coverage:start -->
| Backend | Lines | Functions |
|---|---:|---:|
| x86_64 | 100.0% | 100.0% |
| scalar | 100.0% | 100.0% |
<!-- coverage:end -->

## Documentation

* [API.md](API.md) — 128-bit types, operators and contracts.
* [API2.md](API2.md) — 256-bit types, operators, contracts and performance classes.
* [docs/ccsimd2-design.md](docs/ccsimd2-design.md) — 256-bit design notes.
* [AGENTS.md](AGENTS.md) — repository layout and contributor rules.
* [LICENSE](LICENSE) — BSD 3-Clause.

## License

BSD 3-Clause — see [LICENSE](LICENSE).
