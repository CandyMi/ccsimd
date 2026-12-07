# ccsimd — 可移植的 SIMD 语义层（128 位 + 256 位）

[简体中文](README.zh-CN.md) | [English](README.md)

[![x86](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml)
[![x86_64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml)
[![ARM64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml)

`ccsimd.h` 是 128 位层：一个 C11 头文件，支持 x86 SSE4.1、AArch64 NEON 和
可移植 scalar 参考实现。`ccsimd2.h` 是 256 位层：x86 AVX2 和 AArch64 NEON
（两个 128 位半向量）。256 位层没有 scalar 回退。

## 头文件

| 头文件 | 宽度 | 后端 |
|---|---|---|
| `ccsimd.h` | 128 位 | x86 SSE4.1、AArch64 NEON、scalar |
| `ccsimd2.h` | 256 位 | x86 AVX2、AArch64 NEON（2×128） |

在没有 AVX2 或 AArch64 NEON 时包含 `ccsimd2.h` 会按设计直接编译报错。
需要可移植的 128 位回退时请使用 `ccsimd.h`。AArch64 构建可以通过
`-march=armv8.2-a+dotprod+i8mm` 为 `sad_u8` 和 `maddubs_u8` 启用
DotProd/I8MM 快速路径；详见 [API2.md](API2.md)。

## 快速开始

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

## 构建与测试

```sh
premake5 gmake                  # Linux / FreeBSD / MinGW / clang
premake5 vs2022                 # Windows MSVC

make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test   --no-bench
./bin/Release_x86_64/ccsimd-test2  --no-bench
```

`ccsimd-test` 运行 128 位正确性测试；`ccsimd-test2` 运行 256 位测试。
`--no-bench` 跳过微基准。配置名为 `<config>_<platform>`（`Release`、
`Debug`、`Asan`、`Scalar` × `x86`、`x86_64`、`ARM64`）；Windows 上使用
`msbuild build\ccsimd.sln /p:Configuration=Release /p:Platform=x64`。

## 兼容性

| 维度 | 已验证 |
|---|---|
| 架构 | x86、x86_64、ARM64 |
| 操作系统 | Linux、Windows、FreeBSD |
| 编译器 | GCC、Clang、MSVC、clang-cl、MinGW GCC/Clang |
| 语言标准 | C11 头文件、C++17 包含检查 |
| 128 位后端 | x86 SSE4.1、AArch64 NEON、scalar |
| 256 位后端 | x86_64 AVX2、AArch64 NEON（2×128） |

## 限制

* `ccsimd.h` 固定 128 位；`ccsimd2.h` 是 256 位，需要 AVX2 或 AArch64 NEON。
* `ccsimd2.h` 没有 scalar 回退。
* 头文件内部没有运行时派发。需要双翻译单元，并用
  `simd_runtime_has_*` / `simd256_runtime_has_*` 选择入口。
* MSVC x64 的 128 位层需要 `/arch:AVX`，256 位层需要 `/arch:AVX2`。
* ARMv7 使用 128 位 scalar 回退，不能使用 `ccsimd2.h`。
* NEON2 是两个 128 位半向量；`maddubs_u8`、`sad_u8` 和 `movemask_u8`
  是慢路径（见 [API2.md](API2.md)）。

## 覆盖率

<!-- coverage:start -->
| 后端 | 行覆盖 | 函数覆盖 |
|---|---:|---:|
| x86_64 | 100.0% | 100.0% |
| scalar | 100.0% | 100.0% |
<!-- coverage:end -->

## 文档

* [API.md](API.md) — 128 位类型、算子和语义契约。
* [API2.md](API2.md) — 256 位类型、算子、语义契约和性能分级。
* [docs/ccsimd2-design.md](docs/ccsimd2-design.md) — 256 位设计说明。
* [AGENTS.md](AGENTS.md) — 仓库结构与贡献规则。
* [LICENSE](LICENSE) — BSD 3-Clause。

## 许可证

BSD 3-Clause — 见 [LICENSE](LICENSE)。
