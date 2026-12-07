# ccsimd — 可移植的 128 位 SIMD 语义层

[简体中文](README.zh-CN.md) | [English](README.md)

[![x86](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86.yml)
[![x86_64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-x86_64.yml)
[![ARM64](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml/badge.svg?branch=master)](https://github.com/CandyMi/ccsimd/actions/workflows/ci-arm64.yml)

单头文件 C11 SIMD 封装：一份源码，三种后端。

| 后端 | 要求 |
|---|---|
| x86 | SSE4.1+（`-msse4.1`，或 MSVC `/arch:AVX` 及以上） |
| ARM | AArch64 NEON（ARM64 原生支持；ARMv7 回退到 scalar） |
| scalar | 可移植参考实现，用于差分测试 |

后端在编译期根据编译器已有的目标宏选择；库内部没有运行时派发。在包含
头文件之前定义 `CCSIMD_FORCE_SCALAR` 可强制使用可移植路径。

如果同一个二进制还需要在缺少 SSE4.1 的机器上运行，可以编译两个翻译单元
（一个用 `-msse4.1`，一个用 `CCSIMD_FORCE_SCALAR`），并在启动时通过
`simd_runtime_has_sse41()` / `simd_runtime_has_neon()` 选择入口。

## 快速开始

```c
#include "ccsimd.h"

simd_v8u_16 a = simd_load_u8(input);
simd_v8u_16 b = simd_set1_u8(1);
simd_store_u8(output, simd_adds_u8(a, b));
```

```sh
cc -std=c11 -O2 -msse4.1 your_file.c
```

## 构建与测试

依赖：`premake5`（5.0.0-beta2 或更新）和一个 C11 编译器。

```sh
premake5 gmake                  # Linux / FreeBSD / MinGW / clang
premake5 vs2022                 # Windows MSVC

make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test
```

配置名为 `<config>_<platform>`（`Release`、`Debug`、`Asan`、`Scalar` ×
`x86`、`x86_64`、`ARM64`）。Windows 上的平台名是 `Win32`、`x64` 和
`ARM64`；使用 `msbuild build\ccsimd.sln /p:Configuration=Release
/p:Platform=x64` 构建。

测试程序会运行与 scalar 参考实现对比的差分测试、边界测试和保护页测试，
然后打印微基准表。传入 `--no-bench` 只运行正确性测试。

## CI

| Workflow | 内容 |
|---|---|
| `ci-x86.yml` | Linux x86、MSVC Win32 |
| `ci-x86_64.yml` | Linux gcc/clang、ASan+UBSan、lcov 覆盖率、MSVC x64 + clang-cl、MinGW gcc/clang、FreeBSD、C++17、文档检查 |
| `ci-arm64.yml` | Linux 交叉 gcc + qemu、MSVC ARM64（仅编译）、API 一致性 |

## 兼容性

| 维度 | 已验证 |
|---|---|
| 架构 | x86、x86_64、ARM64 |
| 操作系统 | Linux、Windows、FreeBSD |
| 编译器 | GCC、Clang、MSVC、clang-cl、MinGW GCC/Clang |
| 语言标准 | C11 头文件、C++17 包含检查 |
| 构建配置 | Release、Debug、ASan+UBSan、Scalar |

## 一致性

* 公开函数和宏集合在 x86、NEON、scalar 三个后端之间逐项比对，任何差异都会
  导致 CI 失败。
* 每个算子都与 scalar 参考实现做差分测试，并覆盖边界、保护页和
  ASan/UBSan。
* Linux release、ARM64 交叉和 C++17 构建均使用 `-Werror -pedantic`。
* 32 位 x86 使用 `-mfpmath=sse`，保证浮点结果与 64 位构建一致。
* `select` 掩码、饱和运算和部分加载边界在三个后端上具有相同契约
  （见 [API.md](API.md#semantics-and-contracts)）。

## 覆盖率

由 `coverage` job 在 `debug_x86_64` 构建上使用 gcov/lcov 统计，只运行正确性
测试（`--no-bench`）。NEON 由 ARM64 差分测试覆盖，不计入此处。

<!-- coverage:start -->
| 后端 | 行覆盖 | 函数覆盖 |
|---|---:|---:|
| x86_64 | 100.0% | 100.0% |
| scalar | 100.0% | 100.0% |
<!-- coverage:end -->

如果实测值与上表不一致，或低于配置的阈值，CI 会失败。

## 性能

运行 Release 和 Scalar 版本即可对比两张表：

```sh
premake5 gmake
make -C build config=release_x86_64 && ./bin/Release_x86_64/ccsimd-test
make -C build config=scalar_x86_64  && ./bin/Scalar_x86_64/ccsimd-test
```

这些数字只表示数量级：没有 CPU 绑核或频率控制，scalar 构建也可能被编译器
自动向量化。请以自己的热点循环实测为准。

## 限制

* 固定 128 位宽度；没有 AVX2/AVX-512 或 SVE 路径。
* 头文件内部没有运行时派发（见上面的双翻译单元方案）。
* MSVC x64 默认只到 SSE2；需要 x86 后端时使用 `/arch:AVX` 或更新。
* ARMv7 NEON 缺少 `vqtbl1q_u8`，因此 32 位 ARM 使用 scalar 路径。

## 文档

* [API.md](API.md) — 类型、算子和语义契约。
* [AGENTS.md](AGENTS.md) — 仓库结构与贡献规则。
* [LICENSE](LICENSE) — BSD 3-Clause。

## 许可证

BSD 3-Clause — 见 [LICENSE](LICENSE)。
