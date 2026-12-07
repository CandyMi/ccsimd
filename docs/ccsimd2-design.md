# ccsimd2.h 设计说明（256-bit）

状态：设计定稿，Phase 0 交付物。

## 1. 目标与非目标

### 目标

- 在 `ccsimd.h` 的 128-bit 语义层之上，提供一套 **256-bit 逻辑宽度**的
  SIMD 接口，命名为 `simd256_*`，类型命名为 `simd256_v*`。
- x86_64 使用 AVX2 原生 `__m256i` / `__m256` / `__m256d`。
- AArch64 使用 NEON 2×128 组合（`lo` / `hi` 两个 128-bit 向量）。
- 语义、边界行为、对齐契约与现有 128-bit 层保持一致，便于上层封装。
- 通过差分测试、guard-page 测试和微基准验证正确性与性能量级。

### 非目标

- **不提供 scalar 回退**。scalar、无 AVX2 的 x86、ARMv7 一律 `#error`。
- 不提供 AVX-512、SVE、SVE2。
- 不提供运行时 dispatch 到 128-bit/scalar；调用者用两 TU 模式自行选择入口。
- 不在 `ccsimd2.h` 中实现 AES/SHA/CRC 等加密原语；这些放入独立的
  `ccsimd_crypto.h`（Phase 4，延后）。
- 不追求 NEON2 与 AVX2 的绝对同速；性能承诺按 A/B/C 分级。

## 2. 支持矩阵与编译检测

| 目标 | 后端 | 编译条件 | 处理 |
|---|---|---|---|
| x86_64 + AVX2 | `SIMD256_ARCH_AVX2` | `-mavx2` / `/arch:AVX2` | 原生 256-bit |
| AArch64 NEON | `SIMD256_ARCH_NEON2` | 基线 ASIMD | 2×128 |
| scalar / x86 无 AVX2 / ARMv7 | — | — | `#error` |

检测骨架：

```c
#include "ccsimd.h"

#if defined(__AVX2__)
#  define SIMD256_ARCH_AVX2 1
#elif defined(SIMD_ARCH_NEON)
#  define SIMD256_ARCH_NEON2 1
#else
#  error "ccsimd2.h requires x86 AVX2 or AArch64 NEON; no scalar fallback by design."
#endif
```

约定：

- `SIMD256_ARCH_*` 是内部宏，不参与 `check_api2.sh` 的公共符号比较。
- 公共函数用 `simd256_` 前缀，公共宏用 `simd256_` 前缀。
- lane 数宏用 `SIMD256_LANES_*`，不复用 `ccsimd.h` 的 `SIMD_LANES_*`。

## 3. 类型与命名

```c
simd256_v8u_32   /* u8  × 32 */
simd256_v8i_32   /* i8  × 32 */
simd256_v16u_16  /* u16 × 16 */
simd256_v16i_16  /* i16 × 16 */
simd256_v32i_8   /* i32 × 8  */
simd256_v32f_8   /* f32 × 8  */
simd256_v64i_4   /* i64 × 4  */
simd256_v64u_4   /* u64 × 4  */
simd256_v64f_4   /* f64 × 4  */
```

底层表示：

- AVX2：全部整数类型为 `__m256i`，f32 为 `__m256`，f64 为 `__m256d`。
- NEON2：每种元素类型一个自定义 struct，显式标注 32 字节对齐：

  ```c
  typedef struct __attribute__((aligned(32))) { uint8x16_t lo, hi; }
      __attribute__((may_alias)) simd256_v8u_32;
  typedef struct __attribute__((aligned(32))) { int32x4_t lo, hi; }
      __attribute__((may_alias)) simd256_v32i_8;
  typedef struct __attribute__((aligned(32))) { float32x4_t lo, hi; }
      __attribute__((may_alias)) simd256_v32f_8;
  /* ... */
  ```

  MSVC 没有 `may_alias`，用 `__declspec(align(32))` 代替
  `__attribute__((aligned(32)))`；对齐契约相同。

  骨架阶段**不依赖** `uint8x16x2_t` / `vld1q_*_x2`，以规避 MSVC ARM64
  对 `x2` 类型的兼容风险。Phase 2 再评估 `vld1q_*_x2` 的单指令优化。

所有类型通过 `static_assert` / `_Static_assert` 检查：

- `sizeof == 32`；
- `_Alignof == 32`（NEON2 的 struct 若不加 `aligned(32)` 只有 16 字节对齐，
  数组元素与 `*_aligned` / stream store 的 32 字节契约会在 AArch64 上失配）；
- `sizeof / sizeof(element) == 对应 lane 数`；
- AVX2 下公开类型仍是 `__m256i` / `__m256` / `__m256d`（`__builtin_types_compatible_p`）。

公开 typedef 在 GCC/Clang 上带 `may_alias`。GCC 的 `__m256i` 本身已带该属性，
Clang 的 `__m256i` 不带，因此在 typedef 上统一写出；这样 `simd256_v*` 指针可以
访问任意对象。MSVC 没有等价的 typedef 属性，但其 `__m256i` 已 32 字节对齐。
代价是编译器对该类型的 TBAA 会更保守；库内部的 load/store 仍应优先使用
`simd256_load_*` / `simd256_store_*`。

## 4. 家族范围

沿用 128-bit 层的家族规则：

| 类型组 | unaligned load/store | aligned | partial | stream | set1 | lane | 算术 |
|---|---|---|---|---|---|---|---|
| u8/i8/u16/i16/i32/f32 | 是 | 是 | 是 | 是 | 是 | 是 | 是 |
| i64/u64/f64 | 是 | 否 | 否 | 否 | 是 | 是 | 是 |

`lane` 访问是 Phase 2+；Phase 1 只提供 load/store、set1、算术、位运算、
shifts、cmp/select、shuffle/unpack、mix-sign、movemask 和 hsum。

partial 的 half 分割按元素类型：

| 类型 | 每 128-bit half 的 lane 数 | 分割 |
|---|---:|---|
| u8 | 16 | `n <= 16` 只写/读 lo；`n > 16` 再处理 hi 的 `n - 16` |
| u16 | 8 | `n <= 8` 只处理 lo；`n > 8` 再处理 hi 的 `n - 8` |
| i32 / f32 | 4 | `n <= 4` 只处理 lo；`n > 4` 再处理 hi 的 `n - 4` |

## 5. 语义契约

### 5.1 per-128-lane 算子

以下算子按 **每个 128-bit half 独立执行**，与 AVX2 的 256-bit 指令语义
一致，NEON2 直接对 `lo` / `hi` 分别调用 128-bit 实现：

- `shuffle_u8`：每个 half 独立使用低 4 位索引；bit 7 置零。
- `unpacklo_u8` / `unpackhi_u8`：每个 half 内部交错。
- `packus_i16`：每个 half 输出 `[a.lo, b.lo]`，不是全局 `[a, b]`。
- `maddubs_u8`：每个 half 独立乘加并饱和到 int16。
- `madd_i16`：每个 half 独立相邻 i16 乘加。
- `sad_u8`：返回 `simd256_v64u_4`，4 个 u64 lane，每个是 8 字节差和。
- `avg_u8`、`mulhi_u16`：每个 half 独立。

**不要把 `shuffle_u8` 理解为 32 字节单表查找。** 如果需要跨 half 的
32 字节表查找，使用未来的 `simd256_lookup_u8`（Phase 3）。

### 5.2 跨 lane 算子

- `hsum_*`：先对 `lo` / `hi` 分别做 128-bit 归约，再合并。
  - 整数按模 2^32 / 2^64 累加。
  - `hsum_f32` 定义为 `hsum128(lo) + hsum128(hi)`；
    `hsum_f64` 同理。文档写死顺序，测试用容差。
- `broadcast_128` / `insert_128` / `extract_128` / `permute2x128`：
  显式跨 half，命名和语义在 `API2.md` 中单列。
- `permutevar8x32`、`lookup_u8`：Phase 3，标注为 B/C 类。

### 5.3 load / store

- unaligned load/store：32 字节，不要求对齐。
- aligned load/store：调用者保证 32 字节对齐。
  - x86 AVX2 使用 `_mm256_load_si256` / `_mm256_store_si256`，未对齐会 fault。
  - NEON2 使用两次 `vld1q` / `vst1q`，不检查 32 字节对齐；契约仍要求
    调用者保证 32 字节对齐。
- partial load/store：`n` 是元素数，缺失元素零填充；**绝不读/写越过
  `p[n-1]`**。通过 32 字节 guard-page 测试。
- stream store：
  - x86 AVX2 使用 `_mm256_stream_si256` / `_mm256_stream_ps` /
    `_mm256_stream_pd`，要求 32 字节对齐。
  - NEON2 退化为普通 store；`simd256_stream_fence()` 为空。
- `simd256_is_aligned32(ptr)` 新增。

### 5.4 算术与比较

- 整数算术回绕；`adds` / `subs` 饱和；`min` / `max` 仅整数。
- `select` 仍按元素符号位（bit 7/15/31）选择；NEON2 需要先把 mask
  符号位扩展到全字。
- `cmpgt_u*` 使用 sign-bit bias（u8 0x80、u16 0x8000、u32 0x80000000），
  与 128-bit 层一致。
- f32/f64 只提供 `add` / `sub` / `mul` / `hsum`，不提供浮点 min/max。
- 64-bit 不提供 ordering compare。
- shifts 使用运行时 `int n`（契约 `0 <= n < 元素宽度`）；AVX2 使用
  variable-count 形式，NEON2 使用 `vshlq_*`。这与 128-bit 层的
  compile-time immediate 约定不同。

### 5.5 lane access（Phase 2+）

Phase 1 不提供 256-bit lane access；下面的说明用于后续阶段。

- 宏形式要求编译期常量 lane；`_var` 形式接受运行时 lane。
- 256 版本的 `_var` 统一使用内存往返（临时 32 字节数组），不写 32 个
  case 的 switch；lane access 是慢路径，正确性优先。
- x86 AVX2 的常量提取使用 `_mm256_extract_epi8/16/32/64` /
  `_mm256_insert_*`；NEON2 先选 half，再用 `vgetq_lane` / `vsetq_lane`。

### 5.6 NEON2 + DotProd / I8MM（可选）

- `sad_u8`：定义 `__ARM_FEATURE_DOTPROD` 时使用 `vdotq_u32` +
  `vpadd_u32`，保持 4×u64 布局；否则使用现有 NEON 实现。
- `maddubs_u8`：定义 `__ARM_FEATURE_MATMUL_INT8`（I8MM）时用
  `vzip*` 把字节与 0 交错，再用 `vusdotq_s32` + `vqmovn_s32`；
  否则使用现有 NEON 实现。
- 两者都是编译期选择，public API 和结果不变；`simd256_priv_*` 辅助
  函数不参与 `check_api2.sh` 的公共符号比较。
- `movemask_u8` 没有 DotProd/I8MM 等价指令，保持 C 类。
- CI：`ci-arm64.yml` 在 baseline 构建之外追加
  `-march=armv8.2-a+dotprod+i8mm` 构建，并用 qemu `-cpu max` 运行
  `test2`，断言 `NEON2: dotprod path enabled` / `NEON2: i8mm path enabled`
  两行都存在，确保两条快速路径真的被编译进来。

## 6. 性能分级

| 等级 | 算子 | 承诺 |
|---|---|---|
| **A** | load/store（unaligned/aligned/partial）、set1、add/sub/mul/min/max/abs/adds/subs、bitwise、shifts、cmp、avg、mulhi、hsum | NEON2 每 32B 指令数 ≤2× AVX2；同架构 256 vs 128 吞吐 ≥1.5× |
| **B** | select、shuffle_u8、unpack、packus、lane access、`sad_u8`（DotProd）、`maddubs_u8`（I8MM） | ≤4×；`API2.md` 标注 |
| **C** | `maddubs_u8` / `sad_u8`（baseline NEON2）、movemask_u8、permutevar8x32、lookup_u8 | 不承诺倍数；标注“NEON2 慢路径，不建议热路径” |

已知 C 类估算（需 bench 实测并写入 `API2.md`；指令数按 128-bit half
估算，256-bit 为两倍）：

| 算子 | AVX2 | NEON2 baseline | DotProd/I8MM |
|---|---:|---:|---:|
| maddubs_u8 | 1 条（2 uop） | ~13 条 | ~9 条（I8MM） |
| sad_u8 | 1 条（2 uop） | ~7 条 | ~4 条（DotProd） |
| movemask_u8 | 1 条（2–3 uop） | ~8 条 | 同 baseline |

验收方法：

- 同架构吞吐：`test2 --bench` 的 `ns/vec` 与同机 `test` 的 128-bit
  `ns/vec` 比较，计算 `ns128_per_2vec / ns256_per_vec`。
- 跨架构指令数：用 `objdump` 统计内层循环，或 `llvm-mca` 做静态分析。
- CI 只把正确性和 `check_api2.sh` 作为硬门槛；bench 输出到 artifact，
  人工审阅。真实 ARM64 性能在 Graviton / Apple Silicon / 树莓派上测，
  不把 qemu 时间当门槛。

## 7. 测试策略

### 7.1 文件组织

- `test.c`：保持 128-bit 测试和 bench，不改动。
- `test2.c`：256-bit 测试和 bench，完全独立；先复制 `CHECK`、计时、
  随机填充等少量宏，不抽公共头。
- `tools/check_api2.sh`：比较 AVX2 与 NEON2 的 `simd256_` 符号集。

### 7.2 差分策略

- lane-local / per-128-lane 算子：把 256 结果拆成 `lo` / `hi`，与
  `ccsimd.h` 的 128-bit 同算子结果对比；`test.c` 已保证 128-bit 与
  纯 C 参考一致。
- 跨 lane 算子：`test2.c` 内部写 `ref256_*` 纯 C 参考（32 字节数组）。
- 不依赖 `ccsimd2.h` 的 scalar 实现（不存在）。

### 7.3 guard-page

- POSIX `mmap` + `mprotect(PROT_NONE)`；Windows 跳过。
- 32 字节边界，`n = 1..31`（u8）、`n = 1..15`（u16）、`n = 1..7`（i32/f32）。
- 同时测试 partial load 零填充和 partial store 不越界。

### 7.4 bench

- 数组 `[BENCH_NVEC][32]`，`BENCH_ITERS` 可减半。
- 输出 `ns/vec`、`ns/elem`、`GB/s`。
- 与 `test` 的 128-bit Release 输出对比，计算同架构 speedup。
- 不为 qemu 设置性能门槛。

### 7.5 SVE fast path（路线 A）

`ccsimd2.h` 在 NEON2 后端上提供可选的 SVE 快路径，只覆盖
转换成本可以摊薄的算子：

- 编译期：`__ARM_FEATURE_SVE` 且未定义 `SIMD256_NO_SVE`；
- 运行期：`svcntb() >= 32`（VL >= 256 位）才走 SVE，VL=128 回退 NEON2；
- 公开类型仍是 `struct{lo,hi}`，ABI/布局不变；
- 覆盖范围：partial load/store（u8/u16/i32/f32）与 stream store
  （u8/i8/u16/i16/i32/f32），其余算子保持 NEON2；
- partial 访问用 `svwhilelt` 精确限制元素数，零填充与“不越界”契约不变；
- stream store 用 `svstnt1`，仍要求调用者保证 32 字节对齐；
- 测试：`ci-arm64.yml` 用 `-march=armv8.5-a+sve2` 构建，qemu
  `sve-max-vq=2`（走 SVE）与 `sve-max-vq=1`（回退 NEON2）各跑一次；
  另有一个 `-DSIMD256_NO_SVE` 构建，断言 SVE 路径未启用。
- 原生 ARM64 sanitizer：`sanitizers-arm64` job 在 `ubuntu-24.04-arm` 上
  以 ASan+UBSan 运行 `test` 和 `test2`，覆盖 qemu 之外的越界检查。

## 8. 构建与 CI

| 文件 | 改动 |
|---|---|
| `premake5.lua` | 新增 `test2` project，`targetname "ccsimd-test2"`；只给 `test2` 加 `-mavx2` / `/arch:AVX2`；只在 `x86_64` 和 `ARM64` 配置构建；`scalar` / `x86` 排除 |
| `ci-x86_64.yml` | gcc/clang × Release/Debug/Scalar 构建并运行 `test`/`test2`；x86_64 ASan+UBSan；lcov 覆盖率、README 与 API 文档校验 |
| `ci-arm64.yml` | baseline、`-march=armv8.2-a+dotprod+i8mm`、`-march=armv8.5-a+sve2` 与 `-DSIMD256_NO_SVE` 构建；qemu 验证 DotProd/I8MM 输出和 SVE VL=256/128；原生 ARM64 ASan+UBSan |
| `ci-arm64.yml` api-consistency | 新增 `sh tools/check_api2.sh` |
| `tools/check_api2.sh` | 编译 x86 `-mavx2` + NEON 交叉；比较 `simd256_` 函数/宏；无交叉编译器时跳过 NEON |
| `tools/check_api_docs.py` | 展开文档中的 `{...}` 记法，检查 `API.md`/`API2.md` 引用的符号存在于预处理后的头文件 |
| `API2.md` | 256-bit 完整参考 |
| `README.md` / `README.zh-CN.md` | 只保留用途、Quick start、构建/测试、兼容性、Limitations、文档链接、coverage 块 |
| `AGENTS.md` | 同步文件清单、命令、架构、约定、测试、文档、CI |

构建注意事项：

- `test2.c` 在无 256-bit 后端的配置下编译一个 skip `main`，打印
  `SKIP` 并返回 0；`ccsimd2.h` 本身仍然 `#error`。premake 对所有配置
  保留 `test2` 目标，避免空 project 链接失败。
- `scalar` 配置不给 `test2` 加 `-mavx2`；只有
  `Release` / `Debug` / `Asan` × `x86_64` 才启用 AVX2。
- MSVC ARM64 的 NEON2 路径先用自定义 struct，避免 `x2` 兼容风险。

## 9. 风险清单

| 风险 | 影响 | 处理 |
|---|---|---|
| MSVC ARM64 对 `uint8x16x2_t` / `vld1q_*_x2` 支持不确定 | load/store 可能从 1 条变 2 条 | 骨架用自定义 struct；Phase 2 再评估 |
| premake 空 project | `scalar` / `x86` 配置构建失败 | 实现阶段验证；必要时单独脚本 |
| CI x86_64 runner 不支持 AVX2 | `test2` SIGILL | 运行前检查 `simd256_runtime_has_avx2()`；或只在已知 runner 运行 |
| qemu CPU 模型 | `x2` / `vqtbl1q` 指令不支持 | 用 `-cpu max`；bench 不作为门槛 |
| C 类实测倍数高于估算 | 文档标注需真实数据 | Phase 1/2 bench 后写入 `API2.md` |
| `-mavx2` 污染 `test` 的 bench | 128-bit 对比失真 | `buildoptions` 按 project 隔离 |
| guard-page 跨平台 | Windows 无 `mmap` / `mprotect` | 沿用 `test.c` 的条件编译，Windows 跳过 |

## 10. 阶段计划

| 阶段 | 内容 | 验收 |
|---|---|---|
| Phase 0 | 本文档 | 设计定稿 |
| Phase C | `ccsimd2.h` 骨架（检测/类型/load-store/partial/set1/aligned/stream）、`test2.c` guard-page、premake、`check_api2.sh` | x86 AVX2 编译与测试通过；premake/CI 路径验证 |
| Phase B（Phase 1） | 核心算子：add/sub/mul/min/max/abs/adds/subs、bitwise、shifts、cmp/select、hsum、movemask | `test2.c` 正确性全绿；A 类 bench ≥1.5× |
| Phase 2 | per-128-lane 扩展：unpack、packus、maddubs、madd、sad、avg、mulhi | 逐项 bench，确定 A/B/C |
| Phase 3 | 跨 lane：broadcast_128、insert/extract_128、permute2x128、permutevar8x32、lookup_u8 | 逐项 bench，标注慢路径 |
| Phase 4 | `ccsimd_crypto.h`：CLMUL/PMULL + CRC-32C，再 AES/SHA | 独立头、独立测试、硬件检测 |

## 11. 验收清单

- [ ] `ccsimd2.h` 在 `-mavx2` 下 `-Wall -Wextra -Werror -pedantic` 干净。
- [ ] `test2.c` 在 x86 AVX2 上正确性全绿，guard-page 全绿。
- [ ] `test2.c` 在 `-fsanitize=address,undefined` 下全绿。
- [ ] `tools/check_api2.sh` 在 GCC + 交叉编译器下通过；无交叉编译器时明确跳过 NEON。
- [ ] `test.c` 的 128-bit 测试不受影响。
- [ ] `python3 tools/check_docs.py` 通过；中英 README 结构同步。
- [ ] `API2.md` 的语义契约与本文档一致。
- [ ] `AGENTS.md` 的文件清单、命令、约定、CI 描述同步。
