# SVE2 对 256-bit 算子的优化评估

状态：评估笔记，不是已实现后端。

## 1. 结论

SVE/SVE2 对 `ccsimd2.h` 的部分算子有明显潜力，但**不适合直接替换
NEON2**，也不适合把 `svuint8_t` 等 scalable 类型直接塞进现有
`simd256_v*` 类型体系。建议作为独立的可选后端（例如
`SIMD256_ARCH_SVE2` 或单独的 `ccsimd2_sve2.h`）来验证，先做
predicated load/store、hsum、mulhi、madd_i16、select/cmp 这几类，
movemask/sad/maddubs 和 per-128-lane shuffle 不应作为首批目标。

## 2. 类型模型冲突（首要问题）

`ccsimd2.h` 的 256-bit 类型是**固定 32 字节**的：

- x86 AVX2：`__m256i` / `__m256` / `__m256d`。
- AArch64 NEON2：`struct { uint8x16_t lo, hi; }` 等。
- 所有类型通过 `static_assert(sizeof(...) == 32)` 检查。

SVE 的 `svuint8_t` / `svint32_t` / `svfloat32_t` 是 **sizeless** 类型：

- 不能作为 struct/union 成员，不能 `sizeof`，不能定义数组；
- 向量长度由硬件决定（128–2048 位，128 位步进），不是编译期常量；
- 因此不能直接 typedef 成 `simd256_v8u_32`。

可行路线只有两条：

1. **fixed-length SVE 类型**：
   `__attribute__((arm_sve_vector_bits(256)))`（GCC 10+ / Clang 12+）。
   生成 32 字节的 SVE 类型，理论上可保持 `simd256_v*` 的 32-byte 契约；
   需要验证 struct 成员、ABI 传参、`static_assert` 和编译器支持。
2. **独立的 SVE-native API**：
   使用 `svuint8_t` 等 scalable 类型，API 不再承诺固定 256 位；
   调用者用 `svcntb()` / `svwhilelt` 处理长度。这与 `ccsimd2.h` 的
   “固定 32 字节、per-128-lane”契约不同，不能混为一套接口。

## 3. 可用性与编译/运行时条件

- SVE 是 ARMv8.2+ 的可选扩展；SVE2 是 ARMv9 的可选扩展，不是所有
  AArch64 都有。
- 编译期：`__ARM_FEATURE_SVE`、`__ARM_FEATURE_SVE2`；fixed-length 类型
  还需要 `arm_sve_vector_bits` 支持。
- 运行时：Linux 用 `getauxval(AT_HWCAP2)` 的 `HWCAP2_SVE2`；Windows
  需要对应的 `IsProcessorFeaturePresent` 能力。当前 `ccsimd2.h` 没有
  运行时派发，只有 `simd256_runtime_has_avx2/neon2`；加入 SVE2 需要
  同样的双 TU 模式或新的派发设计。
- SVE2 硬件上 fixed-length 256 类型的行为：硬件 VL=128 时需要两条
  128-bit 操作；VL=256 时一条；VL>256 时只使用 256-bit 子集并带
  predicate。性能不能只按指令数推断，必须实测。

## 4. 特定算子评估

| 算子 | SVE2 潜力 | 说明 |
|---|---|---|
| partial load/store | **强** | `svld1`/`svst1` + `svwhilelt` 谓词，n 个元素零填充、不越界；对固定 32B 可一条 predicated load/store，省分支 |
| unaligned/full load/store | **强** | 一条 SVE load/store；但有 32B 掩码和 VL 约束 |
| add/sub/min/max/abs | **强** | `svadd`/`svsub`/`svmin`/`svmax`/`svabs` 直接映射 |
| add/sub/and/or/xor/andnot/not | **强** | 位运算直接映射；`andnot` 用 `svbic` |
| shifts | **强** | `svlsl`/`svlsr`/`svasr` 支持运行时 count，和 256-bit 契约天然一致 |
| cmp/select | **强** | `svcmpgt`/`svcmplt` 产生 predicate，`svsel` 选择；`select` 的符号位需要一次比较转换 |
| adds/subs（饱和） | **强** | `svqadd`/`svqsub` |
| avg_u8 | **强** | `svrhadd` |
| hsum_* | **强** | `svaddv` 整向量归约；浮点顺序要按契约固定 |
| mulhi_u16 | **强（SVE2）** | SVE2 的 `svmulh` 直接取高半 |
| madd_i16 | **强/中（SVE2）** | SVE2 widening multiply-add / dot 指令可减少指令数；输出布局需验证 |
| stream store | **强** | `svstnt1` 非临时 predicated store；比 NEON2 的普通 store 更接近 x86 `vmovntdq` 语义 |
| packus_i16 | **中** | SVE2 saturating narrow（`svqxtunb/svqxtunt` 一类）可做，但 per-128-lane 输出布局需要 permute |
| shuffle_u8 | **中/弱** | `svtbl`/`svtbl2` 是全向量表查找；对 32B 单表很强，但当前语义是 per-128-lane，需要索引加半偏移和掩码，失去“一条指令”优势 |
| maddubs_u8 | **中/强（I8MM 已覆盖）** | I8MM 的 `vusdotq_s32` 已在 NEON2 路径覆盖；SVE2 dot-product 类似，额外收益主要来自 predication/更宽 VL，不是布局 |
| sad_u8 | **强/中（DotProd 已覆盖）** | DotProd 的 `vdotq_u32` 已在 NEON2 路径覆盖；SVE2 归约可做，但不是必需 |
| movemask_u8 | **弱** | SVE 没有直接 movemask；predicate 转 32-bit 位图需要 `svbrka/svbrkb` + 计数/权重/归约，仍是一串指令，未必优于 NEON2 |

DotProd/I8MM 已经把 `sad_u8` 和 `maddubs_u8` 的主要缺口补到 B 类；SVE2 的
剩余价值主要在 predicated load/store、stream store、hsum、mulhi、madd_i16、
select/cmp，而不是这两个布局算子。
| lane access | **中** | `svlasta`/`svlastb` 适合首/末有效 lane；任意 lane 需要 table/dup+last，不是强项 |

## 5. 建议的验证顺序

1. **类型可行性**：用 `arm_sve_vector_bits(256)` 定义
   `simd256_v8u_32` 等类型，验证 `sizeof == 32`、struct 成员、按值
   传参和 C++17 编译。
2. **首批算子**：partial load/store、stream store、hsum、mulhi_u16、
   madd_i16、select/cmp、add/sub/bitwise/shifts。`sad_u8`/`maddubs_u8`
   已由 DotProd/I8MM 覆盖，SVE2 不作为首批目标。
3. **布局敏感算子**：shuffle_u8、packus_i16、movemask_u8。先用小原型
   量指令数，再决定是否纳入。
4. **性能门槛**：在真实 SVE2 硬件上测；qemu 只做正确性，不做性能
   门槛。用“每 32B 指令数 + 同架构 SVE2 vs NEON2 吞吐”比较，而不是
   跨架构 wall-clock。
5. **CI**：新增 compile-only job（clang/GCC 的
   `-march=armv9-a+sve2` 或等价 target）和可选的 qemu `-cpu max`
   运行；不要把它加进强制的 128/256 性能 gate。

## 6. 是否值得做

值得做原型，但不建议现在把它作为 `ccsimd2.h` 的默认 AArch64 路径：

- 对 full-width、predicated、归约类算子，SVE2 有明确优化空间；
- `sad_u8`/`maddubs_u8` 已由 DotProd/I8MM 覆盖到 B 类，SVE2 不再是
  这两个算子的优先项；
- movemask 和 per-128-lane 布局算子仍不确定，可能需要额外 permute，
  反而弱于 NEON2；
- 类型契约（固定 32B vs scalable）和运行时可用性是两个硬约束，必须
  先解决，否则会破坏 `simd256_*` 的稳定 API。

建议路线：保持 NEON2 为默认 256-bit 后端；新增独立的
`SIMD256_ARCH_SVE2` 实验后端（fixed-length 256 类型），先覆盖第 5 节
的首批算子；在真实 ARMv9 SVE2 硬件上验证后，再决定是否进入稳定 API。

## 7. 后续补充路径（计划）

本节是在 P0/P1（32 字节对齐 + `may_alias` + 全类型布局断言）落地后的
补充路线。结论不变：NEON2 是默认 AArch64 后端，SVE2 只作为可选的
实验/加速路径，不替换现有 `simd256_*` 契约。

### 7.1 已完成的可行性实测

用 Clang 14（`--target=aarch64-none-elf`）验证：

| 项目 | 结果 |
|---|---|
| `arm_sve_vector_bits(256)` + `aligned(32)` | `sizeof == 32`、`_Alignof == 32`，可作 struct 成员/数组 |
| 按值传参 ABI | `z0`/`z1` + `.variant_pcs`（SVE PCS），与 NEON2 的 `v0-v3` 不同 |
| 编译选项 | `-march=armv9-a+sve2`（或 `armv8.5-a+sve2`）+ `-msve-vector-bits=256` |
| 宏门禁 | `__ARM_FEATURE_SVE2`、`__ARM_FEATURE_SVE_BITS == 256` |
| NEON2 struct ↔ SVE 向量 | `-O2` 仍需栈中转（`stp q0,q1,[sp]` / `ld1b z0,[x8]`） |

结论：

- fixed-length SVE 可以满足“32 字节、32 字节对齐”的类型契约；
- 但它带来独立的 ABI 和整个 TU 的 `-msve-vector-bits=256` 约束；
- 在现有 NEON2 struct 上做逐算子 SVE fast path，每次转换都有栈往返，
  不适合 lane-wise 算子。

### 7.2 三条路线

| 路线 | 做法 | 优点 | 缺点 | 建议 |
|---|---|---|---|---|
| A. NEON2 内 SVE2 fast path | 保持 `struct{lo,hi}`，只替换少数算子 | 类型/ABI/API 不变，风险最低 | 每次转换有栈往返，收益有限 | 先做试点 |
| B. 独立 `SIMD256_ARCH_SVE2` | `simd256_v*` = `arm_sve_vector_bits(256)` + `aligned(32)` | 全 SVE 实现、无转换成本 | SVE PCS ABI、`-msve-vector-bits=256`、硬件少 | 作为验证后端 |
| C. 独立 scalable API | `svuint8_t` 等 scalable 类型 + `svwhilelt` | VL 自适应、可处理任意长度 | 不承诺 32B，不能与 `simd256_*` 混用 | 长期，不着急 |

推荐先 A 后 B，C 只在明确需要 VL 自适应时再做。

### 7.3 分阶段计划

**Phase 0（构建/类型门禁）**

- 在 `ccsimd2.h` 增加 `SIMD256_ARCH_SVE2` 分支的编译门禁（见 7.4）；
- 新增 compile-only CI job：`-march=armv8.5-a+sve2 -msve-vector-bits=256`；
- 不改变默认构建。

**Phase 1（首批算子）**

- partial load/store：`svld1`/`svst1` + `svwhilelt_b8`；
- stream store：`svstnt1`；
- hsum：`svaddv_*`（浮点顺序要与现有契约一致）；
- mulhi_u16：SVE2 `svmulh_u16`；
- madd_i16：SVE2 widening multiply-add；
- select/cmp：`svcmp*` + `svsel`（`select` 仍是符号位语义）；
- add/sub/bitwise/shifts：基础映射。

验收：`test2.c` 差分 + guard-page + ASan/UBSan。

**Phase 2（布局敏感算子）**

- `shuffle_u8`、`packus_i16`、`movemask_u8`：先写原型量指令数；
- 保持 per-128-lane 语义，SVE 需要额外 permute/mask；
- 没有明确收益就不纳入。

**Phase 3（运行时派发）**

- 双 TU + 函数指针表，`getauxval(AT_HWCAP2) & HWCAP2_SVE2`；
- 不能在同一个 TU 里用 `#if __ARM_FEATURE_SVE2` 直接替换实现：SVE2
  指令在旧 CPU 上会 SIGILL；
- Windows ARM64 / macOS 没有 SVE，继续 NEON2。

**Phase 4（性能与稳定化）**

- 在真实 ARMv9 SVE2 硬件上测“每 32B 指令数 + SVE2 vs NEON2 吞吐”；
- qemu 只做正确性，不做性能门槛；
- 有明确收益后再进入稳定 API，并更新 `API2.md` / 设计文档 / README。

### 7.4 编译门禁

```c
#if defined(SIMD256_ARCH_SVE2)
#  if !defined(__ARM_FEATURE_SVE2)
#    error "SIMD256 SVE2 backend requires -march=...+sve2"
#  endif
#  if !defined(__ARM_FEATURE_SVE_BITS) || __ARM_FEATURE_SVE_BITS != 256
#    error "SIMD256 fixed-length SVE2 backend requires -msve-vector-bits=256"
#  endif
#endif
```

### 7.5 运行时检测

```c
#if defined(__linux__)
#  include <sys/auxv.h>
#  include <asm/hwcap.h>   /* HWCAP2_SVE2 */
static inline int simd256_runtime_has_sve2(void)
{
    return (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0;
}
#else
static inline int simd256_runtime_has_sve2(void) { return 0; }
#endif
```

FreeBSD 用 `elf_aux_info(AT_HWCAP2)`；Windows/macOS 不提供 SVE。

### 7.6 风险清单

- **ABI 混用**：SVE PCS（z 寄存器）与 NEON2（v0-v3）不兼容，不能跨 TU
  混用 `simd256_v*`；
- **VL 变化**：fixed-length 256 在 VL=128 的 CPU 上 legalize 成两条
  128-bit 操作；SVE PCS 按值传参只传当前 VL 位；
- **转换成本**：路线 A 的每次 struct↔SVE 转换有栈往返；
- **硬件覆盖**：Apple silicon 和 Windows ARM64 没有 SVE；SVE2 主要在
  ARMv9 服务器/移动；
- **CI**：qemu 只验证正确性；性能必须上真实硬件；
- **维护**：第三套后端会让每个算子三份实现，先只做 Phase 1 的子集。

### 7.7 验收标准

- `tools/check_api2.sh` 扩展为比较 AVX2 / NEON2 / SVE2，或新增
  `tools/check_api2_sve.sh`；
- `test2.c` 在 SVE2 后端 `--no-bench` 全过，guard-page 与 ASan/UBSan 通过；
- per-128-lane 算子语义与 NEON2 一致；
- 同架构 SVE2 vs NEON2 有可复现的收益，才进入稳定 API；
- 文档（`API2.md`、`docs/ccsimd2-design.md`、README）同步。

### 7.8 路线 A 试点状态（已实现）

P2 选择路线 A，已在 `ccsimd2.h` 落地：

- partial load/store（u8/u16/i32/f32）和 stream store
  （u8/i8/u16/i16/i32/f32）在 `__ARM_FEATURE_SVE` 下启用；
- 运行时 `svcntb() >= 32` 才走 SVE，VL=128 回退 NEON2；
- 公开类型仍为 `struct{lo,hi}`，ABI/布局不变；
- `SIMD256_NO_SVE` 可关闭；
- CI：`-march=armv8.5-a+sve2` 构建，qemu `sve-max-vq=2` 与
  `sve-max-vq=1` 两次运行；
- 尚未纳入：hsum、mulhi、madd_i16、select/cmp、shuffle/packus/movemask。
  这些需要先量指令数；在现有 struct 类型下，逐算子转换的栈往返可能抵消
  SVE 的收益。
