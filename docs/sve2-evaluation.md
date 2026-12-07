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
| maddubs_u8 | **中/弱** | SVE2 dot-product 输出 32-bit，和“相邻对求和后饱和到 int16”的布局/饱和语义不一致，需要额外窄化/重排 |
| sad_u8 | **弱** | SVE 有 `svabd` 和归约，但需要每 8 字节分段的 4 个 u64 结果；整向量归约不匹配，分段重排成本高 |
| movemask_u8 | **弱** | SVE 没有直接 movemask；predicate 转 32-bit 位图需要 `svbrka/svbrkb` + 计数/权重/归约，仍是一串指令，未必优于 NEON2 |
| lane access | **中** | `svlasta`/`svlastb` 适合首/末有效 lane；任意 lane 需要 table/dup+last，不是强项 |

## 5. 建议的验证顺序

1. **类型可行性**：用 `arm_sve_vector_bits(256)` 定义
   `simd256_v8u_32` 等类型，验证 `sizeof == 32`、struct 成员、按值
   传参和 C++17 编译。
2. **首批算子**：partial load/store、hsum、mulhi_u16、madd_i16、
   select/cmp、add/sub/bitwise/shifts。这些不依赖 per-128-lane 重排，
   最能体现 SVE2 的 predication 和归约优势。
3. **布局敏感算子**：shuffle_u8、packus_i16、maddubs_u8、sad_u8、
   movemask_u8。先用小原型量指令数，再决定是否纳入。
4. **性能门槛**：在真实 SVE2 硬件上测；qemu 只做正确性，不做性能
   门槛。用“每 32B 指令数 + 同架构 SVE2 vs NEON2 吞吐”比较，而不是
   跨架构 wall-clock。
5. **CI**：新增 compile-only job（clang/GCC 的
   `-march=armv9-a+sve2` 或等价 target）和可选的 qemu `-cpu max`
   运行；不要把它加进强制的 128/256 性能 gate。

## 6. 是否值得做

值得做原型，但不建议现在把它作为 `ccsimd2.h` 的默认 AArch64 路径：

- 对 full-width、predicated、归约类算子，SVE2 有明确优化空间；
- 对 per-128-lane、movemask、sad、maddubs 这类布局绑定算子，收益
  不确定，可能需要额外 permute，反而弱于 NEON2；
- 类型契约（固定 32B vs scalable）和运行时可用性是两个硬约束，必须
  先解决，否则会破坏 `simd256_*` 的稳定 API。

建议路线：保持 NEON2 为默认 256-bit 后端；新增独立的
`SIMD256_ARCH_SVE2` 实验后端（fixed-length 256 类型），先覆盖第 5 节
的首批算子；在真实 ARMv9 SVE2 硬件上验证后，再决定是否进入稳定 API。
