# ccsimd2 API

`ccsimd2.h` is the 256-bit logical layer on top of `ccsimd.h`.  It includes
`ccsimd.h` and exposes `simd256_*` functions over `simd256_v*` types.

| Backend | Requirement | Representation |
|---|---|---|
| x86_64 | AVX2 (`-mavx2`, MSVC `/arch:AVX2`) | native `__m256i` / `__m256` / `__m256d` |
| AArch64 | baseline NEON | two 128-bit vectors (`lo` / `hi`) |
| scalar | — | **not supported**; including the header is a compile error |

There is no scalar fallback by design.  Use `ccsimd.h` for portable 128-bit
code.

## Types and lane counts

| Type | Elements | Lanes |
|---|---|---:|
| `simd256_v8u_32` / `simd256_v8i_32` | u8 / i8 | 32 |
| `simd256_v16u_16` / `simd256_v16i_16` | u16 / i16 | 16 |
| `simd256_v32i_8` | i32 | 8 |
| `simd256_v32f_8` | f32 | 8 |
| `simd256_v64i_4` / `simd256_v64u_4` | i64 / u64 | 4 |
| `simd256_v64f_4` | f64 | 4 |

All types are 32 bytes and 32-byte aligned; `static_assert` /
`_Static_assert` enforces `sizeof == 32`, `_Alignof == 32` and the lane
count.  On GCC/Clang the public typedefs also carry `may_alias`, so a
`simd256_v*` pointer may be used to read or write any object; MSVC has no
equivalent typedef attribute, but its `__m256i` is already 32-byte aligned.

## Load / store

```c
/* unaligned, full width (32 bytes) */
simd256_load_{u8,i8,u16,i16,i32,f32,i64,u64,f64}
simd256_store_* (same set)

/* aligned: caller guarantees 32-byte alignment */
simd256_load_*_aligned, simd256_store_*_aligned   /* u8/i8/u16/i16/i32/f32 */
simd256_is_aligned32(ptr)

/* partial: n <= lanes, missing elements zero-filled */
simd256_load_{u8,u16,i32,f32}_partial
simd256_store_{u8,u16,i32,f32}_partial
/* `_safe` aliases exist for every partial load */

/* broadcast */
simd256_set1_{u8,i8,u16,i16,i32,f32,i64,u64,f64}

/* non-temporal store (x86 AVX2; regular store on NEON) */
simd256_store_{u8,i8,u16,i16,i32,f32}_stream
simd256_stream_fence()
```

The 64-bit and f64 types do not provide the partial, aligned or streaming
families, matching `ccsimd.h`.

## Arithmetic

```c
simd256_add_{u8,i8,u16,i16,i32,f32,i64,u64,f64}   /* integers wrap */
simd256_sub_{u8,i8,u16,i16,i32,f32,u64,f64}
simd256_mul_{u16,i16,i32,f32,f64}
simd256_min_{u8,i8,u16,i16,i32}
simd256_max_{u8,i8,u16,i16,i32}
simd256_adds_{u8,i8,u16,i16}                      /* saturating */
simd256_subs_{u8,i8,u16,i16}
simd256_abs_{i8,i16,i32}                          /* INT_MIN maps to itself */
simd256_avg_u8                                    /* (a + b + 1) >> 1 */
simd256_mulhi_u16                                 /* (a * b) >> 16 */
simd256_madd_i16                                  /* per-128-lane i16 pair -> i32 */
simd256_maddubs_u8                                /* per-128-lane mixed-sign */
simd256_packus_i16                                /* per-128-lane signed -> u8 */
simd256_sad_u8                                    /* 8-byte absolute-difference sums */
```

## Bitwise

```c
simd256_and_u8, simd256_or_u8, simd256_xor_u8,
simd256_andnot_u8, simd256_not_u8
/* andnot(a, b) == a & ~b */
```

## Shifts

```c
simd256_shl_{u16,i16,i32}(v, n)
simd256_shr_u16(v, n)
simd256_srl_{i16,i32}(v, n)   /* logical right shift of a signed pattern */
simd256_sra_{i16,i32}(v, n)   /* arithmetic right shift */
```

Unlike `ccsimd.h`, the 256-bit shifts take a runtime `int n`; the contract is
`0 <= n < element width`.  AVX2 uses the variable-count forms
(`_mm256_sll_epi16` etc.), NEON2 uses `vshlq_*` with a broadcast count.

## Compare / select / shuffle / reduce

```c
simd256_cmp_eq_{u8,i8,u16,i16,i32,i64,u64}
simd256_cmpgt_{u8,i8,u16,i16,i32}
simd256_select_{u8,i8,u16,i16,i32}
simd256_shuffle_u8
simd256_unpacklo_u8, simd256_unpackhi_u8
simd256_movemask_u8          /* uint32_t, one bit per byte, bit i = byte i MSB */
simd256_hsum_i32, simd256_hsum_f32
simd256_hsum_i64, simd256_hsum_u64, simd256_hsum_f64
```

`shuffle_u8`, `unpacklo_u8`, `unpackhi_u8`, `packus_i16`, `maddubs_u8`,
`madd_i16` and `sad_u8` are **per-128-lane**: each 128-bit half is processed
independently, matching the AVX2 256-bit instructions.  They are not 32-byte
global operations.  If you need a 32-byte lookup table, use
`simd256_shuffle_u8` twice; there is no 32-byte lookup operation yet.

## Runtime ISA detection

```c
int simd256_runtime_has_avx2(void);
int simd256_runtime_has_neon2(void);
```

These report CPU capability, not which backend the translation unit was
compiled with.  They cannot make a binary compiled with AVX2 safe on a CPU
without AVX2.

## Semantics and contracts

* **No scalar fallback.** `ccsimd2.h` is a compile error on scalar, x86
  without AVX2, and ARMv7.
* **Type layout and aliasing.** Every `simd256_v*` is 32 bytes and
  32-byte aligned; `sizeof`, `_Alignof` and the lane count are checked at
  compile time.  GCC/Clang builds mark the public typedefs `may_alias`, so a
  `simd256_v*` pointer may access an object of any type.  Prefer
  `simd256_load_*` / `simd256_store_*` over dereferencing a cast pointer.
* **Partial loads never read past `p[n-1]`; partial stores never write past
  `p[n-1]`.** `n` is an element count and is clamped to the lane count.
  Missing elements are zero-filled.  The half split is 16/16 for u8, 8/8 for
  u16 and 4/4 for i32/f32.
* **Aligned and streaming stores require 32-byte alignment.** x86 AVX2 faults
  on a misaligned aligned/streaming access; NEON2 does not check, but the
  contract is identical.  NEON2 streaming stores degrade to regular stores.
* **`select` is element-wise**, keyed off the element sign bit (bit 7/15/31).
  `cmpgt_u*` uses a sign-bit bias, matching `ccsimd.h`.
* **Integer arithmetic wraps**; `adds`/`subs` saturate.  `min`/`max` are
  integer-only.  f32/f64 provide only `add`/`sub`/`mul`/`hsum`; floating-point
  min/max is deliberately absent.  64-bit ordering comparisons are absent.
* **`sad_u8` returns `simd256_v64u_4`**: u64 lane 0/1 are the two 8-byte sums
  of the low 128-bit half, lane 2/3 those of the high half.
* **`hsum_f32` / `hsum_f64`** are defined as `hsum128(lo) + hsum128(hi)`.
  `hsum_i32` / `hsum_i64` / `hsum_u64` are modulo 2^32 / 2^64.
* **Shifts** accept a runtime count `0 <= n < width`.  The 128-bit layer's
  compile-time-immediate requirement does not apply here.
* **Bit reinterpretation (`simd256_as_*`)** is not part of the Phase 1
  surface; use `simd256_store_*` / `simd256_load_*` when crossing element
  types.
* **Lane access** is not part of the Phase 1 surface; use a 32-byte temporary
  array if a lane must be extracted.

## Performance classes

Measured on x86_64 with the Release `test2` binary (order-of-magnitude
indicators, no CPU pinning).  The 128-bit baseline is the SSE4.1 `test`
binary; ratios are per 32 bytes.

| Class | Operators | Contract |
|---|---|---|
| **A** | load/store, set1, add/sub/mul/min/max/abs/adds/subs, bitwise, shifts, cmp, avg, mulhi, hsum | NEON2 per-32B instruction count ≤2× AVX2; same-arch 256 vs 128 throughput ≥1.5× |
| **B** | select, shuffle_u8, unpack, packus, `sad_u8` (DotProd), `maddubs_u8` (I8MM) | ≤4×; documented |
| **C** | `maddubs_u8` / `sad_u8` on baseline NEON2; movemask_u8 | no ratio promise; NEON2 slow paths (estimated 5–10×) |

On AArch64, two optional NEON2 fast paths are selected at compile time:

- `sad_u8` uses `vdotq_u32` when `__ARM_FEATURE_DOTPROD` is defined.
- `maddubs_u8` uses `vusdotq_s32` when `__ARM_FEATURE_MATMUL_INT8` (I8MM)
  is defined.

These move both operators from C to B (estimated 2–4× vs AVX2).  Build with
`-march=armv8.2-a+dotprod+i8mm` (or an Armv8.6+ default) to enable them.
`movemask_u8` has no DotProd/I8MM equivalent and stays in C.

Measured x86_64 examples (256-bit `ns/vec`, 32 bytes):

| Operator | 256-bit | 128-bit per 32B | Ratio |
|---|---:|---:|---:|
| add_u8 | 0.34 | 0.63 | ~1.9× |
| mul_i16 | 0.51 | 0.97 | ~1.9× |
| shuffle_u8 | 0.30 | 0.61 | ~2.0× |
| movemask_u8 | 0.41 | 0.96 | ~2.3× |
| partial_load_u8(9) | 0.70–0.91 | 1.24 | ~1.4–1.8× |
| hsum_i32 | 0.81–1.18 | 1.39 | ~1.2–1.7× |

These numbers are from unpinned runs; partial/hsum vary across runs.  Use a
pinned, frequency-stable host for a hard gate.  The `add_u8` row now uses two
independent accumulators so it measures throughput rather than a single
dependency chain.

The `add_u8` row compares two different bench loops (the 128-bit loop issues
two adds per vector); treat it as an order-of-magnitude indicator.  NEON2
performance must be measured on real AArch64 hardware; qemu timings are not a
gate.

## Compiling

```sh
cc -std=c11 -O2 -mavx2 your_256bit_file.c        # x86_64
cc -std=c11 -O2 your_256bit_file.c               # AArch64 (NEON baseline)
```

MSVC x64 uses `/arch:AVX2`.  `ccsimd2.h` includes `ccsimd.h`; the 128-bit
layer remains the reference for the per-half semantics.

On AArch64, `-march=armv8.2-a+dotprod+i8mm` enables the optional `sad_u8`
and `maddubs_u8` fast paths.  `-march=armv8.5-a+sve2` additionally enables
the SVE partial load/store and streaming-store fast paths; they are used
only when the runtime vector length is at least 256 bits (`svcntb() >= 32`)
and fall back to NEON2 on VL=128 hardware.  The public types, ABI and
results are unchanged.  Define `SIMD256_NO_SVE` to compile them out.

## Tests

`test2.c` is independent from `test.c`:

```sh
make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test2 --no-bench
```

It covers load/store, set1, partial/guard-page, aligned/stream, the arithmetic
and bitwise operators, shifts, compare/select, shuffle/unpack, mixed-sign
operators, movemask and hsum.  `--no-bench` skips the micro-benchmarks.
`tools/check_api2.sh` compares the AVX2 and NEON2 `simd256_` symbol sets.

`ci-arm64.yml` builds `test2` with `-march=armv8.5-a+sve2` and runs it under
qemu with `-cpu max,sve-max-vq=2` (VL=256, SVE path) and `sve-max-vq=1`
(VL=128, NEON2 fallback).  qemu timings are not a performance gate.
