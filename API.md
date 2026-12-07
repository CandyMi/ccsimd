# ccsimd API

All symbols carry the `simd_` prefix. Vector types are `typedef`s over the
native intrinsic types, so raw intrinsics remain usable as an escape hatch.
Every operation is implemented for the x86, NEON and scalar backends; CI
compares the public function and macro sets across all three.

The 256-bit layer lives in `ccsimd2.h` and is documented in
[API2.md](API2.md).

## Types and lane counts

| Type | Elements | Lanes |
|---|---|---|
| `simd_v8u_16` / `simd_v8i_16` | u8 / i8 | 16 |
| `simd_v16u_8` / `simd_v16i_8` | u16 / i16 | 8 |
| `simd_v32i_4` | i32 | 4 |
| `simd_v32f_4` | f32 | 4 |
| `simd_v64i_2` | i64 | 2 |
| `simd_v64u_2` | u64 | 2 |
| `simd_v64f_2` | f64 | 2 |

## Load / store

```c
/* unaligned, full width */
simd_load_u8,  simd_load_i8,  simd_load_u16, simd_load_i16,
simd_load_i32, simd_load_f32, simd_load_i64, simd_load_u64, simd_load_f64,
simd_store_* (same set)

/* aligned: caller guarantees 16-byte alignment */
simd_load_*_aligned, simd_store_*_aligned, simd_is_aligned16(ptr)

/* partial: n <= lanes, missing elements zero-filled */
simd_load_{u8,u16,i32,f32}_partial, simd_store_*_partial
/* `_safe` aliases exist for every partial load */

/* broadcast */
simd_set1_{u8,i8,u16,i16,i32,f32,i64,u64,f64}

/* non-temporal store (x86; regular store elsewhere) */
simd_store_*_stream, simd_stream_fence()
```

## Arithmetic

```c
simd_add_{u8,i8,u16,i16,i32,f32}    /* integers wrap */
simd_sub_{u8,i8,u16,i16,i32,f32}
simd_mul_{u16,i16,i32,f32}
simd_mulhi_u16                      /* (a * b) >> 16, unsigned */
simd_avg_u8                         /* rounded average: (a + b + 1) >> 1 */
simd_sad_u8                         /* 8-byte absolute-difference sums */
simd_madd_i16                       /* adjacent i16 products -> i32 lanes */
simd_add_i64                        /* two i64 lanes, wrap modulo 2^64 */
simd_add_u64, simd_sub_u64          /* two u64 lanes, wrap modulo 2^64 */
simd_add_f64, simd_sub_f64, simd_mul_f64 /* IEEE-754 double lanes */

simd_adds_{u8,i8,u16,i16}           /* saturating */
simd_subs_{u8,i8,u16,i16}
simd_abs_{i8,i16,i32}               /* INT_MIN maps to itself */

simd_min_{u8,i8,u16,i16,i32}
simd_max_{u8,i8,u16,i16,i32}
```

## Bitwise (128-bit, element-type independent)

```c
simd_and_u8, simd_or_u8, simd_xor_u8, simd_andnot_u8, simd_not_u8
/* andnot(a, b) == a & ~b */
```

## Shifts (count must be a compile-time constant)

```c
simd_shl_u16(v, n)   simd_shl_i16(v, n)   simd_shl_i32(v, n)
simd_shr_u16(v, n)                       /* logical  */
simd_srl_i16(v, n)   simd_srl_i32(v, n)  /* logical, signed bit pattern */
simd_sra_i16(v, n)   simd_sra_i32(v, n)  /* arithmetic */
```

## Compare / select / shuffle / reduce

```c
simd_cmp_eq_{u8,i8,u16,i16,i32}   /* true lane = all-ones */
simd_cmp_eq_{i64,u64}             /* true lane = all-ones */
simd_cmpgt_{u8,i8,u16,i16,i32}    /* true lane = all-ones; u* unsigned, i* signed */

simd_select_{u8,i8,u16,i16,i32}   /* mask ? a : b, keyed off element sign */
simd_shuffle_u8                   /* pshufb/tbl: bit 7 set -> zero lane */
simd_unpacklo_u8, simd_unpackhi_u8 /* interleave low/high 8 bytes of a and b */
simd_movemask_u8                  /* one bit per byte, MSB first */

simd_hsum_i32(simd_v32i_4)        /* horizontal sum -> int32_t */
simd_hsum_f32(simd_v32f_4)        /* horizontal sum -> float   */
simd_hsum_i64(simd_v64i_2)        /* horizontal sum -> int64_t */
simd_hsum_u64(simd_v64u_2)        /* horizontal sum -> uint64_t */
simd_hsum_f64(simd_v64f_2)        /* horizontal sum -> double */
```

## Mixed-sign byte operations

```c
simd_maddubs_u8(simd_v8u_16 a, simd_v8i_16 b)  /* a unsigned * b signed,
                                                  adjacent pairs summed and
                                                  saturated into int16 */
simd_packus_i16(simd_v16i_8 a, simd_v16i_8 b)  /* saturate signed int16 to
                                                  uint8; low half from a,
                                                  high half from b */
```

## Bit reinterpretation

```c
/* The 128 bits are unchanged; only the element type changes. */
simd_as_u8_i8,   simd_as_i8_u8
simd_as_u8_u16,  simd_as_u16_u8
simd_as_u8_i16,  simd_as_i16_u8
simd_as_u8_i32,  simd_as_i32_u8
simd_as_u8_f32,  simd_as_f32_u8
simd_as_u8_i64,  simd_as_i64_u8
simd_as_u16_i64, simd_as_i64_u16
simd_as_u64_u8,  simd_as_u8_u64
simd_as_u64_i64, simd_as_i64_u64
simd_as_f64_u8,  simd_as_u8_f64
simd_as_f64_u64, simd_as_u64_f64
simd_as_f64_i64, simd_as_i64_f64
simd_as_f64_f32, simd_as_f32_f64
```

## Lane access

```c
/* macro form: lane must be a compile-time constant on x86/NEON */
simd_get_{u8,u16,i32,f32,u64,f64},     simd_set_lane_{u8,u16,i32,f32,u64,f64}

/* `_var` forms accept a runtime lane on every backend */
simd_get_{u8,u16,i32,f32,u64,f64}_var, simd_set_lane_{u8,u16,i32,f32,u64,f64}_var
```

## Runtime ISA detection

```c
int simd_runtime_has_sse41(void);  /* x86: CPUID / __builtin_cpu_supports */
int simd_runtime_has_neon(void);   /* ARM: 1 when the compiler advertises NEON */
```

These report CPU capability, not which backend this translation unit was
compiled with; they stay useful in a scalar build.

## Semantics and contracts

* **Partial loads never read past `p[n-1]`** on any backend, so a short
  buffer is always safe. `n` is clamped to the lane count; `n == lanes` takes
  the full-width fast path. This is checked against a `PROT_NONE` guard page
  in the test suite.
* **Aligned and streaming stores require 16-byte alignment** on x86
  (`movaps` / `movntdq` fault otherwise). Caller responsibility.
* **`select` is element-wise**: the sign bit of each element (bit 7 for i8/u8,
  bit 15 for i16/u16, bit 31 for i32) chooses between `a` and `b`. Non-full-word
  masks behave identically on x86, NEON and scalar.
* **`cmpgt` writes all-ones on true lanes.** The `u*` variants compare as
  unsigned (`_mm_cmpgt_epi*` with a sign-bit bias on x86, `vcgtq_u*` on NEON);
  the `i*` variants compare as signed. The resulting mask feeds `select` and
  `movemask` unchanged.
* **`mulhi_u16` returns the high 16 bits** of the unsigned 32-bit product
  `(uint32_t)a * b`.
* **`avg_u8` rounds up**: `(a + b + 1) >> 1`, matching `PAVGB`/`VRHADD`.
* **`maddubs_u8`** treats `a` as unsigned and `b` as signed, multiplies
  corresponding bytes, adds adjacent pairs, and saturates each result to
  `int16`. **`packus_i16`** saturates signed `int16` values to `uint8`
  (negative -> 0, >255 -> 255), writing `a` to bytes 0-7 and `b` to 8-15.
* **`unpacklo_u8`/`unpackhi_u8`** follow the `_mm_unpacklo_epi8` layout:
  `[a0,b0,a1,b1,...]` for the low half and `[a8,b8,a9,b9,...]` for the high
  half.
* **Bit reinterpretation keeps the 128 bits unchanged.** `simd_as_<to>_<from>`
  is a no-op on x86, `vreinterpretq_*` on NEON and `memcpy` on scalar; no
  zero/sign extension happens. It is the glue for code that carries a `u8`
  bit container into element-typed arithmetic.
* **`sad_u8`** writes the two 8-byte absolute-difference sums into u16 lanes
  0 and 4 (the x86 `PSADBW` layout); all other lanes are zero.
* **`madd_i16`** multiplies adjacent signed 16-bit pairs and adds each pair
  into a 32-bit lane, wrapping like `PMADDWD`.
* **`add_i64`** adds 64-bit lanes modulo 2^64; **`hsum_i64`** returns the
  modulo-2^64 sum of both lanes as `int64_t`. **`add_u64`/`sub_u64`** use the
  same modulo-2^64 rule and **`hsum_u64`** returns `uint64_t`.
* **f64 arithmetic** is IEEE-754 `+`, `-`, `*`; `hsum_f64` adds the two lanes
  in order (`lane0 + lane1`). No floating-point min/max or ordering compare is
  provided.
* **`cmp_eq_i64`/`cmp_eq_u64`** write all-ones on equal lanes. 64-bit ordering
  comparisons are deliberately absent (SSE4.1 has no signed 64-bit compare;
  a slow emulation is worse than leaving it out).
* 64-bit integer and f64 types provide unaligned full-width load/store, set1,
  lane access and the listed arithmetic; they do not provide the
  partial/aligned/stream families of the 8/16/32-bit types.
* **Integer arithmetic wraps** (two's complement) unless the name contains
  `adds`/`subs` (saturating).
* `simd_abs_*` of `INT_MIN` returns `INT_MIN`, matching x86 `PABS*` and
  AArch64 `VABS`.
* `simd_shuffle_u8` follows SSE `pshufb`: indices with bit 7 set produce zero.
* `min`/`max` are integer-only. Floating-point min/max is deliberately absent
  because x86 `minps` and AArch64 `fmin` disagree on NaN and signed zero.
* Shift counts must be below the element width; the count is encoded as an
  immediate on x86/NEON.

## Compiling

The backend is selected at compile time from the target macros the compiler
already defines:

| Backend | Requires |
|---|---|
| x86 | SSE4.1+ (`-msse4.1`, or MSVC `/arch:AVX` or newer) |
| ARM | AArch64 NEON (baseline on ARM64; ARMv7 falls back to scalar) |
| scalar | portable reference; define `CCSIMD_FORCE_SCALAR` to force it |

MSVC has no `/arch:SSE4.1`; pass `/arch:AVX` or newer so the x86 backend is
enabled. There is no runtime dispatch inside the header.
