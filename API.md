# ccsimd API

All symbols carry the `simd_` prefix. Vector types are `typedef`s over the
native intrinsic types, so raw intrinsics remain usable as an escape hatch.
Every operation is implemented for the x86, NEON and scalar backends; CI
compares the public function and macro sets across all three.

## Types and lane counts

| Type | Elements | Lanes |
|---|---|---|
| `simd_v8u_16` / `simd_v8i_16` | u8 / i8 | 16 |
| `simd_v16u_8` / `simd_v16i_8` | u16 / i16 | 8 |
| `simd_v32i_4` | i32 | 4 |
| `simd_v32f_4` | f32 | 4 |

## Load / store

```c
/* unaligned, full width */
simd_load_u8,  simd_load_i8,  simd_load_u16, simd_load_i16,
simd_load_i32, simd_load_f32, simd_store_* (same set)

/* aligned: caller guarantees 16-byte alignment */
simd_load_*_aligned, simd_store_*_aligned, simd_is_aligned16(ptr)

/* partial: n <= lanes, missing elements zero-filled */
simd_load_{u8,u16,i32,f32}_partial, simd_store_*_partial
/* `_safe` aliases exist for every partial load */

/* broadcast */
simd_set1_{u8,i8,u16,i16,i32,f32}

/* non-temporal store (x86; regular store elsewhere) */
simd_store_*_stream, simd_stream_fence()
```

## Arithmetic

```c
simd_add_{u8,i8,u16,i16,i32,f32}    /* integers wrap */
simd_sub_{u8,i8,u16,i16,i32,f32}
simd_mul_{u16,i16,i32,f32}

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

simd_select_{u8,i8,u16,i16,i32}   /* mask ? a : b, keyed off element sign */
simd_shuffle_u8                   /* pshufb/tbl: bit 7 set -> zero lane */
simd_movemask_u8                  /* one bit per byte, MSB first */

simd_hsum_i32(simd_v32i_4)        /* horizontal sum -> int32_t */
simd_hsum_f32(simd_v32f_4)        /* horizontal sum -> float   */
```

## Lane access

```c
/* macro form: lane must be a compile-time constant on x86/NEON */
simd_get_{u8,u16,i32,f32},     simd_set_lane_{u8,u16,i32,f32}

/* `_var` forms accept a runtime lane on every backend */
simd_get_{u8,u16,i32,f32}_var, simd_set_lane_{u8,u16,i32,f32}_var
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
