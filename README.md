# ccsimd — portable 128-bit SIMD semantic layer

A single-header C11 SIMD wrapper. One source, three backends:

| Backend | Requires |
|---|---|
| x86 | SSE4.1+ (`-msse4.1`, or MSVC `/arch:AVX` or newer) |
| ARM | AArch64 NEON (baseline on ARM64; ARMv7 falls back to scalar) |
| scalar | portable reference, used for differential testing |

The backend is selected at compile time from the target macros the compiler
already defines. There is no runtime dispatch inside the library: compile for
the ISA you will run on. Define `CCSIMD_FORCE_SCALAR` before including the
header to force the portable path.

If you need one binary that runs on machines without SSE4.1, ship two
translation units (one built with `-msse4.1`, one with `CCSIMD_FORCE_SCALAR`)
and use `simd_runtime_has_sse41()` / `simd_runtime_has_neon()` to pick the
entry points at start-up. This mirrors the runtime-detection pattern used by
the lula codecs (`__builtin_cpu_supports` on GCC/Clang, `__cpuid` on MSVC).

## Build and test

Requirements: `premake5` (5.0.0-beta2 or newer) and a C11 compiler.

```sh
# Linux / FreeBSD / MinGW / clang: GNU makefiles
premake5 gmake

# Windows MSVC: Visual Studio 2022 solution
premake5 vs2022
```

Then build one configuration/platform pair (`Release`, `Debug`, `Asan`,
`Scalar` × `x86`, `x86_64`, `ARM64`):

```sh
# Linux / FreeBSD (FreeBSD needs devel/gmake)
make -C build config=release_x86_64
./bin/Release_x86_64/ccsimd-test

# Windows
msbuild build\ccsimd.sln /p:Configuration=Release /p:Platform=x64
bin\Release_x86_64\ccsimd-test.exe
```

The generated make configuration names are `<config>_<platform>`, e.g.
`release_x86_64`, `debug_arm64`, `asan_x86_64`. On Windows the platforms are
`Win32`, `x64` and `ARM64`.

Toolchains:

| Host | Command |
|---|---|
| Linux gcc | `premake5 --cc=gcc gmake` |
| Linux clang | `premake5 --cc=clang gmake` |
| FreeBSD clang | `premake5 gmake` then `gmake -C build ...` |
| Windows MSVC | `premake5 vs2022` then `msbuild ...` |
| Windows MinGW | `premake5 --cc=mingw gmake` |
| Windows clang | `premake5 --cc=clang gmake` |

The test binary runs differential correctness tests against scalar reference
implementations, plus boundary tests, then prints a micro-benchmark table. It
exits non-zero if any correctness check fails.

CI covers the OS × architecture matrix (no macOS):

| OS | x86 | x86_64 | ARM64 |
|---|---|---|---|
| Windows | MSVC Win32 | MSVC x64, MinGW, clang | MSVC ARM64 (compile only) |
| Ubuntu | — | gcc, clang, ASan+UBSan | cross gcc + qemu |
| FreeBSD | — | clang | — |


## API

All symbols carry the `simd_` prefix; vector types are `typedef`s over the
native intrinsic types, so raw intrinsics remain usable as an escape hatch.

### Types and lane counts

| Type | Elements | Lanes |
|---|---|---|
| `simd_v8u_16` / `simd_v8i_16` | u8 / i8 | 16 |
| `simd_v16u_8` / `simd_v16i_8` | u16 / i16 | 8 |
| `simd_v32i_4` | i32 | 4 |
| `simd_v32f_4` | f32 | 4 |

### Load / store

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

### Arithmetic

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

### Bitwise (128-bit, element-type independent)

```c
simd_and_u8, simd_or_u8, simd_xor_u8, simd_andnot_u8, simd_not_u8
/* andnot(a, b) == a & ~b */
```

### Shifts (count must be a compile-time constant)

```c
simd_shl_u16(v, n)   simd_shl_i16(v, n)   simd_shl_i32(v, n)
simd_shr_u16(v, n)                       /* logical  */
simd_srl_i16(v, n)   simd_srl_i32(v, n)  /* logical, signed bit pattern */
simd_sra_i16(v, n)   simd_sra_i32(v, n)  /* arithmetic */
```

### Compare / select / shuffle / reduce

```c
simd_cmp_eq_{u8,i8,u16,i16,i32}   /* true lane = all-ones */

simd_select_{u8,i8,u16,i16,i32}   /* mask ? a : b, keyed off element sign */
simd_shuffle_u8                   /* pshufb/tbl: bit 7 set -> zero lane */
simd_movemask_u8                  /* one bit per byte, MSB first */

simd_hsum_i32(simd_v32i_4)        /* horizontal sum -> int32_t */
simd_hsum_f32(simd_v32f_4)        /* horizontal sum -> float   */
```

### Lane access

```c
/* macro form: lane must be a compile-time constant on x86/NEON */
simd_get_{u8,u16,i32,f32},     simd_set_lane_{u8,u16,i32,f32}

/* `_var` forms accept a runtime lane on every backend */
simd_get_{u8,u16,i32,f32}_var, simd_set_lane_{u8,u16,i32,f32}_var
```

### Runtime ISA detection

```c
int simd_runtime_has_sse41(void);  /* x86: CPUID / __builtin_cpu_supports */
int simd_runtime_has_neon(void);   /* ARM: 1 when the compiler advertises NEON */
```

These report CPU capability, not which backend this translation unit was
compiled with; they stay useful in a scalar build.

## Semantics worth knowing

* **Partial loads never read past `p[n-1]`** on any backend, so a short
  buffer is always safe. `n` is clamped to the lane count; `n == lanes` takes
  the full-width fast path.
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

## Performance

Build and run the Release and Scalar binaries to compare the tables:

```sh
premake5 gmake
make -C build config=release_x86_64 && ./bin/Release_x86_64/ccsimd-test
make -C build config=scalar_x86_64  && ./bin/Scalar_x86_64/ccsimd-test
```

On an Intel i7-5557U (3.1 GHz, `-O2 -msse4.1`), representative numbers are:

| operation | ns/vector | ns/element |
|---|---:|---:|
| add_u8 | 0.37 | 0.023 |
| sub_u8 | 0.34 | 0.021 |
| minmax_u8 | 0.63 | 0.039 |
| bitwise_u8 | 0.35 | 0.022 |
| satadd_u8 | 0.33 | 0.021 |
| mul_u16 | 0.65 | 0.081 |
| add_f32 | 0.95 | 0.237 |
| hsum_i32 | 1.00 | 0.249 |
| shuffle_u8 | 0.44 | 0.027 |
| movemask_u8 | 1.41 | 0.088 |
| load_partial9_u8 | 7.31 | 0.457 |

These are order-of-magnitude indicators (no CPU pinning or frequency
control), not cycle-accurate measurements. Partial loads take a safe
copy-through-a-temporary path for `n < lanes`; that is the price of never
reading past the caller's buffer. Note that a scalar build can be
auto-vectorized by the compiler, so an operation-level micro-benchmark does
not always translate into an end-to-end speed-up — measure your own hot loop.

## Limitations

* Fixed 128-bit width; no AVX2/AVX-512 or SVE paths.
* No runtime dispatch inside the header (see the two-TU pattern above).
* MSVC x64 compiles for SSE2 by default; pass `/arch:AVX` or newer to enable
  the x86 backend, otherwise the header selects the scalar path (and warns).
* ARMv7 NEON lacks `vqtbl1q_u8`, so 32-bit ARM also uses the scalar path.
* `min`/`max` and saturating arithmetic are integer-only.

## License

BSD 3-Clause — see [LICENSE](LICENSE).
