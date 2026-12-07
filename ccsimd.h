/*
**  LICENSE: BSD
**  Author: CandyMi[https://github.com/candymi]
**
** ccsimd.h — A portable SIMD semantic layer over x86 (SSE4.1+) and ARM (NEON
** on AArch64), written in plain C with no per-architecture source changes.
**
** ============================================================================
** OVERVIEW
** ============================================================================
**
** A thin, header-only abstraction that maps a fixed set of 128-bit vector
** operations onto the native intrinsics of the target architecture:
**
**   x86    SSE4.1+  (__m128i / __m128 via <immintrin.h>)
**   ARM    NEON     (uint8x16_t / int32x4_t / float32x4_t via <arm_neon.h>)
**          AArch64 only — ARMv7 NEON (which lacks vqtbl1q_u8) falls back to
**          the scalar path.
**   scalar  portable reference implementation, used for functional
**          differential testing only — never performance.
**
** The header selects the backend at compile time from the target macros
** already defined by the compiler.  There is NO runtime dispatch: for a
** given target architecture the semantics are guaranteed correct, but the
** caller must compile for the ISA they intend to run on.
**
** To force the scalar fallback for differential testing, define
** CCSIMD_FORCE_SCALAR before including this header.  A compile-time
** warning will be emitted to remind you that performance is not the goal.
**
** Design constraints:
**
**   • Pure C interface: no namespace, no using, no constexpr, no templates,
**     no function overloading.  Every symbol carries the `simd_` prefix;
**     types are `typedef`s, constants are `#define`s.
**   • Function overloading is NOT used to distinguish vector types (Clang
**     treats `__m128i` as an opaque type and cannot overload on it).  Instead
**     the type is encoded in the function name suffix:
**     simd_add_u8 / simd_add_i16 / simd_add_f32 ...
**   • Escape hatch: vector types are `typedef`s over the raw intrinsic types,
**     so callers can drop down to raw intrinsics inside an architecture
**     macro block when needed.
**
** ============================================================================
** QUICK START
** ============================================================================
**
**   #include "ccsimd.h"
**
**   // 16 bytes of u8: load, add, store
**   uint8_t a[16], b[16], c[16];
**   simd_v8u_16 va = simd_load_u8(a);
**   simd_v8u_16 vb = simd_load_u8(b);
**   simd_v8u_16 vc = simd_add_u8(va, vb);
**   simd_store_u8(c, vc);
**
**   // compare-and-select: mask ? a : b
**   simd_v32i_4 mx = simd_cmp_eq_i32(va_i, vb_i);
**   simd_v32i_4 out = simd_select_i32(mx, yes, no);
**
** Compile with the ISA flag of the target, e.g.:
**
**   gcc -msse4.1   ...        # x86
**   clang -mneon   ...        # ARM
**
** ============================================================================
** PORTABILITY
** ============================================================================
**
**   Language    C11,  C++17 (extern "C" guarded)
**   Compilers   MSVC 2019+,  GCC 9+,  Clang 10+,  ICX 2024+
**   Arch        x86 (SSE4.1+),  ARMv8 (NEON),  scalar fallback
**   OS          Windows / Linux / macOS / FreeBSD (OS concerns live outside
**               this header)
**
**   Not supported:
**     • ICC Classic (EOL) — use ICX (oneAPI 2024+).
**     • armcc (ARM Compiler 5) — ACLE support is incomplete; use armclang.
**
**   Architecture detection keys off the compiler-provided target macros:
**   __SSE4_1__ (GCC/Clang) or __AVX__ (MSVC, i.e. /arch:AVX or newer) for
**   x86; __ARM_NEON/__ARM_NEON__ with __aarch64__ or __ARM_ARCH >= 8 for ARM.
**   MSVC x64 compiles for SSE2 by default and therefore lands on the scalar
**   path unless /arch:AVX or newer is passed.
**   No runtime CPUID / auxv probing is performed.
**
** ============================================================================
*/
#ifndef CCSIMD_H
#define CCSIMD_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================
 * Compiler detection
 * ============================================================ */
#if defined(__INTEL_LLVM_COMPILER)
#define SIMD_COMPILER_ICX 1
#elif defined(__INTEL_COMPILER)
#error "ICC Classic is EOL and not supported. Use ICX (oneAPI 2024+)."
#endif

#if defined(_MSC_VER)
#define SIMD_COMPILER_MSVC 1
#elif defined(__clang__)
#define SIMD_COMPILER_CLANG 1
#elif defined(__GNUC__)
#define SIMD_COMPILER_GCC 1
#endif

#if defined(__ARMCC_VERSION) && !defined(__clang__)
#error "armcc (ARM Compiler 5) has incomplete ACLE support. Use armclang."
#endif

/* ============================================================
 * Architecture detection and intrinsic header inclusion
 * ============================================================ */
#if defined(CCSIMD_FORCE_SCALAR)
#define SIMD_ARCH_SCALAR 1
#elif defined(__SSE4_1__) || (defined(_MSC_VER) && defined(__AVX__))
#define SIMD_ARCH_X86 1
#include <immintrin.h>
#elif (defined(_MSC_VER) && defined(_M_ARM64)) || \
      ((defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
       (defined(__aarch64__) || (defined(__ARM_ARCH) && __ARM_ARCH >= 8)))
#define SIMD_ARCH_NEON 1
#include <arm_neon.h>
#else
#define SIMD_ARCH_SCALAR 1
#endif

#if defined(SIMD_ARCH_SCALAR)
#if defined(_MSC_VER)
#pragma message("ccsimd.h: scalar fallback active (SIMD backends unavailable or CCSIMD_FORCE_SCALAR defined). Correctness-only path.")
#else
#warning "ccsimd.h: scalar fallback active (SIMD backends unavailable or CCSIMD_FORCE_SCALAR defined). Correctness-only path."
#endif
#endif

/* Lane counts: compile-time constants (128-bit fixed width only). */
#define SIMD_LANES_U8  16
#define SIMD_LANES_U16 8
#define SIMD_LANES_I32 4
#define SIMD_LANES_F32 4
#define SIMD_LANES_I64 2
#define SIMD_LANES_U64 2
#define SIMD_LANES_F64 2

/* ============================================================
 * Vector type typedefs
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
typedef __m128i simd_v8u_16;
typedef __m128i simd_v8i_16;
typedef __m128i simd_v16u_8;
typedef __m128i simd_v16i_8;
typedef __m128i simd_v32i_4;
typedef __m128  simd_v32f_4;
typedef __m128i simd_v64i_2;
typedef __m128i simd_v64u_2;
typedef __m128d simd_v64f_2;
#elif defined(SIMD_ARCH_NEON)
typedef uint8x16_t  simd_v8u_16;
typedef int8x16_t   simd_v8i_16;
typedef uint16x8_t  simd_v16u_8;
typedef int16x8_t   simd_v16i_8;
typedef int32x4_t   simd_v32i_4;
typedef float32x4_t simd_v32f_4;
typedef int64x2_t   simd_v64i_2;
typedef uint64x2_t  simd_v64u_2;
typedef float64x2_t simd_v64f_2;
#else
typedef struct { uint8_t  d[SIMD_LANES_U8];  } simd_v8u_16;
typedef struct { int8_t   d[SIMD_LANES_U8];  } simd_v8i_16;
typedef struct { uint16_t d[SIMD_LANES_U16]; } simd_v16u_8;
typedef struct { int16_t  d[SIMD_LANES_U16]; } simd_v16i_8;
typedef struct { int32_t  d[SIMD_LANES_I32]; } simd_v32i_4;
typedef struct { float    d[SIMD_LANES_F32]; } simd_v32f_4;
typedef struct { int64_t  d[SIMD_LANES_I64]; } simd_v64i_2;
typedef struct { uint64_t d[SIMD_LANES_U64]; } simd_v64u_2;
typedef struct { double   d[SIMD_LANES_F64]; } simd_v64f_2;
#endif

#if defined(__cplusplus)
static_assert(sizeof(simd_v8u_16) == 16, "ccsimd: vector type must be 16 bytes");
static_assert(sizeof(simd_v64i_2) == 16, "ccsimd: 64-bit vector type must be 16 bytes");
static_assert(sizeof(simd_v64u_2) == 16, "ccsimd: u64 vector type must be 16 bytes");
static_assert(sizeof(simd_v64f_2) == 16, "ccsimd: f64 vector type must be 16 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(simd_v8u_16) == 16, "ccsimd: vector type must be 16 bytes");
_Static_assert(sizeof(simd_v64i_2) == 16, "ccsimd: 64-bit vector type must be 16 bytes");
_Static_assert(sizeof(simd_v64u_2) == 16, "ccsimd: u64 vector type must be 16 bytes");
_Static_assert(sizeof(simd_v64f_2) == 16, "ccsimd: f64 vector type must be 16 bytes");
#endif

/* ============================================================
 * Bit reinterpretation (container casts)
 *
 * The 128 bits are unchanged; only the element type seen by the
 * caller changes.  Naming is `simd_as_<to>_<from>`.  These are the
 * glue for algorithms that use a u8 vector as a generic bit
 * container and then hand it to element-typed arithmetic.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_as_u8_i8  (simd_v8i_16 v){ return v; }
static inline simd_v8i_16 simd_as_i8_u8  (simd_v8u_16 v){ return v; }
static inline simd_v8u_16 simd_as_u8_u16 (simd_v16u_8 v){ return v; }
static inline simd_v16u_8 simd_as_u16_u8 (simd_v8u_16 v){ return v; }
static inline simd_v8u_16 simd_as_u8_i16 (simd_v16i_8 v){ return v; }
static inline simd_v16i_8 simd_as_i16_u8 (simd_v8u_16 v){ return v; }
static inline simd_v8u_16 simd_as_u8_i32 (simd_v32i_4 v){ return v; }
static inline simd_v32i_4 simd_as_i32_u8 (simd_v8u_16 v){ return v; }
static inline simd_v8u_16 simd_as_u8_f32 (simd_v32f_4 v){ return _mm_castps_si128(v); }
static inline simd_v32f_4 simd_as_f32_u8 (simd_v8u_16 v){ return _mm_castsi128_ps(v); }
static inline simd_v8u_16 simd_as_u8_i64 (simd_v64i_2 v){ return v; }
static inline simd_v64i_2 simd_as_i64_u8 (simd_v8u_16 v){ return v; }
static inline simd_v16u_8 simd_as_u16_i64(simd_v64i_2 v){ return v; }
static inline simd_v64i_2 simd_as_i64_u16(simd_v16u_8 v){ return v; }
static inline simd_v64u_2 simd_as_u64_u8 (simd_v8u_16 v){ return v; }
static inline simd_v8u_16 simd_as_u8_u64 (simd_v64u_2 v){ return v; }
static inline simd_v64u_2 simd_as_u64_i64(simd_v64i_2 v){ return v; }
static inline simd_v64i_2 simd_as_i64_u64(simd_v64u_2 v){ return v; }
static inline simd_v64f_2 simd_as_f64_u8 (simd_v8u_16 v){ return _mm_castsi128_pd(v); }
static inline simd_v8u_16 simd_as_u8_f64 (simd_v64f_2 v){ return _mm_castpd_si128(v); }
static inline simd_v64f_2 simd_as_f64_u64(simd_v64u_2 v){ return _mm_castsi128_pd(v); }
static inline simd_v64u_2 simd_as_u64_f64(simd_v64f_2 v){ return _mm_castpd_si128(v); }
static inline simd_v64f_2 simd_as_f64_i64(simd_v64i_2 v){ return _mm_castsi128_pd(v); }
static inline simd_v64i_2 simd_as_i64_f64(simd_v64f_2 v){ return _mm_castpd_si128(v); }
static inline simd_v64f_2 simd_as_f64_f32(simd_v32f_4 v){ return _mm_castps_pd(v); }
static inline simd_v32f_4 simd_as_f32_f64(simd_v64f_2 v){ return _mm_castpd_ps(v); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_as_u8_i8  (simd_v8i_16 v){ return vreinterpretq_u8_s8(v); }
static inline simd_v8i_16 simd_as_i8_u8  (simd_v8u_16 v){ return vreinterpretq_s8_u8(v); }
static inline simd_v8u_16 simd_as_u8_u16 (simd_v16u_8 v){ return vreinterpretq_u8_u16(v); }
static inline simd_v16u_8 simd_as_u16_u8 (simd_v8u_16 v){ return vreinterpretq_u16_u8(v); }
static inline simd_v8u_16 simd_as_u8_i16 (simd_v16i_8 v){ return vreinterpretq_u8_s16(v); }
static inline simd_v16i_8 simd_as_i16_u8 (simd_v8u_16 v){ return vreinterpretq_s16_u8(v); }
static inline simd_v8u_16 simd_as_u8_i32 (simd_v32i_4 v){ return vreinterpretq_u8_s32(v); }
static inline simd_v32i_4 simd_as_i32_u8 (simd_v8u_16 v){ return vreinterpretq_s32_u8(v); }
static inline simd_v8u_16 simd_as_u8_f32 (simd_v32f_4 v){ return vreinterpretq_u8_f32(v); }
static inline simd_v32f_4 simd_as_f32_u8 (simd_v8u_16 v){ return vreinterpretq_f32_u8(v); }
static inline simd_v8u_16 simd_as_u8_i64 (simd_v64i_2 v){ return vreinterpretq_u8_s64(v); }
static inline simd_v64i_2 simd_as_i64_u8 (simd_v8u_16 v){ return vreinterpretq_s64_u8(v); }
static inline simd_v16u_8 simd_as_u16_i64(simd_v64i_2 v){ return vreinterpretq_u16_s64(v); }
static inline simd_v64i_2 simd_as_i64_u16(simd_v16u_8 v){ return vreinterpretq_s64_u16(v); }
static inline simd_v64u_2 simd_as_u64_u8 (simd_v8u_16 v){ return vreinterpretq_u64_u8(v); }
static inline simd_v8u_16 simd_as_u8_u64 (simd_v64u_2 v){ return vreinterpretq_u8_u64(v); }
static inline simd_v64u_2 simd_as_u64_i64(simd_v64i_2 v){ return vreinterpretq_u64_s64(v); }
static inline simd_v64i_2 simd_as_i64_u64(simd_v64u_2 v){ return vreinterpretq_s64_u64(v); }
static inline simd_v64f_2 simd_as_f64_u8 (simd_v8u_16 v){ return vreinterpretq_f64_u8(v); }
static inline simd_v8u_16 simd_as_u8_f64 (simd_v64f_2 v){ return vreinterpretq_u8_f64(v); }
static inline simd_v64f_2 simd_as_f64_u64(simd_v64u_2 v){ return vreinterpretq_f64_u64(v); }
static inline simd_v64u_2 simd_as_u64_f64(simd_v64f_2 v){ return vreinterpretq_u64_f64(v); }
static inline simd_v64f_2 simd_as_f64_i64(simd_v64i_2 v){ return vreinterpretq_f64_s64(v); }
static inline simd_v64i_2 simd_as_i64_f64(simd_v64f_2 v){ return vreinterpretq_s64_f64(v); }
static inline simd_v64f_2 simd_as_f64_f32(simd_v32f_4 v){ return vreinterpretq_f64_f32(v); }
static inline simd_v32f_4 simd_as_f32_f64(simd_v64f_2 v){ return vreinterpretq_f32_f64(v); }

#else
static inline simd_v8u_16 simd_as_u8_i8  (simd_v8i_16 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8i_16 simd_as_i8_u8  (simd_v8u_16 v){ simd_v8i_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_u16 (simd_v16u_8 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v16u_8 simd_as_u16_u8 (simd_v8u_16 v){ simd_v16u_8 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_i16 (simd_v16i_8 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v16i_8 simd_as_i16_u8 (simd_v8u_16 v){ simd_v16i_8 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_i32 (simd_v32i_4 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v32i_4 simd_as_i32_u8 (simd_v8u_16 v){ simd_v32i_4 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_f32 (simd_v32f_4 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v32f_4 simd_as_f32_u8 (simd_v8u_16 v){ simd_v32f_4 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_i64 (simd_v64i_2 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64i_2 simd_as_i64_u8 (simd_v8u_16 v){ simd_v64i_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v16u_8 simd_as_u16_i64(simd_v64i_2 v){ simd_v16u_8 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64i_2 simd_as_i64_u16(simd_v16u_8 v){ simd_v64i_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64u_2 simd_as_u64_u8 (simd_v8u_16 v){ simd_v64u_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_u64 (simd_v64u_2 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64u_2 simd_as_u64_i64(simd_v64i_2 v){ simd_v64u_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64i_2 simd_as_i64_u64(simd_v64u_2 v){ simd_v64i_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64f_2 simd_as_f64_u8 (simd_v8u_16 v){ simd_v64f_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v8u_16 simd_as_u8_f64 (simd_v64f_2 v){ simd_v8u_16 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64f_2 simd_as_f64_u64(simd_v64u_2 v){ simd_v64f_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64u_2 simd_as_u64_f64(simd_v64f_2 v){ simd_v64u_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64f_2 simd_as_f64_i64(simd_v64i_2 v){ simd_v64f_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64i_2 simd_as_i64_f64(simd_v64f_2 v){ simd_v64i_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v64f_2 simd_as_f64_f32(simd_v32f_4 v){ simd_v64f_2 r; memcpy(&r, &v, sizeof r); return r; }
static inline simd_v32f_4 simd_as_f32_f64(simd_v64f_2 v){ simd_v32f_4 r; memcpy(&r, &v, sizeof r); return r; }
#endif

/* ============================================================
 * Load / store (unaligned, full width)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_load_u8(const uint8_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v8i_16 simd_load_i8(const int8_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v16i_8 simd_load_i16(const int16_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v32i_4 simd_load_i32(const int32_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v32f_4 simd_load_f32(const float* p){ return _mm_loadu_ps(p); }

static inline void simd_store_u8(uint8_t* p, simd_v8u_16 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i8(int8_t* p, simd_v8i_16 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i16(int16_t* p, simd_v16i_8 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i32(int32_t* p, simd_v32i_4 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_f32(float* p, simd_v32f_4 v){ _mm_storeu_ps(p, v); }
static inline simd_v64i_2 simd_load_i64(const int64_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline void simd_store_i64(int64_t* p, simd_v64i_2 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline simd_v64u_2 simd_load_u64(const uint64_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline void simd_store_u64(uint64_t* p, simd_v64u_2 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline simd_v64f_2 simd_load_f64(const double* p){ return _mm_loadu_pd(p); }
static inline void simd_store_f64(double* p, simd_v64f_2 v){ _mm_storeu_pd(p, v); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_load_u8(const uint8_t* p){ return vld1q_u8(p); }
static inline simd_v8i_16 simd_load_i8(const int8_t* p){ return vld1q_s8(p); }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ return vld1q_u16(p); }
static inline simd_v16i_8 simd_load_i16(const int16_t* p){ return vld1q_s16(p); }
static inline simd_v32i_4 simd_load_i32(const int32_t* p){ return vld1q_s32(p); }
static inline simd_v32f_4 simd_load_f32(const float* p){ return vld1q_f32(p); }

static inline void simd_store_u8(uint8_t* p, simd_v8u_16 v){ vst1q_u8(p, v); }
static inline void simd_store_i8(int8_t* p, simd_v8i_16 v){ vst1q_s8(p, v); }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ vst1q_u16(p, v); }
static inline void simd_store_i16(int16_t* p, simd_v16i_8 v){ vst1q_s16(p, v); }
static inline void simd_store_i32(int32_t* p, simd_v32i_4 v){ vst1q_s32(p, v); }
static inline void simd_store_f32(float* p, simd_v32f_4 v){ vst1q_f32(p, v); }
static inline simd_v64i_2 simd_load_i64(const int64_t* p){ return vld1q_s64(p); }
static inline void simd_store_i64(int64_t* p, simd_v64i_2 v){ vst1q_s64(p, v); }
static inline simd_v64u_2 simd_load_u64(const uint64_t* p){ return vld1q_u64(p); }
static inline void simd_store_u64(uint64_t* p, simd_v64u_2 v){ vst1q_u64(p, v); }
static inline simd_v64f_2 simd_load_f64(const double* p){ return vld1q_f64(p); }
static inline void simd_store_f64(double* p, simd_v64f_2 v){ vst1q_f64(p, v); }

#else
static inline simd_v8u_16 simd_load_u8(const uint8_t* p){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v8i_16 simd_load_i8(const int8_t* p){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v16i_8 simd_load_i16(const int16_t* p){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v32i_4 simd_load_i32(const int32_t* p){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=p[i]; return r; }
static inline simd_v32f_4 simd_load_f32(const float* p){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=p[i]; return r; }
static inline simd_v64i_2 simd_load_i64(const int64_t* p){ simd_v64i_2 r; int i; for(i=0;i<SIMD_LANES_I64;i++) r.d[i]=p[i]; return r; }
static inline simd_v64u_2 simd_load_u64(const uint64_t* p){ simd_v64u_2 r; int i; for(i=0;i<SIMD_LANES_U64;i++) r.d[i]=p[i]; return r; }
static inline simd_v64f_2 simd_load_f64(const double* p){ simd_v64f_2 r; int i; for(i=0;i<SIMD_LANES_F64;i++) r.d[i]=p[i]; return r; }

static inline void simd_store_u8(uint8_t* p, simd_v8u_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_i8(int8_t* p, simd_v8i_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i16(int16_t* p, simd_v16i_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i32(int32_t* p, simd_v32i_4 v){ int i; for(i=0;i<SIMD_LANES_I32;i++) p[i]=v.d[i]; }
static inline void simd_store_f32(float* p, simd_v32f_4 v){ int i; for(i=0;i<SIMD_LANES_F32;i++) p[i]=v.d[i]; }
static inline void simd_store_i64(int64_t* p, simd_v64i_2 v){ int i; for(i=0;i<SIMD_LANES_I64;i++) p[i]=v.d[i]; }
static inline void simd_store_u64(uint64_t* p, simd_v64u_2 v){ int i; for(i=0;i<SIMD_LANES_U64;i++) p[i]=v.d[i]; }
static inline void simd_store_f64(double* p, simd_v64f_2 v){ int i; for(i=0;i<SIMD_LANES_F64;i++) p[i]=v.d[i]; }
#endif

/* ============================================================
 * Alignment probe
 * ============================================================ */
static inline int simd_is_aligned16(const void* p) {
    return ((uintptr_t)p & 0x0F) == 0;
}

/* ============================================================
 * Aligned load/store (caller guarantees 16-byte alignment).
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16  simd_load_u8_aligned (const uint8_t*  p){ return _mm_load_si128((const __m128i*)p); }
static inline simd_v8i_16  simd_load_i8_aligned (const int8_t*   p){ return _mm_load_si128((const __m128i*)p); }
static inline simd_v16u_8  simd_load_u16_aligned(const uint16_t* p){ return _mm_load_si128((const __m128i*)p); }
static inline simd_v16i_8  simd_load_i16_aligned(const int16_t*  p){ return _mm_load_si128((const __m128i*)p); }
static inline simd_v32i_4  simd_load_i32_aligned(const int32_t*  p){ return _mm_load_si128((const __m128i*)p); }
static inline simd_v32f_4  simd_load_f32_aligned(const float*    p){ return _mm_load_ps(p); }

static inline void simd_store_u8_aligned (uint8_t*  p, simd_v8u_16  v){ _mm_store_si128((__m128i*)p, v); }
static inline void simd_store_i8_aligned (int8_t*   p, simd_v8i_16  v){ _mm_store_si128((__m128i*)p, v); }
static inline void simd_store_u16_aligned(uint16_t* p, simd_v16u_8  v){ _mm_store_si128((__m128i*)p, v); }
static inline void simd_store_i16_aligned(int16_t*  p, simd_v16i_8  v){ _mm_store_si128((__m128i*)p, v); }
static inline void simd_store_i32_aligned(int32_t*  p, simd_v32i_4  v){ _mm_store_si128((__m128i*)p, v); }
static inline void simd_store_f32_aligned(float*    p, simd_v32f_4  v){ _mm_store_ps(p, v); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16  simd_load_u8_aligned (const uint8_t*  p){ return vld1q_u8(p); }
static inline simd_v8i_16  simd_load_i8_aligned (const int8_t*   p){ return vld1q_s8(p); }
static inline simd_v16u_8  simd_load_u16_aligned(const uint16_t* p){ return vld1q_u16(p); }
static inline simd_v16i_8  simd_load_i16_aligned(const int16_t*  p){ return vld1q_s16(p); }
static inline simd_v32i_4  simd_load_i32_aligned(const int32_t*  p){ return vld1q_s32(p); }
static inline simd_v32f_4  simd_load_f32_aligned(const float*    p){ return vld1q_f32(p); }

static inline void simd_store_u8_aligned (uint8_t*  p, simd_v8u_16  v){ vst1q_u8(p, v); }
static inline void simd_store_i8_aligned (int8_t*   p, simd_v8i_16  v){ vst1q_s8(p, v); }
static inline void simd_store_u16_aligned(uint16_t* p, simd_v16u_8  v){ vst1q_u16(p, v); }
static inline void simd_store_i16_aligned(int16_t*  p, simd_v16i_8  v){ vst1q_s16(p, v); }
static inline void simd_store_i32_aligned(int32_t*  p, simd_v32i_4  v){ vst1q_s32(p, v); }
static inline void simd_store_f32_aligned(float*    p, simd_v32f_4  v){ vst1q_f32(p, v); }

#else
static inline simd_v8u_16  simd_load_u8_aligned (const uint8_t*  p){ return simd_load_u8(p); }
static inline simd_v8i_16  simd_load_i8_aligned (const int8_t*   p){ return simd_load_i8(p); }
static inline simd_v16u_8  simd_load_u16_aligned(const uint16_t* p){ return simd_load_u16(p); }
static inline simd_v16i_8  simd_load_i16_aligned(const int16_t*  p){ return simd_load_i16(p); }
static inline simd_v32i_4  simd_load_i32_aligned(const int32_t*  p){ return simd_load_i32(p); }
static inline simd_v32f_4  simd_load_f32_aligned(const float*    p){ return simd_load_f32(p); }

static inline void simd_store_u8_aligned (uint8_t*  p, simd_v8u_16  v){ simd_store_u8(p, v); }
static inline void simd_store_i8_aligned (int8_t*   p, simd_v8i_16  v){ simd_store_i8(p, v); }
static inline void simd_store_u16_aligned(uint16_t* p, simd_v16u_8  v){ simd_store_u16(p, v); }
static inline void simd_store_i16_aligned(int16_t*  p, simd_v16i_8  v){ simd_store_i16(p, v); }
static inline void simd_store_i32_aligned(int32_t*  p, simd_v32i_4  v){ simd_store_i32(p, v); }
static inline void simd_store_f32_aligned(float*    p, simd_v32f_4  v){ simd_store_f32(p, v); }
#endif

/* ============================================================
 * Broadcast load (set1)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ return _mm_set1_epi8((char)x); }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ return _mm_set1_epi8((char)x); }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ return _mm_set1_epi16((short)x); }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ return _mm_set1_epi16(x); }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ return _mm_set1_epi32(x); }
static inline simd_v32f_4  simd_set1_f32(float    x){ return _mm_set1_ps(x); }
static inline simd_v64i_2  simd_set1_i64(int64_t  x){ return _mm_set1_epi64x(x); }
static inline simd_v64u_2  simd_set1_u64(uint64_t x){ return _mm_set1_epi64x((long long)x); }
static inline simd_v64f_2  simd_set1_f64(double   x){ return _mm_set1_pd(x); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ return vdupq_n_u8(x); }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ return vdupq_n_s8(x); }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ return vdupq_n_u16(x); }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ return vdupq_n_s16(x); }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ return vdupq_n_s32(x); }
static inline simd_v32f_4  simd_set1_f32(float    x){ return vdupq_n_f32(x); }
static inline simd_v64i_2  simd_set1_i64(int64_t  x){ return vdupq_n_s64(x); }
static inline simd_v64u_2  simd_set1_u64(uint64_t x){ return vdupq_n_u64(x); }
static inline simd_v64f_2  simd_set1_f64(double   x){ return vdupq_n_f64(x); }

#else
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ simd_v8u_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=x; return r; }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ simd_v8i_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=x; return r; }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ simd_v16u_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=x; return r; }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ simd_v16i_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=x; return r; }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ simd_v32i_4 r;  int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=x; return r; }
static inline simd_v32f_4  simd_set1_f32(float    x){ simd_v32f_4 r;  int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=x; return r; }
static inline simd_v64i_2  simd_set1_i64(int64_t  x){ simd_v64i_2 r;  int i; for(i=0;i<SIMD_LANES_I64;i++) r.d[i]=x; return r; }
static inline simd_v64u_2  simd_set1_u64(uint64_t x){ simd_v64u_2 r;  int i; for(i=0;i<SIMD_LANES_U64;i++) r.d[i]=x; return r; }
static inline simd_v64f_2  simd_set1_f64(double   x){ simd_v64f_2 r;  int i; for(i=0;i<SIMD_LANES_F64;i++) r.d[i]=x; return r; }
#endif

/* ============================================================
 * Partial load/store: n <= lanes. Missing elements are zero-filled.
 * Partial loads never read past p[n-1], so p may point at a short buffer.
 * ============================================================ */

/* Load 1..8 bytes into the low end of a u64.  Fixed-size pieces keep every
 * load in a register: letting memcpy write a local u64 makes compilers spill
 * it to the stack and then reload 8/16 bytes, which stalls store forwarding. */
static inline uint64_t simd_priv_load_bytes(const uint8_t* p, size_t n)
{
    uint64_t v = 0;
    switch (n) {
    case 8: { uint64_t x; memcpy(&x, p, 8); v = x; break; }
    case 7: { uint32_t a; uint16_t b; memcpy(&a, p, 4); memcpy(&b, p + 4, 2);
              v = (uint64_t)a | ((uint64_t)b << 32) | ((uint64_t)p[6] << 48); break; }
    case 6: { uint32_t a; uint16_t b; memcpy(&a, p, 4); memcpy(&b, p + 4, 2);
              v = (uint64_t)a | ((uint64_t)b << 32); break; }
    case 5: { uint32_t a; memcpy(&a, p, 4); v = (uint64_t)a | ((uint64_t)p[4] << 32); break; }
    case 4: { uint32_t a; memcpy(&a, p, 4); v = a; break; }
    case 3: { uint16_t a; memcpy(&a, p, 2); v = (uint64_t)a | ((uint64_t)p[2] << 16); break; }
    case 2: { uint16_t a; memcpy(&a, p, 2); v = a; break; }
    case 1: v = p[0]; break;
    default: break;
    }
    return v;
}

/* Store 1..8 bytes from the low end of a u64.  Fixed-size pieces keep the
 * value in a register instead of spilling it to a temporary buffer and
 * copying back out, mirroring simd_priv_load_bytes. */
static inline void simd_priv_store_bytes(uint8_t* p, uint64_t v, size_t n)
{
    switch (n) {
    case 8: { uint64_t x = v; memcpy(p, &x, 8); break; }
    case 7: { uint32_t a = (uint32_t)v; uint16_t b = (uint16_t)(v >> 32);
              memcpy(p, &a, 4); memcpy(p + 4, &b, 2); p[6] = (uint8_t)(v >> 48); break; }
    case 6: { uint32_t a = (uint32_t)v; uint16_t b = (uint16_t)(v >> 32);
              memcpy(p, &a, 4); memcpy(p + 4, &b, 2); break; }
    case 5: { uint32_t a = (uint32_t)v; memcpy(p, &a, 4); p[4] = (uint8_t)(v >> 32); break; }
    case 4: { uint32_t a = (uint32_t)v; memcpy(p, &a, 4); break; }
    case 3: { uint16_t a = (uint16_t)v; memcpy(p, &a, 2); p[2] = (uint8_t)(v >> 16); break; }
    case 2: { uint16_t a = (uint16_t)v; memcpy(p, &a, 2); break; }
    case 1: p[0] = (uint8_t)v; break;
    default: break;
    }
}

#if defined(SIMD_ARCH_X86)
/* MSVC only declares _mm_cvtsi64_si128 for 64-bit targets. */
static inline __m128i simd_priv_u64_to_128(uint64_t v)
{
#if defined(_M_X64) || defined(__x86_64__)
    return _mm_cvtsi64_si128((long long)v);
#else
    return _mm_set_epi32(0, 0, (int32_t)(v >> 32), (int32_t)v);
#endif
}

/* Load 0..15 bytes into the low lanes, zero-filling the rest. */
static inline __m128i simd_priv_load_bytes_128(const uint8_t* p, size_t n)
{
    if (n <= 8)
        return simd_priv_u64_to_128(simd_priv_load_bytes(p, n));
    return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)p),
        simd_priv_u64_to_128(simd_priv_load_bytes(p + 8, n - 8)));
}

static inline simd_v8u_16 simd_load_u8_partial(const uint8_t* p, size_t n)
{
    if (n >= 16) return _mm_loadu_si128((const __m128i*)p);
    return simd_priv_load_bytes_128(p, n);
}

static inline simd_v16u_8 simd_load_u16_partial(const uint16_t* p, size_t n)
{
    if (n >= 8) return _mm_loadu_si128((const __m128i*)p);
    return simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p);
}

static inline simd_v32i_4 simd_load_i32_partial(const int32_t* p, size_t n)
{
    if (n >= 4) return _mm_loadu_si128((const __m128i*)p);
    return simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p);
}

static inline simd_v32f_4 simd_load_f32_partial(const float* p, size_t n)
{
    if (n >= 4) return _mm_loadu_ps(p);
    return _mm_castsi128_ps(simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p));
}

/* Low 64 bits of a 128-bit vector.  32-bit x86 has no _mm_cvtsi128_si64,
 * so it is assembled from the two 32-bit halves. */
static inline uint64_t simd_priv_lo_u64(__m128i v)
{
#if defined(_M_X64) || defined(__x86_64__)
    return (uint64_t)_mm_cvtsi128_si64(v);
#else
    uint32_t lo = (uint32_t)_mm_cvtsi128_si32(v);
    uint32_t hi = (uint32_t)_mm_cvtsi128_si32(_mm_unpackhi_epi64(v, v));
    return (uint64_t)lo | ((uint64_t)hi << 32);
#endif
}

/* Store 1..15 bytes from the low lanes.  n == 8 is one movq and n < 8 stays
 * in general-purpose registers, so no temporary buffer is involved. */
static inline void simd_priv_store_bytes_128(uint8_t* p, __m128i v, size_t n)
{
    if (n > 8) {
        _mm_storel_epi64((__m128i*)p, v);
        simd_priv_store_bytes(p + 8, simd_priv_lo_u64(_mm_srli_si128(v, 8)), n - 8);
        return;
    }
    if (n == 8) { _mm_storel_epi64((__m128i*)p, v); return; }
    simd_priv_store_bytes(p, simd_priv_lo_u64(v), n);
}

static inline void simd_store_u8_partial(uint8_t* p, simd_v8u_16 v, size_t n)
{
    if (n >= 16) { _mm_storeu_si128((__m128i*)p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128(p, v, n);
}

static inline void simd_store_u16_partial(uint16_t* p, simd_v16u_8 v, size_t n)
{
    if (n >= 8) { _mm_storeu_si128((__m128i*)p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128((uint8_t*)p, v, n * sizeof *p);
}

static inline void simd_store_i32_partial(int32_t* p, simd_v32i_4 v, size_t n)
{
    if (n >= 4) { _mm_storeu_si128((__m128i*)p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128((uint8_t*)p, v, n * sizeof *p);
}

static inline void simd_store_f32_partial(float* p, simd_v32f_4 v, size_t n)
{
    if (n >= 4) { _mm_storeu_ps(p, v); return; }
    if (n == 0) return;
    if (n == 1) { _mm_store_ss(p, v); return; }
    simd_priv_store_bytes_128((uint8_t*)p, _mm_castps_si128(v), n * sizeof *p);
}

#elif defined(SIMD_ARCH_NEON)

static inline uint8x16_t simd_priv_load_bytes_128(const uint8_t* p, size_t n)
{
    if (n <= 8)
        return vcombine_u8(vreinterpret_u8_u64(vdup_n_u64(simd_priv_load_bytes(p, n))),
                           vdup_n_u8(0));
    return vcombine_u8(vld1_u8(p),
        vreinterpret_u8_u64(vdup_n_u64(simd_priv_load_bytes(p + 8, n - 8))));
}

static inline simd_v8u_16 simd_load_u8_partial(const uint8_t* p, size_t n)
{
    if (n >= 16) return vld1q_u8(p);
    return simd_priv_load_bytes_128(p, n);
}
static inline simd_v16u_8 simd_load_u16_partial(const uint16_t* p, size_t n)
{
    if (n >= 8) return vld1q_u16(p);
    return vreinterpretq_u16_u8(simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p));
}
static inline simd_v32i_4 simd_load_i32_partial(const int32_t* p, size_t n)
{
    if (n >= 4) return vld1q_s32(p);
    return vreinterpretq_s32_u8(simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p));
}
static inline simd_v32f_4 simd_load_f32_partial(const float* p, size_t n)
{
    if (n >= 4) return vld1q_f32(p);
    return vreinterpretq_f32_u8(simd_priv_load_bytes_128((const uint8_t*)p, n * sizeof *p));
}

/* Low 64 bits of a 128-bit vector, via a single umov/fmov. */
static inline uint64_t simd_priv_lo_u64(uint8x16_t v)
{
    return vgetq_lane_u64(vreinterpretq_u64_u8(v), 0);
}

/* Store 1..15 bytes from the low lanes.  n == 8 is one str d0 and n < 8
 * stays in general-purpose registers, so no temporary buffer is involved. */
static inline void simd_priv_store_bytes_128(uint8_t* p, uint8x16_t v, size_t n)
{
    if (n > 8) {
        vst1_u8(p, vget_low_u8(v));
        simd_priv_store_bytes(p + 8, vgetq_lane_u64(vreinterpretq_u64_u8(v), 1), n - 8);
        return;
    }
    if (n == 8) { vst1_u8(p, vget_low_u8(v)); return; }
    simd_priv_store_bytes(p, vgetq_lane_u64(vreinterpretq_u64_u8(v), 0), n);
}

static inline void simd_store_u8_partial(uint8_t* p, simd_v8u_16 v, size_t n)
{
    if (n >= 16) { vst1q_u8(p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128(p, v, n);
}
static inline void simd_store_u16_partial(uint16_t* p, simd_v16u_8 v, size_t n)
{
    if (n >= 8) { vst1q_u16(p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128((uint8_t*)p, vreinterpretq_u8_u16(v), n * sizeof *p);
}
static inline void simd_store_i32_partial(int32_t* p, simd_v32i_4 v, size_t n)
{
    if (n >= 4) { vst1q_s32(p, v); return; }
    if (n == 0) return;
    simd_priv_store_bytes_128((uint8_t*)p, vreinterpretq_u8_s32(v), n * sizeof *p);
}
static inline void simd_store_f32_partial(float* p, simd_v32f_4 v, size_t n)
{
    if (n >= 4) { vst1q_f32(p, v); return; }
    if (n == 0) return;
    if (n == 1) { vst1q_lane_f32(p, v, 0); return; }
    simd_priv_store_bytes_128((uint8_t*)p, vreinterpretq_u8_f32(v), n * sizeof *p);
}

#else /* SIMD_ARCH_SCALAR */

static inline simd_v8u_16 simd_load_u8_partial(const uint8_t* p, size_t n)
{
    simd_v8u_16 r; size_t i; if (n > SIMD_LANES_U8) n = SIMD_LANES_U8;
    for (i = 0; i < n; i++) r.d[i] = p[i];
    for (; i < SIMD_LANES_U8; i++) r.d[i] = 0;
    return r;
}
static inline simd_v16u_8 simd_load_u16_partial(const uint16_t* p, size_t n)
{
    simd_v16u_8 r; size_t i; if (n > SIMD_LANES_U16) n = SIMD_LANES_U16;
    for (i = 0; i < n; i++) r.d[i] = p[i];
    for (; i < SIMD_LANES_U16; i++) r.d[i] = 0;
    return r;
}
static inline simd_v32i_4 simd_load_i32_partial(const int32_t* p, size_t n)
{
    simd_v32i_4 r; size_t i; if (n > SIMD_LANES_I32) n = SIMD_LANES_I32;
    for (i = 0; i < n; i++) r.d[i] = p[i];
    for (; i < SIMD_LANES_I32; i++) r.d[i] = 0;
    return r;
}
static inline simd_v32f_4 simd_load_f32_partial(const float* p, size_t n)
{
    simd_v32f_4 r; size_t i; if (n > SIMD_LANES_F32) n = SIMD_LANES_F32;
    for (i = 0; i < n; i++) r.d[i] = p[i];
    for (; i < SIMD_LANES_F32; i++) r.d[i] = 0.0f;
    return r;
}

static inline void simd_store_u8_partial(uint8_t* p, simd_v8u_16 v, size_t n)
{
    size_t i; if (n > SIMD_LANES_U8) n = SIMD_LANES_U8;
    for (i = 0; i < n; i++) p[i] = v.d[i];
}
static inline void simd_store_u16_partial(uint16_t* p, simd_v16u_8 v, size_t n)
{
    size_t i; if (n > SIMD_LANES_U16) n = SIMD_LANES_U16;
    for (i = 0; i < n; i++) p[i] = v.d[i];
}
static inline void simd_store_i32_partial(int32_t* p, simd_v32i_4 v, size_t n)
{
    size_t i; if (n > SIMD_LANES_I32) n = SIMD_LANES_I32;
    for (i = 0; i < n; i++) p[i] = v.d[i];
}
static inline void simd_store_f32_partial(float* p, simd_v32f_4 v, size_t n)
{
    size_t i; if (n > SIMD_LANES_F32) n = SIMD_LANES_F32;
    for (i = 0; i < n; i++) p[i] = v.d[i];
}
#endif

/* `_safe` compatibility aliases: partial loads are safe on every backend. */
#define simd_load_u8_partial_safe   simd_load_u8_partial
#define simd_load_u16_partial_safe  simd_load_u16_partial
#define simd_load_i32_partial_safe  simd_load_i32_partial
#define simd_load_f32_partial_safe  simd_load_f32_partial

/* ============================================================
 * Streaming (non-temporal) store. Falls back to regular store when
 * the target lacks a streaming path (NEON, scalar).
 * Caller must ensure 16-byte alignment for x86 MOVNTDQ/MOVNTPS.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline void simd_store_u8_stream (uint8_t*  p, simd_v8u_16 v){ _mm_stream_si128((__m128i*)p, v); }
static inline void simd_store_i8_stream (int8_t*   p, simd_v8i_16 v){ _mm_stream_si128((__m128i*)p, v); }
static inline void simd_store_u16_stream(uint16_t* p, simd_v16u_8 v){ _mm_stream_si128((__m128i*)p, v); }
static inline void simd_store_i16_stream(int16_t*  p, simd_v16i_8 v){ _mm_stream_si128((__m128i*)p, v); }
static inline void simd_store_i32_stream(int32_t*  p, simd_v32i_4 v){ _mm_stream_si128((__m128i*)p, v); }
static inline void simd_store_f32_stream(float*    p, simd_v32f_4 v){ _mm_stream_ps(p, v); }
static inline void simd_stream_fence(void){ _mm_sfence(); }
#else
static inline void simd_store_u8_stream (uint8_t*  p, simd_v8u_16 v){ simd_store_u8(p, v); }
static inline void simd_store_i8_stream (int8_t*   p, simd_v8i_16 v){ simd_store_i8(p, v); }
static inline void simd_store_u16_stream(uint16_t* p, simd_v16u_8 v){ simd_store_u16(p, v); }
static inline void simd_store_i16_stream(int16_t*  p, simd_v16i_8 v){ simd_store_i16(p, v); }
static inline void simd_store_i32_stream(int32_t*  p, simd_v32i_4 v){ simd_store_i32(p, v); }
static inline void simd_store_f32_stream(float*    p, simd_v32f_4 v){ simd_store_f32(p, v); }
static inline void simd_stream_fence(void){ }
#endif

/* ============================================================
 * Lane get/set
 *
 * The macro forms (simd_get_* / simd_set_lane_*) require a compile-time
 * constant lane on x86 and NEON.  The `_var` function forms accept a
 * runtime lane on every backend.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
#define simd_get_u8(v, lane)        ((uint8_t )_mm_extract_epi8 ((v), (lane)))
#define simd_get_u16(v, lane)       ((uint16_t)_mm_extract_epi16((v), (lane)))
#define simd_get_i32(v, lane)       ((int32_t )_mm_extract_epi32((v), (lane)))
#define simd_get_f32(v, lane)       simd_get_f32_var((v), (lane))

#define simd_set_lane_u8(v, lane, x)   _mm_insert_epi8 ((v), (char)(x),  (lane))
#define simd_set_lane_u16(v, lane, x)  _mm_insert_epi16((v), (short)(x), (lane))
#define simd_set_lane_i32(v, lane, x)  _mm_insert_epi32((v), (x),        (lane))
#define simd_set_lane_f32(v, lane, x)  simd_set_lane_f32_var((v), (lane), (x))
#define simd_get_u64(v, lane)          simd_get_u64_var((v), (lane))
#define simd_get_f64(v, lane)          simd_get_f64_var((v), (lane))
#define simd_set_lane_u64(v, lane, x)  simd_set_lane_u64_var((v), (lane), (x))
#define simd_set_lane_f64(v, lane, x)  simd_set_lane_f64_var((v), (lane), (x))

static inline float simd_get_f32_var(simd_v32f_4 v, int lane)
{
    float t[4]; _mm_storeu_ps(t, v); return t[lane & 3];
}
static inline simd_v32f_4 simd_set_lane_f32_var(simd_v32f_4 v, int lane, float x)
{
    float t[4]; _mm_storeu_ps(t, v); t[lane & 3] = x; return _mm_loadu_ps(t);
}
static inline uint64_t simd_get_u64_var(simd_v64u_2 v, int lane)
{
    uint64_t t[2]; _mm_storeu_si128((__m128i*)t, v); return t[lane & 1];
}
static inline simd_v64u_2 simd_set_lane_u64_var(simd_v64u_2 v, int lane, uint64_t x)
{
    uint64_t t[2]; _mm_storeu_si128((__m128i*)t, v); t[lane & 1] = x; return _mm_loadu_si128((const __m128i*)t);
}
static inline double simd_get_f64_var(simd_v64f_2 v, int lane)
{
    double t[2]; _mm_storeu_pd(t, v); return t[lane & 1];
}
static inline simd_v64f_2 simd_set_lane_f64_var(simd_v64f_2 v, int lane, double x)
{
    double t[2]; _mm_storeu_pd(t, v); t[lane & 1] = x; return _mm_loadu_pd(t);
}

/* 函数版本：运行时 lane，通过 switch 展开。用于非字面量场景。 */
static inline uint8_t simd_get_u8_var(simd_v8u_16 v, int lane)
{
    switch (lane & 15) {
    case 0:  return (uint8_t)_mm_extract_epi8(v, 0);
    case 1:  return (uint8_t)_mm_extract_epi8(v, 1);
    case 2:  return (uint8_t)_mm_extract_epi8(v, 2);
    case 3:  return (uint8_t)_mm_extract_epi8(v, 3);
    case 4:  return (uint8_t)_mm_extract_epi8(v, 4);
    case 5:  return (uint8_t)_mm_extract_epi8(v, 5);
    case 6:  return (uint8_t)_mm_extract_epi8(v, 6);
    case 7:  return (uint8_t)_mm_extract_epi8(v, 7);
    case 8:  return (uint8_t)_mm_extract_epi8(v, 8);
    case 9:  return (uint8_t)_mm_extract_epi8(v, 9);
    case 10: return (uint8_t)_mm_extract_epi8(v, 10);
    case 11: return (uint8_t)_mm_extract_epi8(v, 11);
    case 12: return (uint8_t)_mm_extract_epi8(v, 12);
    case 13: return (uint8_t)_mm_extract_epi8(v, 13);
    case 14: return (uint8_t)_mm_extract_epi8(v, 14);
    default: return (uint8_t)_mm_extract_epi8(v, 15);
    }
}
static inline uint16_t simd_get_u16_var(simd_v16u_8 v, int lane)
{
    switch (lane & 7) {
    case 0:  return (uint16_t)_mm_extract_epi16(v, 0);
    case 1:  return (uint16_t)_mm_extract_epi16(v, 1);
    case 2:  return (uint16_t)_mm_extract_epi16(v, 2);
    case 3:  return (uint16_t)_mm_extract_epi16(v, 3);
    case 4:  return (uint16_t)_mm_extract_epi16(v, 4);
    case 5:  return (uint16_t)_mm_extract_epi16(v, 5);
    case 6:  return (uint16_t)_mm_extract_epi16(v, 6);
    default: return (uint16_t)_mm_extract_epi16(v, 7);
    }
}
static inline int32_t simd_get_i32_var(simd_v32i_4 v, int lane)
{
    switch (lane & 3) {
    case 0:  return _mm_extract_epi32(v, 0);
    case 1:  return _mm_extract_epi32(v, 1);
    case 2:  return _mm_extract_epi32(v, 2);
    default: return _mm_extract_epi32(v, 3);
    }
}
static inline simd_v8u_16 simd_set_lane_u8_var(simd_v8u_16 v, int lane, uint8_t x)
{
    switch (lane & 15) {
    case 0:  return _mm_insert_epi8(v, (char)x, 0);
    case 1:  return _mm_insert_epi8(v, (char)x, 1);
    case 2:  return _mm_insert_epi8(v, (char)x, 2);
    case 3:  return _mm_insert_epi8(v, (char)x, 3);
    case 4:  return _mm_insert_epi8(v, (char)x, 4);
    case 5:  return _mm_insert_epi8(v, (char)x, 5);
    case 6:  return _mm_insert_epi8(v, (char)x, 6);
    case 7:  return _mm_insert_epi8(v, (char)x, 7);
    case 8:  return _mm_insert_epi8(v, (char)x, 8);
    case 9:  return _mm_insert_epi8(v, (char)x, 9);
    case 10: return _mm_insert_epi8(v, (char)x, 10);
    case 11: return _mm_insert_epi8(v, (char)x, 11);
    case 12: return _mm_insert_epi8(v, (char)x, 12);
    case 13: return _mm_insert_epi8(v, (char)x, 13);
    case 14: return _mm_insert_epi8(v, (char)x, 14);
    default: return _mm_insert_epi8(v, (char)x, 15);
    }
}
static inline simd_v16u_8 simd_set_lane_u16_var(simd_v16u_8 v, int lane, uint16_t x)
{
    switch (lane & 7) {
    case 0:  return _mm_insert_epi16(v, (short)x, 0);
    case 1:  return _mm_insert_epi16(v, (short)x, 1);
    case 2:  return _mm_insert_epi16(v, (short)x, 2);
    case 3:  return _mm_insert_epi16(v, (short)x, 3);
    case 4:  return _mm_insert_epi16(v, (short)x, 4);
    case 5:  return _mm_insert_epi16(v, (short)x, 5);
    case 6:  return _mm_insert_epi16(v, (short)x, 6);
    default: return _mm_insert_epi16(v, (short)x, 7);
    }
}
static inline simd_v32i_4 simd_set_lane_i32_var(simd_v32i_4 v, int lane, int32_t x)
{
    switch (lane & 3) {
    case 0:  return _mm_insert_epi32(v, x, 0);
    case 1:  return _mm_insert_epi32(v, x, 1);
    case 2:  return _mm_insert_epi32(v, x, 2);
    default: return _mm_insert_epi32(v, x, 3);
    }
}

#elif defined(SIMD_ARCH_NEON)

/* NEON 的 vgetq_lane_* / vsetq_lane_* 要求 lane 是编译期常量。 */
#define simd_get_u8(v, lane)        vgetq_lane_u8 ((v), (lane))
#define simd_get_u16(v, lane)       vgetq_lane_u16((v), (lane))
#define simd_get_i32(v, lane)       vgetq_lane_s32((v), (lane))
#define simd_get_f32(v, lane)       simd_get_f32_var((v), (lane))

#define simd_set_lane_u8(v, lane, x)   vsetq_lane_u8 ((x), (v), (lane))
#define simd_set_lane_u16(v, lane, x)  vsetq_lane_u16((x), (v), (lane))
#define simd_set_lane_i32(v, lane, x)  vsetq_lane_s32((x), (v), (lane))
#define simd_set_lane_f32(v, lane, x)  simd_set_lane_f32_var((v), (lane), (x))
#define simd_get_u64(v, lane)          simd_get_u64_var((v), (lane))
#define simd_get_f64(v, lane)          simd_get_f64_var((v), (lane))
#define simd_set_lane_u64(v, lane, x)  simd_set_lane_u64_var((v), (lane), (x))
#define simd_set_lane_f64(v, lane, x)  simd_set_lane_f64_var((v), (lane), (x))

/* 运行时 lane 版本：NEON 的 vgetq/vsetq 要求常量索引，这里走一次
 * 内存往返。lane 访问本来就是慢路径，正确性优先。 */
static inline uint8_t simd_get_u8_var(simd_v8u_16 v, int lane)
{ uint8_t t[16];  vst1q_u8(t, v);  return t[lane & 15]; }
static inline uint16_t simd_get_u16_var(simd_v16u_8 v, int lane)
{ uint16_t t[8];  vst1q_u16(t, v); return t[lane & 7]; }
static inline int32_t simd_get_i32_var(simd_v32i_4 v, int lane)
{ int32_t t[4];   vst1q_s32(t, v); return t[lane & 3]; }
static inline float simd_get_f32_var(simd_v32f_4 v, int lane)
{ float t[4];     vst1q_f32(t, v); return t[lane & 3]; }

static inline simd_v8u_16 simd_set_lane_u8_var(simd_v8u_16 v, int lane, uint8_t x)
{ uint8_t t[16];  vst1q_u8(t, v);  t[lane & 15] = x; return vld1q_u8(t); }
static inline simd_v16u_8 simd_set_lane_u16_var(simd_v16u_8 v, int lane, uint16_t x)
{ uint16_t t[8];  vst1q_u16(t, v); t[lane & 7]  = x; return vld1q_u16(t); }
static inline simd_v32i_4 simd_set_lane_i32_var(simd_v32i_4 v, int lane, int32_t x)
{ int32_t t[4];   vst1q_s32(t, v); t[lane & 3]  = x; return vld1q_s32(t); }
static inline simd_v32f_4 simd_set_lane_f32_var(simd_v32f_4 v, int lane, float x)
{ float t[4];     vst1q_f32(t, v); t[lane & 3]  = x; return vld1q_f32(t); }
static inline uint64_t simd_get_u64_var(simd_v64u_2 v, int lane)
{ uint64_t t[2];  vst1q_u64(t, v); return t[lane & 1]; }
static inline double simd_get_f64_var(simd_v64f_2 v, int lane)
{ double t[2];    vst1q_f64(t, v); return t[lane & 1]; }
static inline simd_v64u_2 simd_set_lane_u64_var(simd_v64u_2 v, int lane, uint64_t x)
{ uint64_t t[2];  vst1q_u64(t, v); t[lane & 1] = x; return vld1q_u64(t); }
static inline simd_v64f_2 simd_set_lane_f64_var(simd_v64f_2 v, int lane, double x)
{ double t[2];    vst1q_f64(t, v); t[lane & 1] = x; return vld1q_f64(t); }

#else /* scalar */

/* scalar 后端没有常量限制，但保持同一套接口。 */
#define simd_get_u8(v, lane)        ((v).d[(lane)])
#define simd_get_u16(v, lane)       ((v).d[(lane)])
#define simd_get_i32(v, lane)       ((v).d[(lane)])
#define simd_get_f32(v, lane)       simd_get_f32_var((v), (lane))

#define simd_set_lane_u8(v, lane, x)   simd_set_lane_u8_var ((v), (lane), (x))
#define simd_set_lane_u16(v, lane, x)  simd_set_lane_u16_var((v), (lane), (x))
#define simd_set_lane_i32(v, lane, x)  simd_set_lane_i32_var((v), (lane), (x))
#define simd_set_lane_f32(v, lane, x)  simd_set_lane_f32_var((v), (lane), (x))
#define simd_get_u64(v, lane)          simd_get_u64_var((v), (lane))
#define simd_get_f64(v, lane)          simd_get_f64_var((v), (lane))
#define simd_set_lane_u64(v, lane, x)  simd_set_lane_u64_var((v), (lane), (x))
#define simd_set_lane_f64(v, lane, x)  simd_set_lane_f64_var((v), (lane), (x))

static inline uint8_t  simd_get_u8_var (simd_v8u_16 v, int lane){ return v.d[lane & 15]; }
static inline uint16_t simd_get_u16_var(simd_v16u_8 v, int lane){ return v.d[lane & 7];  }
static inline int32_t  simd_get_i32_var(simd_v32i_4 v, int lane){ return v.d[lane & 3];  }
static inline float    simd_get_f32_var(simd_v32f_4 v, int lane){ return v.d[lane & 3];  }

static inline simd_v8u_16  simd_set_lane_u8_var (simd_v8u_16 v, int lane, uint8_t  x){ v.d[lane & 15] = x; return v; }
static inline simd_v16u_8  simd_set_lane_u16_var(simd_v16u_8 v, int lane, uint16_t x){ v.d[lane & 7]  = x; return v; }
static inline simd_v32i_4  simd_set_lane_i32_var(simd_v32i_4 v, int lane, int32_t  x){ v.d[lane & 3]  = x; return v; }
static inline simd_v32f_4  simd_set_lane_f32_var(simd_v32f_4 v, int lane, float    x){ v.d[lane & 3]  = x; return v; }
static inline uint64_t     simd_get_u64_var(simd_v64u_2 v, int lane){ return v.d[lane & 1]; }
static inline double       simd_get_f64_var(simd_v64f_2 v, int lane){ return v.d[lane & 1]; }
static inline simd_v64u_2  simd_set_lane_u64_var(simd_v64u_2 v, int lane, uint64_t x){ v.d[lane & 1] = x; return v; }
static inline simd_v64f_2  simd_set_lane_f64_var(simd_v64f_2 v, int lane, double   x){ v.d[lane & 1] = x; return v; }

#endif

/* ============================================================
 * Arithmetic: element-wise, wrap-around for integers.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_add_u8(simd_v8u_16 a, simd_v8u_16 b){ return _mm_add_epi8(a, b); }
static inline simd_v8i_16 simd_add_i8(simd_v8i_16 a, simd_v8i_16 b){ return _mm_add_epi8(a, b); }
static inline simd_v16u_8 simd_add_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_add_epi16(a, b); }
static inline simd_v16i_8 simd_add_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_add_epi16(a, b); }
static inline simd_v32i_4 simd_add_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_add_epi32(a, b); }
static inline simd_v32f_4 simd_add_f32(simd_v32f_4 a, simd_v32f_4 b){ return _mm_add_ps(a, b); }

static inline simd_v16u_8 simd_mul_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_mullo_epi16(a, b); }
static inline simd_v16i_8 simd_mul_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_mullo_epi16(a, b); }
static inline simd_v32i_4 simd_mul_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_mullo_epi32(a, b); }
static inline simd_v32f_4 simd_mul_f32(simd_v32f_4 a, simd_v32f_4 b){ return _mm_mul_ps(a, b); }
static inline simd_v64f_2 simd_mul_f64(simd_v64f_2 a, simd_v64f_2 b){ return _mm_mul_pd(a, b); }

static inline simd_v16u_8 simd_mulhi_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_mulhi_epu16(a, b); }
static inline simd_v8u_16  simd_avg_u8  (simd_v8u_16 a, simd_v8u_16 b){ return _mm_avg_epu8(a, b); }
static inline simd_v16u_8 simd_sad_u8  (simd_v8u_16 a, simd_v8u_16 b){ return _mm_sad_epu8(a, b); }
static inline simd_v32i_4 simd_madd_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_madd_epi16(a, b); }
static inline simd_v64i_2 simd_add_i64 (simd_v64i_2 a, simd_v64i_2 b){ return _mm_add_epi64(a, b); }
static inline simd_v64u_2 simd_add_u64 (simd_v64u_2 a, simd_v64u_2 b){ return _mm_add_epi64(a, b); }
static inline simd_v64f_2 simd_add_f64 (simd_v64f_2 a, simd_v64f_2 b){ return _mm_add_pd(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_add_u8(simd_v8u_16 a, simd_v8u_16 b){ return vaddq_u8(a, b); }
static inline simd_v8i_16 simd_add_i8(simd_v8i_16 a, simd_v8i_16 b){ return vaddq_s8(a, b); }
static inline simd_v16u_8 simd_add_u16(simd_v16u_8 a, simd_v16u_8 b){ return vaddq_u16(a, b); }
static inline simd_v16i_8 simd_add_i16(simd_v16i_8 a, simd_v16i_8 b){ return vaddq_s16(a, b); }
static inline simd_v32i_4 simd_add_i32(simd_v32i_4 a, simd_v32i_4 b){ return vaddq_s32(a, b); }
static inline simd_v32f_4 simd_add_f32(simd_v32f_4 a, simd_v32f_4 b){ return vaddq_f32(a, b); }

static inline simd_v16u_8 simd_mul_u16(simd_v16u_8 a, simd_v16u_8 b){ return vmulq_u16(a, b); }
static inline simd_v16i_8 simd_mul_i16(simd_v16i_8 a, simd_v16i_8 b){ return vmulq_s16(a, b); }
static inline simd_v32i_4 simd_mul_i32(simd_v32i_4 a, simd_v32i_4 b){ return vmulq_s32(a, b); }
static inline simd_v32f_4 simd_mul_f32(simd_v32f_4 a, simd_v32f_4 b){ return vmulq_f32(a, b); }
static inline simd_v64f_2 simd_mul_f64(simd_v64f_2 a, simd_v64f_2 b){ return vmulq_f64(a, b); }

static inline simd_v16u_8 simd_mulhi_u16(simd_v16u_8 a, simd_v16u_8 b)
{
    uint32x4_t lo = vmull_u16(vget_low_u16(a), vget_low_u16(b));
    uint32x4_t hi = vmull_u16(vget_high_u16(a), vget_high_u16(b));
    return vcombine_u16(vshrn_n_u32(lo, 16), vshrn_n_u32(hi, 16));
}
static inline simd_v8u_16 simd_avg_u8(simd_v8u_16 a, simd_v8u_16 b){ return vrhaddq_u8(a, b); }
static inline simd_v16u_8 simd_sad_u8(simd_v8u_16 a, simd_v8u_16 b)
{
    uint16x8_t d = vpaddlq_u8(vabdq_u8(a, b));
    uint16x8_t r = vdupq_n_u16(0);
    r = vsetq_lane_u16(vaddv_u16(vget_low_u16(d)),  r, 0);
    r = vsetq_lane_u16(vaddv_u16(vget_high_u16(d)), r, 4);
    return r;
}
static inline simd_v32i_4 simd_madd_i16(simd_v16i_8 a, simd_v16i_8 b)
{
    int32x4_t lo = vmull_s16(vget_low_s16(a),  vget_low_s16(b));
    int32x4_t hi = vmull_s16(vget_high_s16(a), vget_high_s16(b));
    return vpaddq_s32(lo, hi);
}
static inline simd_v64i_2 simd_add_i64(simd_v64i_2 a, simd_v64i_2 b){ return vaddq_s64(a, b); }
static inline simd_v64u_2 simd_add_u64(simd_v64u_2 a, simd_v64u_2 b){ return vaddq_u64(a, b); }
static inline simd_v64f_2 simd_add_f64(simd_v64f_2 a, simd_v64f_2 b){ return vaddq_f64(a, b); }

#else
static inline simd_v8u_16 simd_add_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]+b.d[i]); return r; }
static inline simd_v8i_16 simd_add_i8(simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(int8_t)((uint8_t)a.d[i]+(uint8_t)b.d[i]); return r; }
static inline simd_v16u_8 simd_add_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(a.d[i]+b.d[i]); return r; }
static inline simd_v16i_8 simd_add_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint16_t)a.d[i]+(uint16_t)b.d[i]); return r; }
static inline simd_v32i_4 simd_add_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)a.d[i]+(uint32_t)b.d[i]); return r; }
static inline simd_v32f_4 simd_add_f32(simd_v32f_4 a, simd_v32f_4 b){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=a.d[i]+b.d[i]; return r; }

static inline simd_v16u_8 simd_mul_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)((uint32_t)a.d[i]*(uint32_t)b.d[i]); return r; }
static inline simd_v16i_8 simd_mul_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint32_t)(uint16_t)a.d[i]*(uint32_t)(uint16_t)b.d[i]); return r; }
static inline simd_v32i_4 simd_mul_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)a.d[i]*(uint32_t)b.d[i]); return r; }
static inline simd_v32f_4 simd_mul_f32(simd_v32f_4 a, simd_v32f_4 b){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=a.d[i]*b.d[i]; return r; }
static inline simd_v64f_2 simd_mul_f64(simd_v64f_2 a, simd_v64f_2 b){ simd_v64f_2 r; int i; for(i=0;i<SIMD_LANES_F64;i++) r.d[i]=a.d[i]*b.d[i]; return r; }

static inline simd_v16u_8 simd_mulhi_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(((uint32_t)a.d[i]*(uint32_t)b.d[i])>>16); return r; }
static inline simd_v8u_16  simd_avg_u8  (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(((unsigned)a.d[i]+(unsigned)b.d[i]+1u)>>1); return r; }
static inline simd_v16u_8 simd_sad_u8(simd_v8u_16 a, simd_v8u_16 b)
{
    simd_v16u_8 r; int i; uint16_t lo = 0, hi = 0;
    for (i = 0; i < 8; i++) {
        uint16_t d0 = (uint16_t)(a.d[i]    > b.d[i]    ? a.d[i]    - b.d[i]    : b.d[i]    - a.d[i]);
        uint16_t d1 = (uint16_t)(a.d[i+8]  > b.d[i+8]  ? a.d[i+8]  - b.d[i+8]  : b.d[i+8]  - a.d[i+8]);
        lo = (uint16_t)(lo + d0);
        hi = (uint16_t)(hi + d1);
    }
    for (i = 0; i < SIMD_LANES_U16; i++) r.d[i] = 0;
    r.d[0] = lo; r.d[4] = hi;
    return r;
}
static inline simd_v32i_4 simd_madd_i16(simd_v16i_8 a, simd_v16i_8 b)
{
    simd_v32i_4 r; int i;
    for (i = 0; i < SIMD_LANES_I32; i++) {
        int64_t p0 = (int64_t)a.d[2*i]     * (int64_t)b.d[2*i];
        int64_t p1 = (int64_t)a.d[2*i + 1] * (int64_t)b.d[2*i + 1];
        r.d[i] = (int32_t)(uint32_t)((uint64_t)p0 + (uint64_t)p1);
    }
    return r;
}
static inline simd_v64i_2 simd_add_i64(simd_v64i_2 a, simd_v64i_2 b){ simd_v64i_2 r; int i; for(i=0;i<SIMD_LANES_I64;i++) r.d[i]=(int64_t)((uint64_t)a.d[i]+(uint64_t)b.d[i]); return r; }
static inline simd_v64u_2 simd_add_u64(simd_v64u_2 a, simd_v64u_2 b){ simd_v64u_2 r; int i; for(i=0;i<SIMD_LANES_U64;i++) r.d[i]=a.d[i]+b.d[i]; return r; }
static inline simd_v64f_2 simd_add_f64(simd_v64f_2 a, simd_v64f_2 b){ simd_v64f_2 r; int i; for(i=0;i<SIMD_LANES_F64;i++) r.d[i]=a.d[i]+b.d[i]; return r; }
#endif

/* ============================================================
 * Compare
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_cmpeq_epi32(a, b); }
static inline simd_v64i_2 simd_cmp_eq_i64(simd_v64i_2 a, simd_v64i_2 b){ return _mm_cmpeq_epi64(a, b); }
static inline simd_v64u_2 simd_cmp_eq_u64(simd_v64u_2 a, simd_v64u_2 b){ return _mm_cmpeq_epi64(a, b); }

static inline simd_v8u_16 simd_cmpgt_u8(simd_v8u_16 a, simd_v8u_16 b)
{
    __m128i bias = _mm_set1_epi8((char)0x80);
    return _mm_cmpgt_epi8(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
}
static inline simd_v8i_16 simd_cmpgt_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_cmpgt_epi8(a, b); }
static inline simd_v16u_8 simd_cmpgt_u16(simd_v16u_8 a, simd_v16u_8 b)
{
    __m128i bias = _mm_set1_epi16((short)0x8000);
    return _mm_cmpgt_epi16(_mm_xor_si128(a, bias), _mm_xor_si128(b, bias));
}
static inline simd_v16i_8 simd_cmpgt_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_cmpgt_epi16(a, b); }
static inline simd_v32i_4 simd_cmpgt_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_cmpgt_epi32(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vceqq_u8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vreinterpretq_s8_u8(vceqq_s8(a, b)); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return vceqq_u16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return vreinterpretq_s16_u16(vceqq_s16(a, b)); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return vreinterpretq_s32_u32(vceqq_s32(a, b)); }
static inline simd_v64i_2 simd_cmp_eq_i64(simd_v64i_2 a, simd_v64i_2 b){ return vreinterpretq_s64_u64(vceqq_s64(a, b)); }
static inline simd_v64u_2 simd_cmp_eq_u64(simd_v64u_2 a, simd_v64u_2 b){ return vceqq_u64(a, b); }

static inline simd_v8u_16 simd_cmpgt_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vcgtq_u8(a, b); }
static inline simd_v8i_16 simd_cmpgt_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vreinterpretq_s8_u8(vcgtq_s8(a, b)); }
static inline simd_v16u_8 simd_cmpgt_u16(simd_v16u_8 a, simd_v16u_8 b){ return vcgtq_u16(a, b); }
static inline simd_v16i_8 simd_cmpgt_i16(simd_v16i_8 a, simd_v16i_8 b){ return vreinterpretq_s16_u16(vcgtq_s16(a, b)); }
static inline simd_v32i_4 simd_cmpgt_i32(simd_v32i_4 a, simd_v32i_4 b){ return vreinterpretq_s32_u32(vcgtq_s32(a, b)); }

#else
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?0xFF:0x00; return r; }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?(int8_t)-1:0; return r; }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?0xFFFF:0x0000; return r; }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?(int16_t)-1:0; return r; }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]==b.d[i])?-1:0; return r; }
static inline simd_v64i_2 simd_cmp_eq_i64(simd_v64i_2 a, simd_v64i_2 b){ simd_v64i_2 r; int i; for(i=0;i<SIMD_LANES_I64;i++) r.d[i]=(a.d[i]==b.d[i])?(int64_t)-1:0; return r; }
static inline simd_v64u_2 simd_cmp_eq_u64(simd_v64u_2 a, simd_v64u_2 b){ simd_v64u_2 r; int i; for(i=0;i<SIMD_LANES_U64;i++) r.d[i]=(a.d[i]==b.d[i])?~(uint64_t)0:0; return r; }

static inline simd_v8u_16 simd_cmpgt_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]>b.d[i])?0xFF:0x00; return r; }
static inline simd_v8i_16 simd_cmpgt_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]>b.d[i])?(int8_t)-1:0; return r; }
static inline simd_v16u_8 simd_cmpgt_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]>b.d[i])?0xFFFF:0x0000; return r; }
static inline simd_v16i_8 simd_cmpgt_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]>b.d[i])?(int16_t)-1:0; return r; }
static inline simd_v32i_4 simd_cmpgt_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]>b.d[i])?-1:0; return r; }
#endif

/* ============================================================
 * Select
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_select_u8 (simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v8i_16 simd_select_i8 (simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return _mm_blendv_epi8(b, a, m); }
/* _mm_blendv_epi8 selects per byte from bit 7.  Widen the element-level
 * sign bit first so that non-full-word masks behave like NEON/scalar. */
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return _mm_blendv_epi8(b, a, _mm_srai_epi16(m, 15)); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return _mm_blendv_epi8(b, a, _mm_srai_epi16(m, 15)); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return _mm_blendv_epi8(b, a, _mm_srai_epi32(m, 31)); }

#elif defined(SIMD_ARCH_NEON)
/* vbslq mixes per bit, so sign-extend the element sign bit into a full
 * mask first, matching the x86 blend and the documented semantics. */
static inline simd_v8u_16 simd_select_u8 (simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return vbslq_u8(vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(m), 7)), a, b); }
static inline simd_v8i_16 simd_select_i8 (simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return vbslq_s8(vreinterpretq_u8_s8(vshrq_n_s8(m, 7)), a, b); }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return vbslq_u16(vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(m), 15)), a, b); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return vbslq_s16(vreinterpretq_u16_s16(vshrq_n_s16(m, 15)), a, b); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return vbslq_s32(vreinterpretq_u32_s32(vshrq_n_s32(m, 31)), a, b); }

#else
static inline simd_v8u_16 simd_select_u8 (simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(m.d[i]&0x80)?a.d[i]:b.d[i]; return r; }
static inline simd_v8i_16 simd_select_i8 (simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(m.d[i]&0x8000)?a.d[i]:b.d[i]; return r; }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
#endif

/* ============================================================
 * Shuffle
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{ return _mm_shuffle_epi8(a, mask); }

static inline simd_v8u_16 simd_unpacklo_u8(simd_v8u_16 a, simd_v8u_16 b){ return _mm_unpacklo_epi8(a, b); }
static inline simd_v8u_16 simd_unpackhi_u8(simd_v8u_16 a, simd_v8u_16 b){ return _mm_unpackhi_epi8(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    uint8x16_t idx = vandq_u8(mask, vdupq_n_u8(0x8f));
    return vqtbl1q_u8(a, idx);
}

static inline simd_v8u_16 simd_unpacklo_u8(simd_v8u_16 a, simd_v8u_16 b){ return vzip1q_u8(a, b); }
static inline simd_v8u_16 simd_unpackhi_u8(simd_v8u_16 a, simd_v8u_16 b){ return vzip2q_u8(a, b); }

#else
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    simd_v8u_16 r; int i;
    for (i = 0; i < SIMD_LANES_U8; i++) {
        uint8_t m = mask.d[i];
        if (m & 0x80) r.d[i] = 0;
        else          r.d[i] = a.d[m & 0x0F];
    }
    return r;
}

static inline simd_v8u_16 simd_unpacklo_u8(simd_v8u_16 a, simd_v8u_16 b)
{
    simd_v8u_16 r; int i;
    for (i = 0; i < 8; i++) { r.d[2*i] = a.d[i]; r.d[2*i+1] = b.d[i]; }
    return r;
}
static inline simd_v8u_16 simd_unpackhi_u8(simd_v8u_16 a, simd_v8u_16 b)
{
    simd_v8u_16 r; int i;
    for (i = 0; i < 8; i++) { r.d[2*i] = a.d[8+i]; r.d[2*i+1] = b.d[8+i]; }
    return r;
}
#endif

/* ============================================================
 * Movemask
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{ return (uint32_t)_mm_movemask_epi8(v); }

#elif defined(SIMD_ARCH_NEON)
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{
    /* Fold each byte's sign bit into one bit, low and high halves in
     * parallel.  A weighted AND plus vaddv_u8 (AArch64 ADDV) avoids the
     * store-to-stack round trip of the scalar fallback. */
    static const uint8_t k_weights[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    uint8x16_t bits = vshrq_n_u8(v, 7);            /* 0 or 1 per byte */
    uint8x8_t  w    = vld1_u8(k_weights);
    uint8_t    lo   = vaddv_u8(vmul_u8(vget_low_u8(bits),  w));
    uint8_t    hi   = vaddv_u8(vmul_u8(vget_high_u8(bits), w));
    return (uint32_t)lo | ((uint32_t)hi << 8);
}

#else
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{
    uint32_t r = 0; int i;
    for (i = 0; i < SIMD_LANES_U8; i++)
        if (v.d[i] & 0x80) r |= (1u << i);
    return r;
}
#endif

/* ============================================================
 * Subtract (wrap-around for integers)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_sub_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_sub_epi8(a, b); }
static inline simd_v8i_16 simd_sub_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_sub_epi8(a, b); }
static inline simd_v16u_8 simd_sub_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_sub_epi16(a, b); }
static inline simd_v16i_8 simd_sub_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_sub_epi16(a, b); }
static inline simd_v32i_4 simd_sub_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_sub_epi32(a, b); }
static inline simd_v32f_4 simd_sub_f32(simd_v32f_4 a, simd_v32f_4 b){ return _mm_sub_ps(a, b); }
static inline simd_v64u_2 simd_sub_u64(simd_v64u_2 a, simd_v64u_2 b){ return _mm_sub_epi64(a, b); }
static inline simd_v64f_2 simd_sub_f64(simd_v64f_2 a, simd_v64f_2 b){ return _mm_sub_pd(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_sub_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vsubq_u8(a, b); }
static inline simd_v8i_16 simd_sub_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vsubq_s8(a, b); }
static inline simd_v16u_8 simd_sub_u16(simd_v16u_8 a, simd_v16u_8 b){ return vsubq_u16(a, b); }
static inline simd_v16i_8 simd_sub_i16(simd_v16i_8 a, simd_v16i_8 b){ return vsubq_s16(a, b); }
static inline simd_v32i_4 simd_sub_i32(simd_v32i_4 a, simd_v32i_4 b){ return vsubq_s32(a, b); }
static inline simd_v32f_4 simd_sub_f32(simd_v32f_4 a, simd_v32f_4 b){ return vsubq_f32(a, b); }
static inline simd_v64u_2 simd_sub_u64(simd_v64u_2 a, simd_v64u_2 b){ return vsubq_u64(a, b); }
static inline simd_v64f_2 simd_sub_f64(simd_v64f_2 a, simd_v64f_2 b){ return vsubq_f64(a, b); }

#else
static inline simd_v8u_16 simd_sub_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(uint8_t )(a.d[i]-b.d[i]); return r; }
static inline simd_v8i_16 simd_sub_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(int8_t  )((uint8_t)a.d[i]-(uint8_t)b.d[i]); return r; }
static inline simd_v16u_8 simd_sub_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(a.d[i]-b.d[i]); return r; }
static inline simd_v16i_8 simd_sub_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t )((uint16_t)a.d[i]-(uint16_t)b.d[i]); return r; }
static inline simd_v32i_4 simd_sub_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t )((uint32_t)a.d[i]-(uint32_t)b.d[i]); return r; }
static inline simd_v32f_4 simd_sub_f32(simd_v32f_4 a, simd_v32f_4 b){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=a.d[i]-b.d[i]; return r; }
static inline simd_v64u_2 simd_sub_u64(simd_v64u_2 a, simd_v64u_2 b){ simd_v64u_2 r; int i; for(i=0;i<SIMD_LANES_U64;i++) r.d[i]=a.d[i]-b.d[i]; return r; }
static inline simd_v64f_2 simd_sub_f64(simd_v64f_2 a, simd_v64f_2 b){ simd_v64f_2 r; int i; for(i=0;i<SIMD_LANES_F64;i++) r.d[i]=a.d[i]-b.d[i]; return r; }
#endif

/* ============================================================
 * Bitwise (128-bit, element-type independent; u8 vector used as
 * the raw bit container)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_and_u8   (simd_v8u_16 a, simd_v8u_16 b){ return _mm_and_si128(a, b); }
static inline simd_v8u_16 simd_or_u8    (simd_v8u_16 a, simd_v8u_16 b){ return _mm_or_si128(a, b); }
static inline simd_v8u_16 simd_xor_u8   (simd_v8u_16 a, simd_v8u_16 b){ return _mm_xor_si128(a, b); }
static inline simd_v8u_16 simd_andnot_u8(simd_v8u_16 a, simd_v8u_16 b){ return _mm_andnot_si128(b, a); }
static inline simd_v8u_16 simd_not_u8   (simd_v8u_16 v){ return _mm_xor_si128(v, _mm_set1_epi8(-1)); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_and_u8   (simd_v8u_16 a, simd_v8u_16 b){ return vandq_u8(a, b); }
static inline simd_v8u_16 simd_or_u8    (simd_v8u_16 a, simd_v8u_16 b){ return vorrq_u8(a, b); }
static inline simd_v8u_16 simd_xor_u8   (simd_v8u_16 a, simd_v8u_16 b){ return veorq_u8(a, b); }
static inline simd_v8u_16 simd_andnot_u8(simd_v8u_16 a, simd_v8u_16 b){ return vbicq_u8(a, b); }
static inline simd_v8u_16 simd_not_u8   (simd_v8u_16 v){ return vmvnq_u8(v); }

#else
static inline simd_v8u_16 simd_and_u8   (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]&b.d[i]); return r; }
static inline simd_v8u_16 simd_or_u8    (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]|b.d[i]); return r; }
static inline simd_v8u_16 simd_xor_u8   (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]^b.d[i]); return r; }
static inline simd_v8u_16 simd_andnot_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]&(uint8_t)~b.d[i]); return r; }
static inline simd_v8u_16 simd_not_u8   (simd_v8u_16 v){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)~v.d[i]; return r; }
#endif

/* ============================================================
 * Min / max (integers)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16  simd_min_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_min_epu8(a, b); }
static inline simd_v8u_16  simd_max_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_max_epu8(a, b); }
static inline simd_v8i_16  simd_min_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_min_epi8(a, b); }
static inline simd_v8i_16  simd_max_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_max_epi8(a, b); }
static inline simd_v16u_8  simd_min_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_min_epu16(a, b); }
static inline simd_v16u_8  simd_max_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_max_epu16(a, b); }
static inline simd_v16i_8  simd_min_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_min_epi16(a, b); }
static inline simd_v16i_8  simd_max_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_max_epi16(a, b); }
static inline simd_v32i_4  simd_min_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_min_epi32(a, b); }
static inline simd_v32i_4  simd_max_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_max_epi32(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16  simd_min_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vminq_u8(a, b); }
static inline simd_v8u_16  simd_max_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vmaxq_u8(a, b); }
static inline simd_v8i_16  simd_min_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vminq_s8(a, b); }
static inline simd_v8i_16  simd_max_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vmaxq_s8(a, b); }
static inline simd_v16u_8  simd_min_u16(simd_v16u_8 a, simd_v16u_8 b){ return vminq_u16(a, b); }
static inline simd_v16u_8  simd_max_u16(simd_v16u_8 a, simd_v16u_8 b){ return vmaxq_u16(a, b); }
static inline simd_v16i_8  simd_min_i16(simd_v16i_8 a, simd_v16i_8 b){ return vminq_s16(a, b); }
static inline simd_v16i_8  simd_max_i16(simd_v16i_8 a, simd_v16i_8 b){ return vmaxq_s16(a, b); }
static inline simd_v32i_4  simd_min_i32(simd_v32i_4 a, simd_v32i_4 b){ return vminq_s32(a, b); }
static inline simd_v32i_4  simd_max_i32(simd_v32i_4 a, simd_v32i_4 b){ return vmaxq_s32(a, b); }

#else
static inline simd_v8u_16  simd_min_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(a.d[i]<b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v8u_16  simd_max_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(a.d[i]>b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v8i_16  simd_min_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(a.d[i]<b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v8i_16  simd_max_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=(a.d[i]>b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v16u_8  simd_min_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]<b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v16u_8  simd_max_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]>b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v16i_8  simd_min_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]<b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v16i_8  simd_max_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]>b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v32i_4  simd_min_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r;  int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]<b.d[i])?a.d[i]:b.d[i]; return r; }
static inline simd_v32i_4  simd_max_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r;  int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]>b.d[i])?a.d[i]:b.d[i]; return r; }
#endif

/* ============================================================
 * Saturating add / subtract (u8, i8, u16, i16)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16  simd_adds_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_adds_epu8(a, b); }
static inline simd_v8i_16  simd_adds_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_adds_epi8(a, b); }
static inline simd_v16u_8  simd_adds_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_adds_epu16(a, b); }
static inline simd_v16i_8  simd_adds_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_adds_epi16(a, b); }
static inline simd_v8u_16  simd_subs_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_subs_epu8(a, b); }
static inline simd_v8i_16  simd_subs_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_subs_epi8(a, b); }
static inline simd_v16u_8  simd_subs_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_subs_epu16(a, b); }
static inline simd_v16i_8  simd_subs_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_subs_epi16(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16  simd_adds_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vqaddq_u8(a, b); }
static inline simd_v8i_16  simd_adds_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vqaddq_s8(a, b); }
static inline simd_v16u_8  simd_adds_u16(simd_v16u_8 a, simd_v16u_8 b){ return vqaddq_u16(a, b); }
static inline simd_v16i_8  simd_adds_i16(simd_v16i_8 a, simd_v16i_8 b){ return vqaddq_s16(a, b); }
static inline simd_v8u_16  simd_subs_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vqsubq_u8(a, b); }
static inline simd_v8i_16  simd_subs_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vqsubq_s8(a, b); }
static inline simd_v16u_8  simd_subs_u16(simd_v16u_8 a, simd_v16u_8 b){ return vqsubq_u16(a, b); }
static inline simd_v16i_8  simd_subs_i16(simd_v16i_8 a, simd_v16i_8 b){ return vqsubq_s16(a, b); }

#else
static inline simd_v8u_16 simd_adds_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++){ unsigned s=(unsigned)a.d[i]+(unsigned)b.d[i]; r.d[i]=(uint8_t)(s>255u?255u:s); } return r; }
static inline simd_v8i_16 simd_adds_i8(simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++){ int s=(int)a.d[i]+(int)b.d[i]; r.d[i]=(int8_t)(s>127?127:(s<-128?-128:s)); } return r; }
static inline simd_v16u_8 simd_adds_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++){ uint32_t s=(uint32_t)a.d[i]+(uint32_t)b.d[i]; r.d[i]=(uint16_t)(s>65535u?65535u:s); } return r; }
static inline simd_v16i_8 simd_adds_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++){ int s=(int)a.d[i]+(int)b.d[i]; r.d[i]=(int16_t)(s>32767?32767:(s<-32768?-32768:s)); } return r; }
static inline simd_v8u_16 simd_subs_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++){ r.d[i]=(uint8_t)(a.d[i]>b.d[i]?(a.d[i]-b.d[i]):0); } return r; }
static inline simd_v8i_16 simd_subs_i8(simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++){ int s=(int)a.d[i]-(int)b.d[i]; r.d[i]=(int8_t)(s>127?127:(s<-128?-128:s)); } return r; }
static inline simd_v16u_8 simd_subs_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++){ r.d[i]=(uint16_t)(a.d[i]>b.d[i]?(a.d[i]-b.d[i]):0); } return r; }
static inline simd_v16i_8 simd_subs_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++){ int s=(int)a.d[i]-(int)b.d[i]; r.d[i]=(int16_t)(s>32767?32767:(s<-32768?-32768:s)); } return r; }
#endif

/* ============================================================
 * Mixed-sign byte operations (SSSE3-style)
 *
 * maddubs_u8: unsigned bytes * signed bytes, adjacent pairs summed
 * into saturated int16 lanes.  packus_i16: two signed int16 vectors
 * saturated into unsigned bytes (low 8 from a, high 8 from b).
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v16i_8 simd_maddubs_u8(simd_v8u_16 a, simd_v8i_16 b){ return _mm_maddubs_epi16(a, b); }
static inline simd_v8u_16 simd_packus_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_packus_epi16(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v16i_8 simd_maddubs_u8(simd_v8u_16 a, simd_v8i_16 b)
{
    int16x8_t alo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a)));
    int16x8_t ahi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(a)));
    int16x8_t blo = vmovl_s8(vget_low_s8(b));
    int16x8_t bhi = vmovl_s8(vget_high_s8(b));
    int32x4_t p0 = vmull_s16(vget_low_s16(alo),  vget_low_s16(blo));
    int32x4_t p1 = vmull_s16(vget_high_s16(alo), vget_high_s16(blo));
    int32x4_t p2 = vmull_s16(vget_low_s16(ahi),  vget_low_s16(bhi));
    int32x4_t p3 = vmull_s16(vget_high_s16(ahi), vget_high_s16(bhi));
    return vcombine_s16(vqmovn_s32(vpaddq_s32(p0, p1)),
                        vqmovn_s32(vpaddq_s32(p2, p3)));
}
static inline simd_v8u_16 simd_packus_i16(simd_v16i_8 a, simd_v16i_8 b)
{
    return vcombine_u8(vqmovun_s16(a), vqmovun_s16(b));
}

#else
static inline simd_v16i_8 simd_maddubs_u8(simd_v8u_16 a, simd_v8i_16 b)
{
    simd_v16i_8 r; int i;
    for (i = 0; i < SIMD_LANES_U16; i++) {
        int s = (int)a.d[2*i] * (int)b.d[2*i] + (int)a.d[2*i+1] * (int)b.d[2*i+1];
        r.d[i] = (int16_t)(s > 32767 ? 32767 : (s < -32768 ? -32768 : s));
    }
    return r;
}
static inline simd_v8u_16 simd_packus_i16(simd_v16i_8 a, simd_v16i_8 b)
{
    simd_v8u_16 r; int i;
    for (i = 0; i < 8; i++) {
        int va = a.d[i], vb = b.d[i];
        r.d[i]     = (uint8_t)(va < 0 ? 0 : (va > 255 ? 255 : va));
        r.d[i + 8] = (uint8_t)(vb < 0 ? 0 : (vb > 255 ? 255 : vb));
    }
    return r;
}
#endif

/* ============================================================
 * Absolute value (signed integers). INT_MIN maps to itself, which
 * matches x86 PABS* and AArch64 VABS.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8i_16 simd_abs_i8 (simd_v8i_16 v){ return _mm_abs_epi8(v); }
static inline simd_v16i_8 simd_abs_i16(simd_v16i_8 v){ return _mm_abs_epi16(v); }
static inline simd_v32i_4 simd_abs_i32(simd_v32i_4 v){ return _mm_abs_epi32(v); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8i_16 simd_abs_i8 (simd_v8i_16 v){ return vabsq_s8(v); }
static inline simd_v16i_8 simd_abs_i16(simd_v16i_8 v){ return vabsq_s16(v); }
static inline simd_v32i_4 simd_abs_i32(simd_v32i_4 v){ return vabsq_s32(v); }

#else
static inline simd_v8i_16 simd_abs_i8(simd_v8i_16 v){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++){ uint8_t u=(uint8_t)v.d[i]; r.d[i]=(int8_t)(v.d[i]<0?(uint8_t)(0u-u):u); } return r; }
static inline simd_v16i_8 simd_abs_i16(simd_v16i_8 v){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++){ uint16_t u=(uint16_t)v.d[i]; r.d[i]=(int16_t)(v.d[i]<0?(uint16_t)(0u-u):u); } return r; }
static inline simd_v32i_4 simd_abs_i32(simd_v32i_4 v){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++){ uint32_t u=(uint32_t)v.d[i]; r.d[i]=(int32_t)(v.d[i]<0?(uint32_t)(0u-u):u); } return r; }
#endif

/* ============================================================
 * Shifts
 *
 * The shift count must be a compile-time constant below the element
 * width (x86 and NEON encode it as an immediate).  `srl` is a logical
 * right shift on a signed vector; `sra` is arithmetic.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
#define simd_shl_u16(v, n) _mm_slli_epi16((v), (n))
#define simd_shl_i16(v, n) _mm_slli_epi16((v), (n))
#define simd_shl_i32(v, n) _mm_slli_epi32((v), (n))
#define simd_shr_u16(v, n) _mm_srli_epi16((v), (n))
#define simd_srl_i16(v, n) _mm_srli_epi16((v), (n))
#define simd_srl_i32(v, n) _mm_srli_epi32((v), (n))
#define simd_sra_i16(v, n) _mm_srai_epi16((v), (n))
#define simd_sra_i32(v, n) _mm_srai_epi32((v), (n))

#elif defined(SIMD_ARCH_NEON)
/* vshlq_n/vshrq_n reject a zero count for right shifts and vshrq_n's
 * range is [1,16], so right shifts use the variable-count forms with a
 * broadcast negative count (SSHL/USHL).  Left shifts keep the immediate
 * form, which accepts 0. */
#define simd_shl_u16(v, n) vshlq_n_u16((v), (n))
#define simd_shl_i16(v, n) vshlq_n_s16((v), (n))
#define simd_shl_i32(v, n) vshlq_n_s32((v), (n))
#define simd_shr_u16(v, n) vshlq_u16((v), vdupq_n_s16((int16_t)-(n)))
#define simd_srl_i16(v, n) vreinterpretq_s16_u16( \
    vshlq_u16(vreinterpretq_u16_s16((v)), vdupq_n_s16((int16_t)-(n))))
#define simd_srl_i32(v, n) vreinterpretq_s32_u32( \
    vshlq_u32(vreinterpretq_u32_s32((v)), vdupq_n_s32(-(n))))
#define simd_sra_i16(v, n) vshlq_s16((v), vdupq_n_s16((int16_t)-(n)))
#define simd_sra_i32(v, n) vshlq_s32((v), vdupq_n_s32(-(n)))

#else
#define simd_shl_u16(v, n) simd_shl_u16_impl((v), (n))
#define simd_shl_i16(v, n) simd_shl_i16_impl((v), (n))
#define simd_shl_i32(v, n) simd_shl_i32_impl((v), (n))
#define simd_shr_u16(v, n) simd_shr_u16_impl((v), (n))
#define simd_srl_i16(v, n) simd_srl_i16_impl((v), (n))
#define simd_srl_i32(v, n) simd_srl_i32_impl((v), (n))
#define simd_sra_i16(v, n) simd_sra_i16_impl((v), (n))
#define simd_sra_i32(v, n) simd_sra_i32_impl((v), (n))

static inline simd_v16u_8 simd_shl_u16_impl(simd_v16u_8 v, int n){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)((uint32_t)v.d[i]<<n); return r; }
static inline simd_v16i_8 simd_shl_i16_impl(simd_v16i_8 v, int n){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint16_t)((uint32_t)(uint16_t)v.d[i]<<n)); return r; }
static inline simd_v32i_4 simd_shl_i32_impl(simd_v32i_4 v, int n){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)v.d[i]<<n); return r; }
static inline simd_v16u_8 simd_shr_u16_impl(simd_v16u_8 v, int n){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(v.d[i]>>n); return r; }
static inline simd_v16i_8 simd_srl_i16_impl(simd_v16i_8 v, int n){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint16_t)v.d[i]>>n); return r; }
static inline simd_v32i_4 simd_srl_i32_impl(simd_v32i_4 v, int n){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)v.d[i]>>n); return r; }
static inline simd_v16i_8 simd_sra_i16_impl(simd_v16i_8 v, int n){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)(v.d[i]>>n); return r; }
static inline simd_v32i_4 simd_sra_i32_impl(simd_v32i_4 v, int n){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(v.d[i]>>n); return r; }
#endif

/* ============================================================
 * Horizontal sum
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline int32_t simd_hsum_i32(simd_v32i_4 v)
{
    __m128i t = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2)));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(t);
}
static inline float simd_hsum_f32(simd_v32f_4 v)
{
    __m128 t = _mm_add_ps(v, _mm_movehl_ps(v, v));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}
static inline int64_t simd_hsum_i64(simd_v64i_2 v)
{
    __m128i t = _mm_add_epi64(v, _mm_srli_si128(v, 8));
#if defined(__x86_64__) || defined(_M_X64)
    return (int64_t)_mm_cvtsi128_si64(t);
#else
    int64_t tmp[2]; _mm_storeu_si128((__m128i*)tmp, t); return tmp[0];
#endif
}
static inline uint64_t simd_hsum_u64(simd_v64u_2 v)
{
    __m128i t = _mm_add_epi64(v, _mm_srli_si128(v, 8));
#if defined(__x86_64__) || defined(_M_X64)
    return (uint64_t)_mm_cvtsi128_si64(t);
#else
    uint64_t tmp[2]; _mm_storeu_si128((__m128i*)tmp, t); return tmp[0];
#endif
}
static inline double simd_hsum_f64(simd_v64f_2 v)
{
    __m128d t = _mm_add_sd(v, _mm_unpackhi_pd(v, v));
    return _mm_cvtsd_f64(t);
}

#elif defined(SIMD_ARCH_NEON)
static inline int32_t simd_hsum_i32(simd_v32i_4 v){ return vaddvq_s32(v); }
static inline float   simd_hsum_f32(simd_v32f_4 v){ return vaddvq_f32(v); }
static inline int64_t simd_hsum_i64(simd_v64i_2 v)
{
    return vaddvq_s64(v);
}
static inline uint64_t simd_hsum_u64(simd_v64u_2 v)
{
    return vgetq_lane_u64(v, 0) + vgetq_lane_u64(v, 1);
}
static inline double simd_hsum_f64(simd_v64f_2 v)
{
    return vaddvq_f64(v);
}

#else
static inline int32_t simd_hsum_i32(simd_v32i_4 v)
{
    uint32_t s = 0; int i;
    for (i = 0; i < SIMD_LANES_I32; i++) s += (uint32_t)v.d[i];
    return (int32_t)s;
}
static inline float simd_hsum_f32(simd_v32f_4 v)
{
    float s = 0.0f; int i;
    for (i = 0; i < SIMD_LANES_F32; i++) s += v.d[i];
    return s;
}
static inline int64_t simd_hsum_i64(simd_v64i_2 v)
{
    return (int64_t)((uint64_t)v.d[0] + (uint64_t)v.d[1]);
}
static inline uint64_t simd_hsum_u64(simd_v64u_2 v)
{
    return v.d[0] + v.d[1];
}
static inline double simd_hsum_f64(simd_v64f_2 v)
{
    return v.d[0] + v.d[1];
}
#endif

/* ============================================================
 * Runtime ISA detection
 *
 * The backend is still chosen at compile time.  These helpers exist
 * for callers that ship a SIMD build and a scalar build and select
 * one at run time (the lula pattern: detect once, then dispatch).
 * ============================================================ */
static inline int simd_runtime_has_sse41(void)
{
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#  if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 1);
    return (info[2] >> 19) & 1;   /* ECX bit 19 = SSE4.1 */
#  elif defined(__GNUC__) || defined(__clang__)
#    if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#    endif
    return __builtin_cpu_supports("sse4.1") ? 1 : 0;
#  else
    return 0;
#  endif
#else
    return 0;
#endif
}

static inline int simd_runtime_has_neon(void)
{
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
    return 1;
#else
    return 0;
#endif
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CCSIMD_H */
