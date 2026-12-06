/*
**  LICENSE: BSD
**  Author: CandyMi[https://github.com/candymi]
**
** ccsimd.h — A portable SIMD semantic layer over x86 (SSE4.2+) and ARM (NEON),
** written in plain C with no per-architecture source changes.
**
** ============================================================================
** OVERVIEW
** ============================================================================
**
** A thin, header-only abstraction that maps a fixed set of 128-bit vector
** operations onto the native intrinsics of the target architecture:
**
**   x86    SSE4.2+  (__m128i / __m128 via <immintrin.h>)
**   ARM    NEON     (uint8x16_t / int32x4_t / float32x4_t via <arm_neon.h>)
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
**   gcc -msse4.2   ...        # x86
**   clang -mneon   ...        # ARM
**
** ============================================================================
** PORTABILITY
** ============================================================================
**
**   Language    C11,  C++17 (extern "C" guarded)
**   Compilers   MSVC 2019+,  GCC 9+,  Clang 10+,  ICX 2024+
**   Arch        x86 (SSE4.2+),  ARM (NEON),  scalar fallback
**   OS          Windows / Linux / macOS / FreeBSD (OS concerns live outside
**               this header)
**
**   Not supported:
**     • ICC Classic (EOL) — use ICX (oneAPI 2024+).
**     • armcc (ARM Compiler 5) — ACLE support is incomplete; use armclang.
**
**   Architecture detection keys off the compiler-provided target macros:
**   __SSE4_2__ / __AVX__ (GCC/Clang) or __AVX__ (MSVC) for x86;
**   __ARM_NEON / __ARM_NEON__ / _M_ARM64 for ARM.
**   No runtime CPUID / auxv probing is performed.
**
** ============================================================================
*/
#ifndef CCSIMD_H
#define CCSIMD_H

#include <stdint.h>
#include <stddef.h>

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
#elif defined(__SSE4_2__) || (defined(_MSC_VER) && defined(__AVX__))
#define SIMD_ARCH_X86 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || \
      (defined(_MSC_VER) && defined(_M_ARM64))
#define SIMD_ARCH_NEON 1
#include <arm_neon.h>
#else
#define SIMD_ARCH_SCALAR 1
#endif

#if defined(SIMD_ARCH_SCALAR)
/* Scalar fallback is active.  This is expected when CCSIMD_FORCE_SCALAR is
 * defined (differential testing) or when no SIMD backend is available.
 * Performance is NOT the goal on this path; correctness is. */
#if defined(_MSC_VER)
#pragma message("ccsimd.h: scalar fallback active (SIMD backends unavailable or CCSIMD_FORCE_SCALAR defined). Correctness-only path.")
#else
#warning "ccsimd.h: scalar fallback active (SIMD backends unavailable or CCSIMD_FORCE_SCALAR defined). Correctness-only path."
#endif
#endif

/* Lane counts: compile-time constants (128-bit fixed width only).
 * For future SVE / RVV these must become runtime queries. */
#define SIMD_LANES_U8   16
#define SIMD_LANES_U16   8
#define SIMD_LANES_I32   4
#define SIMD_LANES_F32   4

/* ============================================================
 * Vector type typedefs
 * Naming: simd_v<element-bits><sign>_<lane-count>
 *   u = unsigned integer, i = signed integer, f = floating point
 * On x86 several typedefs alias the same __m128i on purpose: the function
 * name suffix carries the semantic distinction, not the type itself.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
typedef __m128i simd_v8u_16;
typedef __m128i simd_v8i_16;
typedef __m128i simd_v16u_8;
typedef __m128i simd_v16i_8;
typedef __m128i simd_v32i_4;
typedef __m128  simd_v32f_4;
#elif defined(SIMD_ARCH_NEON)
typedef uint8x16_t   simd_v8u_16;
typedef int8x16_t    simd_v8i_16;
typedef uint16x8_t   simd_v16u_8;
typedef int16x8_t    simd_v16i_8;
typedef int32x4_t    simd_v32i_4;
typedef float32x4_t  simd_v32f_4;
#else
typedef struct { uint8_t  d[SIMD_LANES_U8];  } simd_v8u_16;
typedef struct { int8_t   d[SIMD_LANES_U8];  } simd_v8i_16;
typedef struct { uint16_t d[SIMD_LANES_U16]; } simd_v16u_8;
typedef struct { int16_t  d[SIMD_LANES_U16]; } simd_v16i_8;
typedef struct { int32_t  d[SIMD_LANES_I32]; } simd_v32i_4;
typedef struct { float    d[SIMD_LANES_F32]; } simd_v32f_4;
#endif

/* ============================================================
 * Load / store
 * Unaligned access.  The caller guarantees that ptr points to at least
 * SIMD_LANES_* elements of valid memory.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_load_u8(const uint8_t*   p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v8i_16 simd_load_i8(const int8_t*    p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v16i_8 simd_load_i16(const int16_t*  p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v32i_4 simd_load_i32(const int32_t*  p){ return _mm_loadu_si128((const __m128i*)p); }
static inline simd_v32f_4 simd_load_f32(const float*    p){ return _mm_loadu_ps(p); }

static inline void simd_store_u8(uint8_t*   p, simd_v8u_16 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i8(int8_t*    p, simd_v8i_16 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i16(int16_t*  p, simd_v16i_8 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_i32(int32_t*  p, simd_v32i_4 v){ _mm_storeu_si128((__m128i*)p, v); }
static inline void simd_store_f32(float*    p, simd_v32f_4 v){ _mm_storeu_ps(p, v); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_load_u8(const uint8_t*   p){ return vld1q_u8(p); }
static inline simd_v8i_16 simd_load_i8(const int8_t*    p){ return vld1q_s8(p); }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ return vld1q_u16(p); }
static inline simd_v16i_8 simd_load_i16(const int16_t*  p){ return vld1q_s16(p); }
static inline simd_v32i_4 simd_load_i32(const int32_t*  p){ return vld1q_s32(p); }
static inline simd_v32f_4 simd_load_f32(const float*    p){ return vld1q_f32(p); }

static inline void simd_store_u8(uint8_t*   p, simd_v8u_16 v){ vst1q_u8(p, v); }
static inline void simd_store_i8(int8_t*    p, simd_v8i_16 v){ vst1q_s8(p, v); }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ vst1q_u16(p, v); }
static inline void simd_store_i16(int16_t*  p, simd_v16i_8 v){ vst1q_s16(p, v); }
static inline void simd_store_i32(int32_t*  p, simd_v32i_4 v){ vst1q_s32(p, v); }
static inline void simd_store_f32(float*    p, simd_v32f_4 v){ vst1q_f32(p, v); }

#else
/* Scalar reference: element-wise copy.  Struct assignment is valid C. */
static inline simd_v8u_16 simd_load_u8(const uint8_t*   p){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v8i_16 simd_load_i8(const int8_t*    p){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v16i_8 simd_load_i16(const int16_t*  p){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v32i_4 simd_load_i32(const int32_t*  p){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=p[i]; return r; }
static inline simd_v32f_4 simd_load_f32(const float*    p){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=p[i]; return r; }

static inline void simd_store_u8(uint8_t*   p, simd_v8u_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_i8(int8_t*    p, simd_v8i_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i16(int16_t*  p, simd_v16i_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i32(int32_t*  p, simd_v32i_4 v){ int i; for(i=0;i<SIMD_LANES_I32;i++) p[i]=v.d[i]; }
static inline void simd_store_f32(float*    p, simd_v32f_4 v){ int i; for(i=0;i<SIMD_LANES_F32;i++) p[i]=v.d[i]; }
#endif

/* ============================================================
 * Arithmetic: element-wise, wrap-around for integers.
 * No 8-bit multiply (x86 lacks the instruction; NEON widens the result).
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

#else
/* Scalar reference: integer wrap-around is simulated via unsigned
 * intermediate types so the behaviour matches the SIMD backends exactly. */
static inline simd_v8u_16 simd_add_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(uint8_t)(a.d[i]+b.d[i]); return r; }
static inline simd_v8i_16 simd_add_i8(simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(int8_t)((uint8_t)a.d[i]+(uint8_t)b.d[i]); return r; }
static inline simd_v16u_8 simd_add_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(a.d[i]+b.d[i]); return r; }
static inline simd_v16i_8 simd_add_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint16_t)a.d[i]+(uint16_t)b.d[i]); return r; }
static inline simd_v32i_4 simd_add_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)a.d[i]+(uint32_t)b.d[i]); return r; }
static inline simd_v32f_4 simd_add_f32(simd_v32f_4 a, simd_v32f_4 b){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=a.d[i]+b.d[i]; return r; }

static inline simd_v16u_8 simd_mul_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(uint16_t)(a.d[i]*b.d[i]); return r; }
static inline simd_v16i_8 simd_mul_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(int16_t)((uint16_t)a.d[i]*(uint16_t)b.d[i]); return r; }
static inline simd_v32i_4 simd_mul_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(int32_t)((uint32_t)a.d[i]*(uint32_t)b.d[i]); return r; }
static inline simd_v32f_4 simd_mul_f32(simd_v32f_4 a, simd_v32f_4 b){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=a.d[i]*b.d[i]; return r; }
#endif

/* ============================================================
 * Compare: returns an all-ones / all-zeros mask per lane.
 * Integer equality only.  Floating-point compare is intentionally not
 * wrapped (see the note at the top of the file).
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_cmp_eq_u8(simd_v8u_16 a, simd_v8u_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8(simd_v8i_16 a, simd_v8i_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_cmpeq_epi32(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_cmp_eq_u8(simd_v8u_16 a, simd_v8u_16 b){ return vceqq_u8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8(simd_v8i_16 a, simd_v8i_16 b){ return vceqq_s8(a, b); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return vceqq_u16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return vceqq_s16(a, b); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return vceqq_s32(a, b); }

#else
static inline simd_v8u_16 simd_cmp_eq_u8(simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?0xFF:0x00; return r; }
static inline simd_v8i_16 simd_cmp_eq_i8(simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?(int8_t)-1:0; return r; }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?0xFFFF:0x0000; return r; }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?(int16_t)-1:0; return r; }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]==b.d[i])?-1:0; return r; }
#endif

/* ============================================================
 * Select: mask ? a : b.
 * The mask must come from simd_cmp_eq_* (all-ones means true).
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_select_u8(simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v8i_16 simd_select_i8(simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return _mm_blendv_epi8(b, a, m); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_select_u8(simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return vbslq_u8(m, a, b); }
static inline simd_v8i_16 simd_select_i8(simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return vbslq_s8(m, a, b); }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return vbslq_u16(m, a, b); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return vbslq_s16(m, a, b); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return vbslq_s32(m, a, b); }

#else
static inline simd_v8u_16 simd_select_u8(simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(m.d[i]&0x80)?a.d[i]:b.d[i]; return r; }
static inline simd_v8i_16 simd_select_i8(simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(m.d[i]&0x8000)?a.d[i]:b.d[i]; return r; }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(m.d[i]<0)?a.d[i]:b.d[i]; return r; }
#endif

/* ============================================================
 * Advanced operation 1: byte shuffle, semantics identical to SSSE3 PSHUFB.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    return _mm_shuffle_epi8(a, mask);
}
#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    /* TBL returns zero for indices >= 16.  Masking the index with 0x8f
     * reproduces PSHUFB's "high bit set -> zero" rule:
     *   - high bit set  : index becomes 0x8X..0x8F, which is >= 16 -> zero
     *   - high bit clear: index is the low nibble -> valid in-range index */
    uint8x16_t idx = vandq_u8(mask, vdupq_n_u8(0x8f));
    return vqtbl1q_u8(a, idx);
}
#else
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    simd_v8u_16 r;
    int i;
    for (i = 0; i < SIMD_LANES_U8; i++) {
        uint8_t m = mask.d[i];
        if (m & 0x80) {
            r.d[i] = 0;
        } else {
            r.d[i] = a.d[m & 0x0F];
        }
    }
    return r;
}
#endif

/* ============================================================
 * Advanced operation 2: byte mask extraction.
 * x86: single instruction.
 * NEON: register-only multi-instruction emulation (no memory round-trip).
 *       It still costs roughly 6-8 instructions; on a cold path the scalar
 *       loop may be cheaper.  Pick according to your access pattern.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{
    return (uint32_t)_mm_movemask_epi8(v);
}
#elif defined(SIMD_ARCH_NEON)
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{
    /* Treat the 16 bytes as 8 uint16 lanes.
     * vshrn_n_u16(m, 15) extracts the MSB of the high byte of each lane
     *   (that is, byte 2i+1) into bit 0 of byte i.
     * vshrn_n_u16(m, 7)  extracts the MSB of the low byte of each lane
     *   (that is, byte 2i)   into bit 0 of byte i.
     * Rebuild the 16-bit mask from those two 8-lane vectors. */
    uint16x8_t m = vreinterpretq_u16_u8(v);
    uint8x8_t even_bits = vshrn_n_u16(m, 7);   /* MSB of byte 2i   */
    uint8x8_t odd_bits  = vshrn_n_u16(m, 15);  /* MSB of byte 2i+1 */
    uint32_t result = 0;
    int i;
    for (i = 0; i < 8; i++) {
        if (vget_lane_u8(even_bits, i) & 1) result |= (1u << (2 * i));
        if (vget_lane_u8(odd_bits,  i) & 1) result |= (1u << (2 * i + 1));
    }
    return result;
}
#else
static inline uint32_t simd_movemask_u8(simd_v8u_16 v)
{
    uint32_t r = 0;
    int i;
    for (i = 0; i < SIMD_LANES_U8; i++) {
        if (v.d[i] & 0x80) r |= (1u << i);
    }
    return r;
}
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CCSIMD_H */