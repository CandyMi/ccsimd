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
#elif defined(SIMD_ARCH_NEON)
typedef uint8x16_t  simd_v8u_16;
typedef int8x16_t   simd_v8i_16;
typedef uint16x8_t  simd_v16u_8;
typedef int16x8_t   simd_v16i_8;
typedef int32x4_t   simd_v32i_4;
typedef float32x4_t simd_v32f_4;
#else
typedef struct { uint8_t  d[SIMD_LANES_U8];  } simd_v8u_16;
typedef struct { int8_t   d[SIMD_LANES_U8];  } simd_v8i_16;
typedef struct { uint16_t d[SIMD_LANES_U16]; } simd_v16u_8;
typedef struct { int16_t  d[SIMD_LANES_U16]; } simd_v16i_8;
typedef struct { int32_t  d[SIMD_LANES_I32]; } simd_v32i_4;
typedef struct { float    d[SIMD_LANES_F32]; } simd_v32f_4;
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

#else
static inline simd_v8u_16 simd_load_u8(const uint8_t* p){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v8i_16 simd_load_i8(const int8_t* p){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=p[i]; return r; }
static inline simd_v16u_8 simd_load_u16(const uint16_t* p){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v16i_8 simd_load_i16(const int16_t* p){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=p[i]; return r; }
static inline simd_v32i_4 simd_load_i32(const int32_t* p){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=p[i]; return r; }
static inline simd_v32f_4 simd_load_f32(const float* p){ simd_v32f_4 r; int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=p[i]; return r; }

static inline void simd_store_u8(uint8_t* p, simd_v8u_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_i8(int8_t* p, simd_v8i_16 v){ int i; for(i=0;i<SIMD_LANES_U8;i++) p[i]=v.d[i]; }
static inline void simd_store_u16(uint16_t* p, simd_v16u_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i16(int16_t* p, simd_v16i_8 v){ int i; for(i=0;i<SIMD_LANES_U16;i++) p[i]=v.d[i]; }
static inline void simd_store_i32(int32_t* p, simd_v32i_4 v){ int i; for(i=0;i<SIMD_LANES_I32;i++) p[i]=v.d[i]; }
static inline void simd_store_f32(float* p, simd_v32f_4 v){ int i; for(i=0;i<SIMD_LANES_F32;i++) p[i]=v.d[i]; }
#endif

/* ============================================================ [NEW]
 * Alignment probe
 * ============================================================ */
static inline int simd_is_aligned16(const void* p) {
    return ((uintptr_t)p & 0x0F) == 0;
}

/* ============================================================ [NEW]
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

/* ============================================================ [NEW]
 * Broadcast load (set1)
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ return _mm_set1_epi8((char)x); }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ return _mm_set1_epi8((char)x); }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ return _mm_set1_epi16((short)x); }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ return _mm_set1_epi16(x); }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ return _mm_set1_epi32(x); }
static inline simd_v32f_4  simd_set1_f32(float    x){ return _mm_set1_ps(x); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ return vdupq_n_u8(x); }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ return vdupq_n_s8(x); }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ return vdupq_n_u16(x); }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ return vdupq_n_s16(x); }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ return vdupq_n_s32(x); }
static inline simd_v32f_4  simd_set1_f32(float    x){ return vdupq_n_f32(x); }

#else
static inline simd_v8u_16  simd_set1_u8 (uint8_t  x){ simd_v8u_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=x; return r; }
static inline simd_v8i_16  simd_set1_i8 (int8_t   x){ simd_v8i_16 r;  int i; for(i=0;i<SIMD_LANES_U8 ;i++) r.d[i]=x; return r; }
static inline simd_v16u_8  simd_set1_u16(uint16_t x){ simd_v16u_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=x; return r; }
static inline simd_v16i_8  simd_set1_i16(int16_t  x){ simd_v16i_8 r;  int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=x; return r; }
static inline simd_v32i_4  simd_set1_i32(int32_t  x){ simd_v32i_4 r;  int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=x; return r; }
static inline simd_v32f_4  simd_set1_f32(float    x){ simd_v32f_4 r;  int i; for(i=0;i<SIMD_LANES_F32;i++) r.d[i]=x; return r; }
#endif

/* ============================================================ [NEW]
 * Partial load/store: n <= lanes. Missing elements are zero-filled.
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_load_u8_partial(const uint8_t* p, size_t n)
{
    uint8_t tmp[16] = {0};
    size_t i; if (n > 16) n = 16;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return _mm_loadu_si128((const __m128i*)tmp);
}
static inline simd_v16u_8 simd_load_u16_partial(const uint16_t* p, size_t n)
{
    uint16_t tmp[8] = {0};
    size_t i; if (n > 8) n = 8;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return _mm_loadu_si128((const __m128i*)tmp);
}
static inline simd_v32i_4 simd_load_i32_partial(const int32_t* p, size_t n)
{
    int32_t tmp[4] = {0,0,0,0};
    size_t i; if (n > 4) n = 4;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return _mm_loadu_si128((const __m128i*)tmp);
}
static inline simd_v32f_4 simd_load_f32_partial(const float* p, size_t n)
{
    float tmp[4] = {0.0f,0.0f,0.0f,0.0f};
    size_t i; if (n > 4) n = 4;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return _mm_loadu_ps(tmp);
}

static inline void simd_store_u8_partial(uint8_t* p, simd_v8u_16 v, size_t n)
{
    uint8_t tmp[16]; size_t i; if (n > 16) n = 16;
    _mm_storeu_si128((__m128i*)tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_u16_partial(uint16_t* p, simd_v16u_8 v, size_t n)
{
    uint16_t tmp[8]; size_t i; if (n > 8) n = 8;
    _mm_storeu_si128((__m128i*)tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_i32_partial(int32_t* p, simd_v32i_4 v, size_t n)
{
    int32_t tmp[4]; size_t i; if (n > 4) n = 4;
    _mm_storeu_si128((__m128i*)tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_f32_partial(float* p, simd_v32f_4 v, size_t n)
{
    float tmp[4]; size_t i; if (n > 4) n = 4;
    _mm_storeu_ps(tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_load_u8_partial(const uint8_t* p, size_t n)
{
    uint8_t tmp[16] = {0}; size_t i; if (n > 16) n = 16;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return vld1q_u8(tmp);
}
static inline simd_v16u_8 simd_load_u16_partial(const uint16_t* p, size_t n)
{
    uint16_t tmp[8] = {0}; size_t i; if (n > 8) n = 8;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return vld1q_u16(tmp);
}
static inline simd_v32i_4 simd_load_i32_partial(const int32_t* p, size_t n)
{
    int32_t tmp[4] = {0,0,0,0}; size_t i; if (n > 4) n = 4;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return vld1q_s32(tmp);
}
static inline simd_v32f_4 simd_load_f32_partial(const float* p, size_t n)
{
    float tmp[4] = {0.0f,0.0f,0.0f,0.0f}; size_t i; if (n > 4) n = 4;
    for (i = 0; i < n; i++) tmp[i] = p[i];
    return vld1q_f32(tmp);
}

static inline void simd_store_u8_partial(uint8_t* p, simd_v8u_16 v, size_t n)
{
    uint8_t tmp[16]; size_t i; if (n > 16) n = 16;
    vst1q_u8(tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_u16_partial(uint16_t* p, simd_v16u_8 v, size_t n)
{
    uint16_t tmp[8]; size_t i; if (n > 8) n = 8;
    vst1q_u16(tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_i32_partial(int32_t* p, simd_v32i_4 v, size_t n)
{
    int32_t tmp[4]; size_t i; if (n > 4) n = 4;
    vst1q_s32(tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}
static inline void simd_store_f32_partial(float* p, simd_v32f_4 v, size_t n)
{
    float tmp[4]; size_t i; if (n > 4) n = 4;
    vst1q_f32(tmp, v);
    for (i = 0; i < n; i++) p[i] = tmp[i];
}

#else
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

/* ============================================================ [NEW]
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

/* ============================================================ [NEW]
 * Lane get/set
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline uint8_t  simd_get_u8 (simd_v8u_16  v, int lane){ return (uint8_t )_mm_extract_epi8 (v, lane); }
static inline uint16_t simd_get_u16(simd_v16u_8  v, int lane){ return (uint16_t)_mm_extract_epi16(v, lane); }
static inline int32_t  simd_get_i32(simd_v32i_4  v, int lane){ return _mm_extract_epi32(v, lane); }
static inline float    simd_get_f32(simd_v32f_4  v, int lane){ float t[4]; _mm_storeu_ps(t,v); return t[lane & 3]; }

static inline simd_v8u_16  simd_set_lane_u8 (simd_v8u_16  v, int lane, uint8_t  x){ return _mm_insert_epi8 (v, (char)x,  lane); }
static inline simd_v16u_8  simd_set_lane_u16(simd_v16u_8  v, int lane, uint16_t x){ return _mm_insert_epi16(v, (short)x, lane); }
static inline simd_v32i_4  simd_set_lane_i32(simd_v32i_4  v, int lane, int32_t  x){ return _mm_insert_epi32(v, x, lane); }
static inline simd_v32f_4  simd_set_lane_f32(simd_v32f_4  v, int lane, float    x)
{
    float t[4]; _mm_storeu_ps(t, v); t[lane & 3] = x; return _mm_loadu_ps(t);
}

#elif defined(SIMD_ARCH_NEON)
static inline uint8_t  simd_get_u8 (simd_v8u_16 v, int lane){ return vgetq_lane_u8 (v, lane); }
static inline uint16_t simd_get_u16(simd_v16u_8 v, int lane){ return vgetq_lane_u16(v, lane); }
static inline int32_t  simd_get_i32(simd_v32i_4 v, int lane){ return vgetq_lane_s32(v, lane); }
static inline float    simd_get_f32(simd_v32f_4 v, int lane){ return vgetq_lane_f32(v, lane); }

static inline simd_v8u_16  simd_set_lane_u8 (simd_v8u_16 v, int lane, uint8_t  x){ return vsetq_lane_u8 (x, v, lane); }
static inline simd_v16u_8  simd_set_lane_u16(simd_v16u_8 v, int lane, uint16_t x){ return vsetq_lane_u16(x, v, lane); }
static inline simd_v32i_4  simd_set_lane_i32(simd_v32i_4 v, int lane, int32_t  x){ return vsetq_lane_s32(x, v, lane); }
static inline simd_v32f_4  simd_set_lane_f32(simd_v32f_4 v, int lane, float    x){ return vsetq_lane_f32(x, v, lane); }

#else
static inline uint8_t  simd_get_u8 (simd_v8u_16 v, int lane){ return v.d[lane]; }
static inline uint16_t simd_get_u16(simd_v16u_8 v, int lane){ return v.d[lane]; }
static inline int32_t  simd_get_i32(simd_v32i_4 v, int lane){ return v.d[lane]; }
static inline float    simd_get_f32(simd_v32f_4 v, int lane){ return v.d[lane]; }

static inline simd_v8u_16  simd_set_lane_u8 (simd_v8u_16 v, int lane, uint8_t  x){ v.d[lane] = x; return v; }
static inline simd_v16u_8  simd_set_lane_u16(simd_v16u_8 v, int lane, uint16_t x){ v.d[lane] = x; return v; }
static inline simd_v32i_4  simd_set_lane_i32(simd_v32i_4 v, int lane, int32_t  x){ v.d[lane] = x; return v; }
static inline simd_v32f_4  simd_set_lane_f32(simd_v32f_4 v, int lane, float    x){ v.d[lane] = x; return v; }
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
 * Compare
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ return _mm_cmpeq_epi8(a, b); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return _mm_cmpeq_epi16(a, b); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return _mm_cmpeq_epi32(a, b); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ return vceqq_u8(a, b); }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ return vceqq_s8(a, b); }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ return vceqq_u16(a, b); }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ return vceqq_s16(a, b); }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ return vceqq_s32(a, b); }

#else
static inline simd_v8u_16 simd_cmp_eq_u8 (simd_v8u_16 a, simd_v8u_16 b){ simd_v8u_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?0xFF:0x00; return r; }
static inline simd_v8i_16 simd_cmp_eq_i8 (simd_v8i_16 a, simd_v8i_16 b){ simd_v8i_16 r; int i; for(i=0;i<SIMD_LANES_U8;i++) r.d[i]=(a.d[i]==b.d[i])?(int8_t)-1:0; return r; }
static inline simd_v16u_8 simd_cmp_eq_u16(simd_v16u_8 a, simd_v16u_8 b){ simd_v16u_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?0xFFFF:0x0000; return r; }
static inline simd_v16i_8 simd_cmp_eq_i16(simd_v16i_8 a, simd_v16i_8 b){ simd_v16i_8 r; int i; for(i=0;i<SIMD_LANES_U16;i++) r.d[i]=(a.d[i]==b.d[i])?(int16_t)-1:0; return r; }
static inline simd_v32i_4 simd_cmp_eq_i32(simd_v32i_4 a, simd_v32i_4 b){ simd_v32i_4 r; int i; for(i=0;i<SIMD_LANES_I32;i++) r.d[i]=(a.d[i]==b.d[i])?-1:0; return r; }
#endif

/* ============================================================
 * Select
 * ============================================================ */
#if defined(SIMD_ARCH_X86)
static inline simd_v8u_16 simd_select_u8 (simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v8i_16 simd_select_i8 (simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return _mm_blendv_epi8(b, a, m); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return _mm_blendv_epi8(b, a, m); }

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_select_u8 (simd_v8u_16 m, simd_v8u_16 a, simd_v8u_16 b){ return vbslq_u8(m, a, b); }
static inline simd_v8i_16 simd_select_i8 (simd_v8i_16 m, simd_v8i_16 a, simd_v8i_16 b){ return vbslq_s8(m, a, b); }
static inline simd_v16u_8 simd_select_u16(simd_v16u_8 m, simd_v16u_8 a, simd_v16u_8 b){ return vbslq_u16(m, a, b); }
static inline simd_v16i_8 simd_select_i16(simd_v16i_8 m, simd_v16i_8 a, simd_v16i_8 b){ return vbslq_s16(m, a, b); }
static inline simd_v32i_4 simd_select_i32(simd_v32i_4 m, simd_v32i_4 a, simd_v32i_4 b){ return vbslq_s32(m, a, b); }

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

#elif defined(SIMD_ARCH_NEON)
static inline simd_v8u_16 simd_shuffle_u8(simd_v8u_16 a, simd_v8u_16 mask)
{
    uint8x16_t idx = vandq_u8(mask, vdupq_n_u8(0x8f));
    return vqtbl1q_u8(a, idx);
}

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
    uint16x8_t m = vreinterpretq_u16_u8(v);
    uint8x8_t even_bits = vshrn_n_u16(m, 7);
    uint8x8_t odd_bits  = vshrn_n_u16(m, 15);
    uint32_t result = 0; int i;
    for (i = 0; i < 8; i++) {
        if (vget_lane_u8(even_bits, i) & 1) result |= (1u << (2 * i));
        if (vget_lane_u8(odd_bits,  i) & 1) result |= (1u << (2 * i + 1));
    }
    return result;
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

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CCSIMD_H */