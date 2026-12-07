/*
**  LICENSE: BSD
**  Author: CandyMi[https://github.com/candymi]
**
** ccsimd2.h — 256-bit logical SIMD layer on top of ccsimd.h.
**
**   x86_64  AVX2   native __m256i / __m256 / __m256d
**   AArch64 NEON   two 128-bit vectors (lo / hi)
**
** There is no scalar fallback by design: including this header without
** AVX2 or AArch64 NEON is a compile error.  Use ccsimd.h for portable
** 128-bit code.
**
** The public surface is simd256_* and the types are simd256_v*.  Every
** operation is implemented for both supported backends; the 128-bit
** layer remains the reference for lane-local and per-128-lane semantics.
**
** Design notes live in docs/ccsimd2-design.md; the API reference is
** API2.md.
*/
#ifndef CCSIMD2_H
#define CCSIMD2_H

#include "ccsimd.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================
 * Backend selection
 *
 * CCSIMD_FORCE_SCALAR must not be combined with ccsimd2.h: the 256-bit
 * layer has no scalar reference implementation.
 * ============================================================ */
#if defined(SIMD_ARCH_SCALAR)
#  error "ccsimd2.h requires a SIMD 128-bit backend; CCSIMD_FORCE_SCALAR is not supported."
#elif defined(__AVX2__)
#  define SIMD256_ARCH_AVX2 1
#elif defined(SIMD_ARCH_NEON)
#  define SIMD256_ARCH_NEON2 1
#else
#  error "ccsimd2.h requires x86 AVX2 (-mavx2 / /arch:AVX2) or AArch64 NEON; no scalar fallback by design."
#endif

/* Lane counts for a 256-bit logical vector. */
#define SIMD256_LANES_U8  32
#define SIMD256_LANES_U16 16
#define SIMD256_LANES_I32 8
#define SIMD256_LANES_F32 8
#define SIMD256_LANES_I64 4
#define SIMD256_LANES_U64 4
#define SIMD256_LANES_F64 4

/* ============================================================
 * Optional SVE fast paths (NEON2 only)
 *
 * The public types stay NEON2 structs, so ABI and layout do not change.
 * Only operators that can do useful work in one SVE pass use SVE:
 * partial load/store and the streaming store.  Runtime code checks
 * svcntb() >= 32 (VL >= 256 bits) and falls back to the NEON2 path on
 * VL=128 hardware.  Define SIMD256_NO_SVE to opt out entirely.
 * ============================================================ */
#if defined(SIMD256_ARCH_NEON2) && defined(__ARM_FEATURE_SVE) && \
    !defined(SIMD256_NO_SVE)
#  include <arm_sve.h>
#  define SIMD256_SVE_FAST 1
#endif

/* ============================================================
 * Vector type attributes
 *
 * A 256-bit value is always 32 bytes and 32-byte aligned.  AVX2's
 * __m256/__m256i/__m256d already provide that alignment; the NEON2
 * structs need it explicitly so arrays and the aligned/streaming
 * store contracts behave identically on both backends.
 *
 * may_alias lets callers reinterpret arbitrary objects through a
 * simd256_v* pointer.  GCC's __m256i already carries may_alias, but
 * Clang's does not, so the public typedefs spell it out.  MSVC has no
 * equivalent typedef attribute; its __m256i is already aligned(32).
 * ============================================================ */
#if defined(__GNUC__) || defined(__clang__)
#  define SIMD256_ALIGN32   __attribute__((aligned(32)))
#  define SIMD256_MAY_ALIAS __attribute__((may_alias))
#else
#  define SIMD256_ALIGN32
#  define SIMD256_MAY_ALIAS
#endif

/* ============================================================
 * Vector type typedefs
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v8u_32;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v8i_32;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v16u_16;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v16i_16;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v32i_8;
typedef __m256  SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v32f_8;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64i_4;
typedef __m256i SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64u_4;
typedef __m256d SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64f_4;
#else /* SIMD256_ARCH_NEON2 */
typedef struct { uint8x16_t  lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v8u_32;
typedef struct { int8x16_t   lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v8i_32;
typedef struct { uint16x8_t  lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v16u_16;
typedef struct { int16x8_t   lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v16i_16;
typedef struct { int32x4_t   lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v32i_8;
typedef struct { float32x4_t lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v32f_8;
typedef struct { int64x2_t   lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64i_4;
typedef struct { uint64x2_t  lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64u_4;
typedef struct { float64x2_t lo, hi; } SIMD256_ALIGN32 SIMD256_MAY_ALIAS simd256_v64f_4;
#endif

/* Layout contract: every public type is one 32-byte, 32-byte-aligned
 * vector with exactly SIMD256_LANES_* elements of its declared type. */
#if defined(_MSC_VER)
#  define SIMD256_ALIGNOF(T) __alignof(T)
#elif defined(__cplusplus)
#  define SIMD256_ALIGNOF(T) alignof(T)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define SIMD256_ALIGNOF(T) _Alignof(T)
#else
#  define SIMD256_ALIGNOF(T) 0
#endif

#if defined(__cplusplus)
#  define SIMD256_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#  define SIMD256_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#  define SIMD256_STATIC_ASSERT(cond, msg) /* C99: no layout assertion */
#endif

#define SIMD256_ASSERT_LAYOUT(T, ELEM, N)                                          \
    SIMD256_STATIC_ASSERT(sizeof(T) == 32, #T ": size must be 32 bytes");          \
    SIMD256_STATIC_ASSERT(SIMD256_ALIGNOF(T) == 32, #T ": align must be 32");      \
    SIMD256_STATIC_ASSERT(sizeof(T) / sizeof(ELEM) == (N), #T ": lane count")

SIMD256_ASSERT_LAYOUT(simd256_v8u_32,  uint8_t,  SIMD256_LANES_U8);
SIMD256_ASSERT_LAYOUT(simd256_v8i_32,  int8_t,   SIMD256_LANES_U8);
SIMD256_ASSERT_LAYOUT(simd256_v16u_16, uint16_t, SIMD256_LANES_U16);
SIMD256_ASSERT_LAYOUT(simd256_v16i_16, int16_t,  SIMD256_LANES_U16);
SIMD256_ASSERT_LAYOUT(simd256_v32i_8,  int32_t,  SIMD256_LANES_I32);
SIMD256_ASSERT_LAYOUT(simd256_v32f_8,  float,    SIMD256_LANES_F32);
SIMD256_ASSERT_LAYOUT(simd256_v64i_4,  int64_t,  SIMD256_LANES_I64);
SIMD256_ASSERT_LAYOUT(simd256_v64u_4,  uint64_t, SIMD256_LANES_U64);
SIMD256_ASSERT_LAYOUT(simd256_v64f_4,  double,   SIMD256_LANES_F64);

#if defined(SIMD256_ARCH_AVX2) && !defined(__cplusplus) && \
    (defined(__GNUC__) || defined(__clang__))
/* The public types must remain the native AVX2 types, not a wrapper. */
SIMD256_STATIC_ASSERT(__builtin_types_compatible_p(simd256_v8u_32, __m256i),
                      "ccsimd2: AVX2 integer types must map to __m256i");
SIMD256_STATIC_ASSERT(__builtin_types_compatible_p(simd256_v32f_8, __m256),
                      "ccsimd2: AVX2 f32 type must map to __m256");
SIMD256_STATIC_ASSERT(__builtin_types_compatible_p(simd256_v64f_4, __m256d),
                      "ccsimd2: AVX2 f64 type must map to __m256d");
#endif

static inline int simd256_is_aligned32(const void* p)
{
    return ((uintptr_t)p & 31u) == 0;
}

/* ============================================================
 * Load / store (unaligned, full width)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32  simd256_load_u8 (const uint8_t*  p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v8i_32  simd256_load_i8 (const int8_t*   p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v16u_16 simd256_load_u16(const uint16_t* p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v16i_16 simd256_load_i16(const int16_t*  p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v32i_8  simd256_load_i32(const int32_t*  p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v32f_8  simd256_load_f32(const float*    p){ return _mm256_loadu_ps(p); }
static inline simd256_v64i_4  simd256_load_i64(const int64_t*  p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v64u_4  simd256_load_u64(const uint64_t* p){ return _mm256_loadu_si256((const __m256i*)p); }
static inline simd256_v64f_4  simd256_load_f64(const double*   p){ return _mm256_loadu_pd(p); }

static inline void simd256_store_u8 (uint8_t*  p, simd256_v8u_32  v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_i8 (int8_t*   p, simd256_v8i_32  v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_u16(uint16_t* p, simd256_v16u_16 v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_i16(int16_t*  p, simd256_v16i_16 v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_i32(int32_t*  p, simd256_v32i_8  v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_f32(float*    p, simd256_v32f_8  v){ _mm256_storeu_ps(p, v); }
static inline void simd256_store_i64(int64_t*  p, simd256_v64i_4  v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_u64(uint64_t* p, simd256_v64u_4  v){ _mm256_storeu_si256((__m256i*)p, v); }
static inline void simd256_store_f64(double*   p, simd256_v64f_4  v){ _mm256_storeu_pd(p, v); }

#else /* SIMD256_ARCH_NEON2 */
static inline simd256_v8u_32 simd256_load_u8(const uint8_t* p)
{ simd256_v8u_32 r; r.lo = vld1q_u8(p);     r.hi = vld1q_u8(p + 16); return r; }
static inline simd256_v8i_32 simd256_load_i8(const int8_t* p)
{ simd256_v8i_32 r; r.lo = vld1q_s8(p);     r.hi = vld1q_s8(p + 16); return r; }
static inline simd256_v16u_16 simd256_load_u16(const uint16_t* p)
{ simd256_v16u_16 r; r.lo = vld1q_u16(p);   r.hi = vld1q_u16(p + 8); return r; }
static inline simd256_v16i_16 simd256_load_i16(const int16_t* p)
{ simd256_v16i_16 r; r.lo = vld1q_s16(p);   r.hi = vld1q_s16(p + 8); return r; }
static inline simd256_v32i_8 simd256_load_i32(const int32_t* p)
{ simd256_v32i_8 r; r.lo = vld1q_s32(p);    r.hi = vld1q_s32(p + 4); return r; }
static inline simd256_v32f_8 simd256_load_f32(const float* p)
{ simd256_v32f_8 r; r.lo = vld1q_f32(p);    r.hi = vld1q_f32(p + 4); return r; }
static inline simd256_v64i_4 simd256_load_i64(const int64_t* p)
{ simd256_v64i_4 r; r.lo = vld1q_s64(p);    r.hi = vld1q_s64(p + 2); return r; }
static inline simd256_v64u_4 simd256_load_u64(const uint64_t* p)
{ simd256_v64u_4 r; r.lo = vld1q_u64(p);    r.hi = vld1q_u64(p + 2); return r; }
static inline simd256_v64f_4 simd256_load_f64(const double* p)
{ simd256_v64f_4 r; r.lo = vld1q_f64(p);    r.hi = vld1q_f64(p + 2); return r; }

static inline void simd256_store_u8(uint8_t* p, simd256_v8u_32 v)
{ vst1q_u8(p, v.lo);     vst1q_u8(p + 16, v.hi); }
static inline void simd256_store_i8(int8_t* p, simd256_v8i_32 v)
{ vst1q_s8(p, v.lo);     vst1q_s8(p + 16, v.hi); }
static inline void simd256_store_u16(uint16_t* p, simd256_v16u_16 v)
{ vst1q_u16(p, v.lo);    vst1q_u16(p + 8, v.hi); }
static inline void simd256_store_i16(int16_t* p, simd256_v16i_16 v)
{ vst1q_s16(p, v.lo);    vst1q_s16(p + 8, v.hi); }
static inline void simd256_store_i32(int32_t* p, simd256_v32i_8 v)
{ vst1q_s32(p, v.lo);    vst1q_s32(p + 4, v.hi); }
static inline void simd256_store_f32(float* p, simd256_v32f_8 v)
{ vst1q_f32(p, v.lo);    vst1q_f32(p + 4, v.hi); }
static inline void simd256_store_i64(int64_t* p, simd256_v64i_4 v)
{ vst1q_s64(p, v.lo);    vst1q_s64(p + 2, v.hi); }
static inline void simd256_store_u64(uint64_t* p, simd256_v64u_4 v)
{ vst1q_u64(p, v.lo);    vst1q_u64(p + 2, v.hi); }
static inline void simd256_store_f64(double* p, simd256_v64f_4 v)
{ vst1q_f64(p, v.lo);    vst1q_f64(p + 2, v.hi); }
#endif

/* ============================================================
 * Broadcast (set1)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32  simd256_set1_u8 (uint8_t  x){ return _mm256_set1_epi8((char)x); }
static inline simd256_v8i_32  simd256_set1_i8 (int8_t   x){ return _mm256_set1_epi8((char)x); }
static inline simd256_v16u_16 simd256_set1_u16(uint16_t x){ return _mm256_set1_epi16((short)x); }
static inline simd256_v16i_16 simd256_set1_i16(int16_t  x){ return _mm256_set1_epi16(x); }
static inline simd256_v32i_8  simd256_set1_i32(int32_t  x){ return _mm256_set1_epi32(x); }
static inline simd256_v32f_8  simd256_set1_f32(float    x){ return _mm256_set1_ps(x); }
static inline simd256_v64i_4  simd256_set1_i64(int64_t  x){ return _mm256_set1_epi64x((long long)x); }
static inline simd256_v64u_4  simd256_set1_u64(uint64_t x){ return _mm256_set1_epi64x((long long)x); }
static inline simd256_v64f_4  simd256_set1_f64(double   x){ return _mm256_set1_pd(x); }

#else /* SIMD256_ARCH_NEON2 */
static inline simd256_v8u_32 simd256_set1_u8(uint8_t x)
{ simd256_v8u_32 r; r.lo = vdupq_n_u8(x);  r.hi = r.lo; return r; }
static inline simd256_v8i_32 simd256_set1_i8(int8_t x)
{ simd256_v8i_32 r; r.lo = vdupq_n_s8(x);  r.hi = r.lo; return r; }
static inline simd256_v16u_16 simd256_set1_u16(uint16_t x)
{ simd256_v16u_16 r; r.lo = vdupq_n_u16(x); r.hi = r.lo; return r; }
static inline simd256_v16i_16 simd256_set1_i16(int16_t x)
{ simd256_v16i_16 r; r.lo = vdupq_n_s16(x); r.hi = r.lo; return r; }
static inline simd256_v32i_8 simd256_set1_i32(int32_t x)
{ simd256_v32i_8 r; r.lo = vdupq_n_s32(x); r.hi = r.lo; return r; }
static inline simd256_v32f_8 simd256_set1_f32(float x)
{ simd256_v32f_8 r; r.lo = vdupq_n_f32(x); r.hi = r.lo; return r; }
static inline simd256_v64i_4 simd256_set1_i64(int64_t x)
{ simd256_v64i_4 r; r.lo = vdupq_n_s64(x); r.hi = r.lo; return r; }
static inline simd256_v64u_4 simd256_set1_u64(uint64_t x)
{ simd256_v64u_4 r; r.lo = vdupq_n_u64(x); r.hi = r.lo; return r; }
static inline simd256_v64f_4 simd256_set1_f64(double x)
{ simd256_v64f_4 r; r.lo = vdupq_n_f64(x); r.hi = r.lo; return r; }
#endif

/* ============================================================
 * Partial load / store
 *
 * `n` is an element count, clamped to the lane count.  Missing elements
 * are zero-filled.  Partial loads never read past p[n-1] and partial
 * stores never write past p[n-1]; the 32-byte guard-page test enforces
 * this.  Only the 8/16/32-bit families provide partial access, matching
 * ccsimd.h.
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32 simd256_load_u8_partial(const uint8_t* p, size_t n)
{
    __m128i lo, hi;
    if (n >= 32) return _mm256_loadu_si256((const __m256i*)p);
    lo = simd_load_u8_partial(p, n < 16 ? n : 16);
    hi = n > 16 ? simd_load_u8_partial(p + 16, n - 16) : _mm_setzero_si128();
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static inline simd256_v16u_16 simd256_load_u16_partial(const uint16_t* p, size_t n)
{
    __m128i lo, hi;
    if (n >= 16) return _mm256_loadu_si256((const __m256i*)p);
    lo = simd_load_u16_partial(p, n < 8 ? n : 8);
    hi = n > 8 ? simd_load_u16_partial(p + 8, n - 8) : _mm_setzero_si128();
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static inline simd256_v32i_8 simd256_load_i32_partial(const int32_t* p, size_t n)
{
    __m128i lo, hi;
    if (n >= 8) return _mm256_loadu_si256((const __m256i*)p);
    lo = simd_load_i32_partial(p, n < 4 ? n : 4);
    hi = n > 4 ? simd_load_i32_partial(p + 4, n - 4) : _mm_setzero_si128();
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}
static inline simd256_v32f_8 simd256_load_f32_partial(const float* p, size_t n)
{
    __m128 lo, hi;
    if (n >= 8) return _mm256_loadu_ps(p);
    lo = simd_load_f32_partial(p, n < 4 ? n : 4);
    hi = n > 4 ? simd_load_f32_partial(p + 4, n - 4) : _mm_setzero_ps();
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

static inline void simd256_store_u8_partial(uint8_t* p, simd256_v8u_32 v, size_t n)
{
    if (n >= 32) { _mm256_storeu_si256((__m256i*)p, v); return; }
    simd_store_u8_partial(p, _mm256_castsi256_si128(v), n < 16 ? n : 16);
    if (n > 16) simd_store_u8_partial(p + 16, _mm256_extracti128_si256(v, 1), n - 16);
}
static inline void simd256_store_u16_partial(uint16_t* p, simd256_v16u_16 v, size_t n)
{
    if (n >= 16) { _mm256_storeu_si256((__m256i*)p, v); return; }
    simd_store_u16_partial(p, _mm256_castsi256_si128(v), n < 8 ? n : 8);
    if (n > 8) simd_store_u16_partial(p + 8, _mm256_extracti128_si256(v, 1), n - 8);
}
static inline void simd256_store_i32_partial(int32_t* p, simd256_v32i_8 v, size_t n)
{
    if (n >= 8) { _mm256_storeu_si256((__m256i*)p, v); return; }
    simd_store_i32_partial(p, _mm256_castsi256_si128(v), n < 4 ? n : 4);
    if (n > 4) simd_store_i32_partial(p + 4, _mm256_extracti128_si256(v, 1), n - 4);
}
static inline void simd256_store_f32_partial(float* p, simd256_v32f_8 v, size_t n)
{
    if (n >= 8) { _mm256_storeu_ps(p, v); return; }
    simd_store_f32_partial(p, _mm256_castps256_ps128(v), n < 4 ? n : 4);
    if (n > 4) simd_store_f32_partial(p + 4, _mm256_extractf128_ps(v, 1), n - 4);
}

#else /* SIMD256_ARCH_NEON2 */
static inline simd256_v8u_32 simd256_load_u8_partial(const uint8_t* p, size_t n)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        simd256_v8u_32 r;
        svbool_t pg = svwhilelt_b8_u32(0, (uint32_t)(n < 32 ? n : 32));
        svuint8_t z = svld1_u8(pg, p);
        svst1_u8(svwhilelt_b8_u32(0, 32), (uint8_t*)&r, z);
        return r;
    }
#endif
    {
        simd256_v8u_32 r;
        r.lo = simd_load_u8_partial(p, n < 16 ? n : 16);
        r.hi = n > 16 ? simd_load_u8_partial(p + 16, n - 16) : vdupq_n_u8(0);
        return r;
    }
}
static inline simd256_v16u_16 simd256_load_u16_partial(const uint16_t* p, size_t n)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        simd256_v16u_16 r;
        svbool_t pg = svwhilelt_b16_u32(0, (uint32_t)(n < 16 ? n : 16));
        svuint16_t z = svld1_u16(pg, p);
        svst1_u16(svwhilelt_b16_u32(0, 16), (uint16_t*)&r, z);
        return r;
    }
#endif
    {
        simd256_v16u_16 r;
        r.lo = simd_load_u16_partial(p, n < 8 ? n : 8);
        r.hi = n > 8 ? simd_load_u16_partial(p + 8, n - 8) : vdupq_n_u16(0);
        return r;
    }
}
static inline simd256_v32i_8 simd256_load_i32_partial(const int32_t* p, size_t n)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        simd256_v32i_8 r;
        svbool_t pg = svwhilelt_b32_u32(0, (uint32_t)(n < 8 ? n : 8));
        svint32_t z = svld1_s32(pg, p);
        svst1_s32(svwhilelt_b32_u32(0, 8), (int32_t*)&r, z);
        return r;
    }
#endif
    {
        simd256_v32i_8 r;
        r.lo = simd_load_i32_partial(p, n < 4 ? n : 4);
        r.hi = n > 4 ? simd_load_i32_partial(p + 4, n - 4) : vdupq_n_s32(0);
        return r;
    }
}
static inline simd256_v32f_8 simd256_load_f32_partial(const float* p, size_t n)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        simd256_v32f_8 r;
        svbool_t pg = svwhilelt_b32_u32(0, (uint32_t)(n < 8 ? n : 8));
        svfloat32_t z = svld1_f32(pg, p);
        svst1_f32(svwhilelt_b32_u32(0, 8), (float*)&r, z);
        return r;
    }
#endif
    {
        simd256_v32f_8 r;
        r.lo = simd_load_f32_partial(p, n < 4 ? n : 4);
        r.hi = n > 4 ? simd_load_f32_partial(p + 4, n - 4) : vdupq_n_f32(0.0f);
        return r;
    }
}

static inline void simd256_store_u8_partial(uint8_t* p, simd256_v8u_32 v, size_t n)
{
    if (n >= 32) { simd256_store_u8(p, v); return; }
    if (n == 0) return;
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svuint8_t z = svld1_u8(svwhilelt_b8_u32(0, 32), (const uint8_t*)&v);
        svst1_u8(svwhilelt_b8_u32(0, (uint32_t)n), p, z);
        return;
    }
#endif
    simd_store_u8_partial(p, v.lo, n < 16 ? n : 16);
    if (n > 16) simd_store_u8_partial(p + 16, v.hi, n - 16);
}
static inline void simd256_store_u16_partial(uint16_t* p, simd256_v16u_16 v, size_t n)
{
    if (n >= 16) { simd256_store_u16(p, v); return; }
    if (n == 0) return;
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svuint16_t z = svld1_u16(svwhilelt_b16_u32(0, 16), (const uint16_t*)&v);
        svst1_u16(svwhilelt_b16_u32(0, (uint32_t)n), p, z);
        return;
    }
#endif
    simd_store_u16_partial(p, v.lo, n < 8 ? n : 8);
    if (n > 8) simd_store_u16_partial(p + 8, v.hi, n - 8);
}
static inline void simd256_store_i32_partial(int32_t* p, simd256_v32i_8 v, size_t n)
{
    if (n >= 8) { simd256_store_i32(p, v); return; }
    if (n == 0) return;
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svint32_t z = svld1_s32(svwhilelt_b32_u32(0, 8), (const int32_t*)&v);
        svst1_s32(svwhilelt_b32_u32(0, (uint32_t)n), p, z);
        return;
    }
#endif
    simd_store_i32_partial(p, v.lo, n < 4 ? n : 4);
    if (n > 4) simd_store_i32_partial(p + 4, v.hi, n - 4);
}
static inline void simd256_store_f32_partial(float* p, simd256_v32f_8 v, size_t n)
{
    if (n >= 8) { simd256_store_f32(p, v); return; }
    if (n == 0) return;
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svfloat32_t z = svld1_f32(svwhilelt_b32_u32(0, 8), (const float*)&v);
        svst1_f32(svwhilelt_b32_u32(0, (uint32_t)n), p, z);
        return;
    }
#endif
    simd_store_f32_partial(p, v.lo, n < 4 ? n : 4);
    if (n > 4) simd_store_f32_partial(p + 4, v.hi, n - 4);
}
#endif

/* `_safe` aliases mirror the 128-bit layer. */
#define simd256_load_u8_partial_safe   simd256_load_u8_partial
#define simd256_load_u16_partial_safe  simd256_load_u16_partial
#define simd256_load_i32_partial_safe  simd256_load_i32_partial
#define simd256_load_f32_partial_safe  simd256_load_f32_partial

/* ============================================================
 * Aligned load / store
 *
 * The caller must guarantee 32-byte alignment.  x86 AVX2 faults on a
 * misaligned 256-bit aligned access; NEON2 does not check, but the
 * contract is identical.  Only the 8/16/32-bit families are provided,
 * matching ccsimd.h.
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32  simd256_load_u8_aligned (const uint8_t*  p){ return _mm256_load_si256((const __m256i*)p); }
static inline simd256_v8i_32  simd256_load_i8_aligned (const int8_t*   p){ return _mm256_load_si256((const __m256i*)p); }
static inline simd256_v16u_16 simd256_load_u16_aligned(const uint16_t* p){ return _mm256_load_si256((const __m256i*)p); }
static inline simd256_v16i_16 simd256_load_i16_aligned(const int16_t*  p){ return _mm256_load_si256((const __m256i*)p); }
static inline simd256_v32i_8  simd256_load_i32_aligned(const int32_t*  p){ return _mm256_load_si256((const __m256i*)p); }
static inline simd256_v32f_8  simd256_load_f32_aligned(const float*    p){ return _mm256_load_ps(p); }

static inline void simd256_store_u8_aligned (uint8_t*  p, simd256_v8u_32  v){ _mm256_store_si256((__m256i*)p, v); }
static inline void simd256_store_i8_aligned (int8_t*   p, simd256_v8i_32  v){ _mm256_store_si256((__m256i*)p, v); }
static inline void simd256_store_u16_aligned(uint16_t* p, simd256_v16u_16 v){ _mm256_store_si256((__m256i*)p, v); }
static inline void simd256_store_i16_aligned(int16_t*  p, simd256_v16i_16 v){ _mm256_store_si256((__m256i*)p, v); }
static inline void simd256_store_i32_aligned(int32_t*  p, simd256_v32i_8  v){ _mm256_store_si256((__m256i*)p, v); }
static inline void simd256_store_f32_aligned(float*    p, simd256_v32f_8  v){ _mm256_store_ps(p, v); }

#else /* SIMD256_ARCH_NEON2 */
static inline simd256_v8u_32  simd256_load_u8_aligned (const uint8_t*  p){ return simd256_load_u8(p); }
static inline simd256_v8i_32  simd256_load_i8_aligned (const int8_t*   p){ return simd256_load_i8(p); }
static inline simd256_v16u_16 simd256_load_u16_aligned(const uint16_t* p){ return simd256_load_u16(p); }
static inline simd256_v16i_16 simd256_load_i16_aligned(const int16_t*  p){ return simd256_load_i16(p); }
static inline simd256_v32i_8  simd256_load_i32_aligned(const int32_t*  p){ return simd256_load_i32(p); }
static inline simd256_v32f_8  simd256_load_f32_aligned(const float*    p){ return simd256_load_f32(p); }

static inline void simd256_store_u8_aligned (uint8_t*  p, simd256_v8u_32  v){ simd256_store_u8(p, v); }
static inline void simd256_store_i8_aligned (int8_t*   p, simd256_v8i_32  v){ simd256_store_i8(p, v); }
static inline void simd256_store_u16_aligned(uint16_t* p, simd256_v16u_16 v){ simd256_store_u16(p, v); }
static inline void simd256_store_i16_aligned(int16_t*  p, simd256_v16i_16 v){ simd256_store_i16(p, v); }
static inline void simd256_store_i32_aligned(int32_t*  p, simd256_v32i_8  v){ simd256_store_i32(p, v); }
static inline void simd256_store_f32_aligned(float*    p, simd256_v32f_8  v){ simd256_store_f32(p, v); }
#endif

/* ============================================================
 * Streaming (non-temporal) store
 *
 * x86 AVX2 requires 32-byte alignment.  NEON2 has no non-temporal
 * store, so it falls back to a regular store.
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline void simd256_store_u8_stream (uint8_t*  p, simd256_v8u_32  v){ _mm256_stream_si256((__m256i*)p, v); }
static inline void simd256_store_i8_stream (int8_t*   p, simd256_v8i_32  v){ _mm256_stream_si256((__m256i*)p, v); }
static inline void simd256_store_u16_stream(uint16_t* p, simd256_v16u_16 v){ _mm256_stream_si256((__m256i*)p, v); }
static inline void simd256_store_i16_stream(int16_t*  p, simd256_v16i_16 v){ _mm256_stream_si256((__m256i*)p, v); }
static inline void simd256_store_i32_stream(int32_t*  p, simd256_v32i_8  v){ _mm256_stream_si256((__m256i*)p, v); }
static inline void simd256_store_f32_stream(float*    p, simd256_v32f_8  v){ _mm256_stream_ps(p, v); }
static inline void simd256_stream_fence(void){ _mm_sfence(); }
#else /* SIMD256_ARCH_NEON2 */
static inline void simd256_store_u8_stream(uint8_t* p, simd256_v8u_32 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svuint8_t z = svld1_u8(svwhilelt_b8_u32(0, 32), (const uint8_t*)&v);
        svstnt1_u8(svwhilelt_b8_u32(0, 32), p, z);
        return;
    }
#endif
    simd256_store_u8(p, v);
}
static inline void simd256_store_i8_stream(int8_t* p, simd256_v8i_32 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svint8_t z = svld1_s8(svwhilelt_b8_u32(0, 32), (const int8_t*)&v);
        svstnt1_s8(svwhilelt_b8_u32(0, 32), p, z);
        return;
    }
#endif
    simd256_store_i8(p, v);
}
static inline void simd256_store_u16_stream(uint16_t* p, simd256_v16u_16 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svuint16_t z = svld1_u16(svwhilelt_b16_u32(0, 16), (const uint16_t*)&v);
        svstnt1_u16(svwhilelt_b16_u32(0, 16), p, z);
        return;
    }
#endif
    simd256_store_u16(p, v);
}
static inline void simd256_store_i16_stream(int16_t* p, simd256_v16i_16 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svint16_t z = svld1_s16(svwhilelt_b16_u32(0, 16), (const int16_t*)&v);
        svstnt1_s16(svwhilelt_b16_u32(0, 16), p, z);
        return;
    }
#endif
    simd256_store_i16(p, v);
}
static inline void simd256_store_i32_stream(int32_t* p, simd256_v32i_8 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svint32_t z = svld1_s32(svwhilelt_b32_u32(0, 8), (const int32_t*)&v);
        svstnt1_s32(svwhilelt_b32_u32(0, 8), p, z);
        return;
    }
#endif
    simd256_store_i32(p, v);
}
static inline void simd256_store_f32_stream(float* p, simd256_v32f_8 v)
{
#if defined(SIMD256_SVE_FAST)
    if (svcntb() >= 32) {
        svfloat32_t z = svld1_f32(svwhilelt_b32_u32(0, 8), (const float*)&v);
        svstnt1_f32(svwhilelt_b32_u32(0, 8), p, z);
        return;
    }
#endif
    simd256_store_f32(p, v);
}
static inline void simd256_stream_fence(void){ }
#endif

/* ============================================================
 * Arithmetic, bitwise, shifts, compare/select, shuffle, hsum
 * ============================================================ */

#if defined(SIMD256_ARCH_AVX2)
#define SIMD256_PRIV_BINOP(name, type, op) \
    static inline type simd256_##name(type a, type b){ return op(a, b); }
#define SIMD256_PRIV_UNOP(name, type, op) \
    static inline type simd256_##name(type v){ return op(v); }

SIMD256_PRIV_BINOP(add_u8,   simd256_v8u_32,  _mm256_add_epi8)
SIMD256_PRIV_BINOP(add_i8,   simd256_v8i_32,  _mm256_add_epi8)
SIMD256_PRIV_BINOP(add_u16,  simd256_v16u_16, _mm256_add_epi16)
SIMD256_PRIV_BINOP(add_i16,  simd256_v16i_16, _mm256_add_epi16)
SIMD256_PRIV_BINOP(add_i32,  simd256_v32i_8,  _mm256_add_epi32)
SIMD256_PRIV_BINOP(add_f32,  simd256_v32f_8,  _mm256_add_ps)
SIMD256_PRIV_BINOP(add_i64,  simd256_v64i_4,  _mm256_add_epi64)
SIMD256_PRIV_BINOP(add_u64,  simd256_v64u_4,  _mm256_add_epi64)
SIMD256_PRIV_BINOP(add_f64,  simd256_v64f_4,  _mm256_add_pd)

SIMD256_PRIV_BINOP(sub_u8,   simd256_v8u_32,  _mm256_sub_epi8)
SIMD256_PRIV_BINOP(sub_i8,   simd256_v8i_32,  _mm256_sub_epi8)
SIMD256_PRIV_BINOP(sub_u16,  simd256_v16u_16, _mm256_sub_epi16)
SIMD256_PRIV_BINOP(sub_i16,  simd256_v16i_16, _mm256_sub_epi16)
SIMD256_PRIV_BINOP(sub_i32,  simd256_v32i_8,  _mm256_sub_epi32)
SIMD256_PRIV_BINOP(sub_f32,  simd256_v32f_8,  _mm256_sub_ps)
SIMD256_PRIV_BINOP(sub_u64,  simd256_v64u_4,  _mm256_sub_epi64)
SIMD256_PRIV_BINOP(sub_f64,  simd256_v64f_4,  _mm256_sub_pd)

SIMD256_PRIV_BINOP(mul_u16,  simd256_v16u_16, _mm256_mullo_epi16)
SIMD256_PRIV_BINOP(mul_i16,  simd256_v16i_16, _mm256_mullo_epi16)
SIMD256_PRIV_BINOP(mul_i32,  simd256_v32i_8,  _mm256_mullo_epi32)
SIMD256_PRIV_BINOP(mul_f32,  simd256_v32f_8,  _mm256_mul_ps)
SIMD256_PRIV_BINOP(mul_f64,  simd256_v64f_4,  _mm256_mul_pd)

SIMD256_PRIV_BINOP(min_u8,   simd256_v8u_32,  _mm256_min_epu8)
SIMD256_PRIV_BINOP(min_i8,   simd256_v8i_32,  _mm256_min_epi8)
SIMD256_PRIV_BINOP(min_u16,  simd256_v16u_16, _mm256_min_epu16)
SIMD256_PRIV_BINOP(min_i16,  simd256_v16i_16, _mm256_min_epi16)
SIMD256_PRIV_BINOP(min_i32,  simd256_v32i_8,  _mm256_min_epi32)
SIMD256_PRIV_BINOP(max_u8,   simd256_v8u_32,  _mm256_max_epu8)
SIMD256_PRIV_BINOP(max_i8,   simd256_v8i_32,  _mm256_max_epi8)
SIMD256_PRIV_BINOP(max_u16,  simd256_v16u_16, _mm256_max_epu16)
SIMD256_PRIV_BINOP(max_i16,  simd256_v16i_16, _mm256_max_epi16)
SIMD256_PRIV_BINOP(max_i32,  simd256_v32i_8,  _mm256_max_epi32)

SIMD256_PRIV_BINOP(adds_u8,  simd256_v8u_32,  _mm256_adds_epu8)
SIMD256_PRIV_BINOP(adds_i8,  simd256_v8i_32,  _mm256_adds_epi8)
SIMD256_PRIV_BINOP(adds_u16, simd256_v16u_16, _mm256_adds_epu16)
SIMD256_PRIV_BINOP(adds_i16, simd256_v16i_16, _mm256_adds_epi16)
SIMD256_PRIV_BINOP(subs_u8,  simd256_v8u_32,  _mm256_subs_epu8)
SIMD256_PRIV_BINOP(subs_i8,  simd256_v8i_32,  _mm256_subs_epi8)
SIMD256_PRIV_BINOP(subs_u16, simd256_v16u_16, _mm256_subs_epu16)
SIMD256_PRIV_BINOP(subs_i16, simd256_v16i_16, _mm256_subs_epi16)

SIMD256_PRIV_BINOP(avg_u8,     simd256_v8u_32,  _mm256_avg_epu8)
SIMD256_PRIV_BINOP(mulhi_u16,  simd256_v16u_16, _mm256_mulhi_epu16)

SIMD256_PRIV_BINOP(and_u8, simd256_v8u_32, _mm256_and_si256)
SIMD256_PRIV_BINOP(or_u8,  simd256_v8u_32, _mm256_or_si256)
SIMD256_PRIV_BINOP(xor_u8, simd256_v8u_32, _mm256_xor_si256)

SIMD256_PRIV_BINOP(cmp_eq_u8,  simd256_v8u_32,  _mm256_cmpeq_epi8)
SIMD256_PRIV_BINOP(cmp_eq_i8,  simd256_v8i_32,  _mm256_cmpeq_epi8)
SIMD256_PRIV_BINOP(cmp_eq_u16, simd256_v16u_16, _mm256_cmpeq_epi16)
SIMD256_PRIV_BINOP(cmp_eq_i16, simd256_v16i_16, _mm256_cmpeq_epi16)
SIMD256_PRIV_BINOP(cmp_eq_i32, simd256_v32i_8,  _mm256_cmpeq_epi32)
SIMD256_PRIV_BINOP(cmp_eq_i64, simd256_v64i_4,  _mm256_cmpeq_epi64)
SIMD256_PRIV_BINOP(cmp_eq_u64, simd256_v64u_4,  _mm256_cmpeq_epi64)

SIMD256_PRIV_BINOP(cmpgt_i8,  simd256_v8i_32,  _mm256_cmpgt_epi8)
SIMD256_PRIV_BINOP(cmpgt_i16, simd256_v16i_16, _mm256_cmpgt_epi16)
SIMD256_PRIV_BINOP(cmpgt_i32, simd256_v32i_8,  _mm256_cmpgt_epi32)

SIMD256_PRIV_BINOP(shuffle_u8,  simd256_v8u_32, _mm256_shuffle_epi8)
SIMD256_PRIV_BINOP(unpacklo_u8, simd256_v8u_32, _mm256_unpacklo_epi8)
SIMD256_PRIV_BINOP(unpackhi_u8, simd256_v8u_32, _mm256_unpackhi_epi8)

SIMD256_PRIV_UNOP(abs_i8,  simd256_v8i_32,  _mm256_abs_epi8)
SIMD256_PRIV_UNOP(abs_i16, simd256_v16i_16, _mm256_abs_epi16)
SIMD256_PRIV_UNOP(abs_i32, simd256_v32i_8,  _mm256_abs_epi32)

#else /* SIMD256_ARCH_NEON2 */
#define SIMD256_PRIV_BINOP(name, type, op) \
    static inline type simd256_##name(type a, type b){ type r; r.lo = op(a.lo, b.lo); r.hi = op(a.hi, b.hi); return r; }
#define SIMD256_PRIV_UNOP(name, type, op) \
    static inline type simd256_##name(type v){ type r; r.lo = op(v.lo); r.hi = op(v.hi); return r; }

SIMD256_PRIV_BINOP(add_u8,   simd256_v8u_32,  simd_add_u8)
SIMD256_PRIV_BINOP(add_i8,   simd256_v8i_32,  simd_add_i8)
SIMD256_PRIV_BINOP(add_u16,  simd256_v16u_16, simd_add_u16)
SIMD256_PRIV_BINOP(add_i16,  simd256_v16i_16, simd_add_i16)
SIMD256_PRIV_BINOP(add_i32,  simd256_v32i_8,  simd_add_i32)
SIMD256_PRIV_BINOP(add_f32,  simd256_v32f_8,  simd_add_f32)
SIMD256_PRIV_BINOP(add_i64,  simd256_v64i_4,  simd_add_i64)
SIMD256_PRIV_BINOP(add_u64,  simd256_v64u_4,  simd_add_u64)
SIMD256_PRIV_BINOP(add_f64,  simd256_v64f_4,  simd_add_f64)

SIMD256_PRIV_BINOP(sub_u8,   simd256_v8u_32,  simd_sub_u8)
SIMD256_PRIV_BINOP(sub_i8,   simd256_v8i_32,  simd_sub_i8)
SIMD256_PRIV_BINOP(sub_u16,  simd256_v16u_16, simd_sub_u16)
SIMD256_PRIV_BINOP(sub_i16,  simd256_v16i_16, simd_sub_i16)
SIMD256_PRIV_BINOP(sub_i32,  simd256_v32i_8,  simd_sub_i32)
SIMD256_PRIV_BINOP(sub_f32,  simd256_v32f_8,  simd_sub_f32)
SIMD256_PRIV_BINOP(sub_u64,  simd256_v64u_4,  simd_sub_u64)
SIMD256_PRIV_BINOP(sub_f64,  simd256_v64f_4,  simd_sub_f64)

SIMD256_PRIV_BINOP(mul_u16,  simd256_v16u_16, simd_mul_u16)
SIMD256_PRIV_BINOP(mul_i16,  simd256_v16i_16, simd_mul_i16)
SIMD256_PRIV_BINOP(mul_i32,  simd256_v32i_8,  simd_mul_i32)
SIMD256_PRIV_BINOP(mul_f32,  simd256_v32f_8,  simd_mul_f32)
SIMD256_PRIV_BINOP(mul_f64,  simd256_v64f_4,  simd_mul_f64)

SIMD256_PRIV_BINOP(min_u8,   simd256_v8u_32,  simd_min_u8)
SIMD256_PRIV_BINOP(min_i8,   simd256_v8i_32,  simd_min_i8)
SIMD256_PRIV_BINOP(min_u16,  simd256_v16u_16, simd_min_u16)
SIMD256_PRIV_BINOP(min_i16,  simd256_v16i_16, simd_min_i16)
SIMD256_PRIV_BINOP(min_i32,  simd256_v32i_8,  simd_min_i32)
SIMD256_PRIV_BINOP(max_u8,   simd256_v8u_32,  simd_max_u8)
SIMD256_PRIV_BINOP(max_i8,   simd256_v8i_32,  simd_max_i8)
SIMD256_PRIV_BINOP(max_u16,  simd256_v16u_16, simd_max_u16)
SIMD256_PRIV_BINOP(max_i16,  simd256_v16i_16, simd_max_i16)
SIMD256_PRIV_BINOP(max_i32,  simd256_v32i_8,  simd_max_i32)

SIMD256_PRIV_BINOP(adds_u8,  simd256_v8u_32,  simd_adds_u8)
SIMD256_PRIV_BINOP(adds_i8,  simd256_v8i_32,  simd_adds_i8)
SIMD256_PRIV_BINOP(adds_u16, simd256_v16u_16, simd_adds_u16)
SIMD256_PRIV_BINOP(adds_i16, simd256_v16i_16, simd_adds_i16)
SIMD256_PRIV_BINOP(subs_u8,  simd256_v8u_32,  simd_subs_u8)
SIMD256_PRIV_BINOP(subs_i8,  simd256_v8i_32,  simd_subs_i8)
SIMD256_PRIV_BINOP(subs_u16, simd256_v16u_16, simd_subs_u16)
SIMD256_PRIV_BINOP(subs_i16, simd256_v16i_16, simd_subs_i16)

SIMD256_PRIV_BINOP(avg_u8,     simd256_v8u_32,  simd_avg_u8)
SIMD256_PRIV_BINOP(mulhi_u16,  simd256_v16u_16, simd_mulhi_u16)

SIMD256_PRIV_BINOP(and_u8, simd256_v8u_32, simd_and_u8)
SIMD256_PRIV_BINOP(or_u8,  simd256_v8u_32, simd_or_u8)
SIMD256_PRIV_BINOP(xor_u8, simd256_v8u_32, simd_xor_u8)

SIMD256_PRIV_BINOP(cmp_eq_u8,  simd256_v8u_32,  simd_cmp_eq_u8)
SIMD256_PRIV_BINOP(cmp_eq_i8,  simd256_v8i_32,  simd_cmp_eq_i8)
SIMD256_PRIV_BINOP(cmp_eq_u16, simd256_v16u_16, simd_cmp_eq_u16)
SIMD256_PRIV_BINOP(cmp_eq_i16, simd256_v16i_16, simd_cmp_eq_i16)
SIMD256_PRIV_BINOP(cmp_eq_i32, simd256_v32i_8,  simd_cmp_eq_i32)
SIMD256_PRIV_BINOP(cmp_eq_i64, simd256_v64i_4,  simd_cmp_eq_i64)
SIMD256_PRIV_BINOP(cmp_eq_u64, simd256_v64u_4,  simd_cmp_eq_u64)

SIMD256_PRIV_BINOP(cmpgt_i8,  simd256_v8i_32,  simd_cmpgt_i8)
SIMD256_PRIV_BINOP(cmpgt_i16, simd256_v16i_16, simd_cmpgt_i16)
SIMD256_PRIV_BINOP(cmpgt_i32, simd256_v32i_8,  simd_cmpgt_i32)

SIMD256_PRIV_BINOP(shuffle_u8,  simd256_v8u_32, simd_shuffle_u8)
SIMD256_PRIV_BINOP(unpacklo_u8, simd256_v8u_32, simd_unpacklo_u8)
SIMD256_PRIV_BINOP(unpackhi_u8, simd256_v8u_32, simd_unpackhi_u8)

SIMD256_PRIV_UNOP(abs_i8,  simd256_v8i_32,  simd_abs_i8)
SIMD256_PRIV_UNOP(abs_i16, simd256_v16i_16, simd_abs_i16)
SIMD256_PRIV_UNOP(abs_i32, simd256_v32i_8,  simd_abs_i32)

#endif /* SIMD256_ARCH_AVX2 */

#undef SIMD256_PRIV_BINOP
#undef SIMD256_PRIV_UNOP

/* ============================================================
 * andnot / not (128-bit bit container)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32 simd256_andnot_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{ return _mm256_andnot_si256(b, a); }
static inline simd256_v8u_32 simd256_not_u8(simd256_v8u_32 v)
{ return _mm256_xor_si256(v, _mm256_set1_epi8(-1)); }
#else
static inline simd256_v8u_32 simd256_andnot_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{ simd256_v8u_32 r; r.lo = simd_andnot_u8(a.lo, b.lo); r.hi = simd_andnot_u8(a.hi, b.hi); return r; }
static inline simd256_v8u_32 simd256_not_u8(simd256_v8u_32 v)
{ simd256_v8u_32 r; r.lo = simd_not_u8(v.lo); r.hi = simd_not_u8(v.hi); return r; }
#endif

/* ============================================================
 * Unsigned greater-than (sign-bit bias on AVX2)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32 simd256_cmpgt_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{
    __m256i bias = _mm256_set1_epi8((char)0x80);
    return _mm256_cmpgt_epi8(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
}
static inline simd256_v16u_16 simd256_cmpgt_u16(simd256_v16u_16 a, simd256_v16u_16 b)
{
    __m256i bias = _mm256_set1_epi16((short)0x8000);
    return _mm256_cmpgt_epi16(_mm256_xor_si256(a, bias), _mm256_xor_si256(b, bias));
}
#else
static inline simd256_v8u_32 simd256_cmpgt_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{ simd256_v8u_32 r; r.lo = simd_cmpgt_u8(a.lo, b.lo); r.hi = simd_cmpgt_u8(a.hi, b.hi); return r; }
static inline simd256_v16u_16 simd256_cmpgt_u16(simd256_v16u_16 a, simd256_v16u_16 b)
{ simd256_v16u_16 r; r.lo = simd_cmpgt_u16(a.lo, b.lo); r.hi = simd_cmpgt_u16(a.hi, b.hi); return r; }
#endif

/* ============================================================
 * Select (mask ? a : b, keyed off the element sign bit)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v8u_32 simd256_select_u8(simd256_v8u_32 m, simd256_v8u_32 a, simd256_v8u_32 b)
{ return _mm256_blendv_epi8(b, a, m); }
static inline simd256_v8i_32 simd256_select_i8(simd256_v8i_32 m, simd256_v8i_32 a, simd256_v8i_32 b)
{ return _mm256_blendv_epi8(b, a, m); }
static inline simd256_v16u_16 simd256_select_u16(simd256_v16u_16 m, simd256_v16u_16 a, simd256_v16u_16 b)
{ return _mm256_blendv_epi8(b, a, _mm256_srai_epi16(m, 15)); }
static inline simd256_v16i_16 simd256_select_i16(simd256_v16i_16 m, simd256_v16i_16 a, simd256_v16i_16 b)
{ return _mm256_blendv_epi8(b, a, _mm256_srai_epi16(m, 15)); }
static inline simd256_v32i_8 simd256_select_i32(simd256_v32i_8 m, simd256_v32i_8 a, simd256_v32i_8 b)
{ return _mm256_blendv_epi8(b, a, _mm256_srai_epi32(m, 31)); }
#else
static inline simd256_v8u_32 simd256_select_u8(simd256_v8u_32 m, simd256_v8u_32 a, simd256_v8u_32 b)
{ simd256_v8u_32 r; r.lo = simd_select_u8(m.lo, a.lo, b.lo); r.hi = simd_select_u8(m.hi, a.hi, b.hi); return r; }
static inline simd256_v8i_32 simd256_select_i8(simd256_v8i_32 m, simd256_v8i_32 a, simd256_v8i_32 b)
{ simd256_v8i_32 r; r.lo = simd_select_i8(m.lo, a.lo, b.lo); r.hi = simd_select_i8(m.hi, a.hi, b.hi); return r; }
static inline simd256_v16u_16 simd256_select_u16(simd256_v16u_16 m, simd256_v16u_16 a, simd256_v16u_16 b)
{ simd256_v16u_16 r; r.lo = simd_select_u16(m.lo, a.lo, b.lo); r.hi = simd_select_u16(m.hi, a.hi, b.hi); return r; }
static inline simd256_v16i_16 simd256_select_i16(simd256_v16i_16 m, simd256_v16i_16 a, simd256_v16i_16 b)
{ simd256_v16i_16 r; r.lo = simd_select_i16(m.lo, a.lo, b.lo); r.hi = simd_select_i16(m.hi, a.hi, b.hi); return r; }
static inline simd256_v32i_8 simd256_select_i32(simd256_v32i_8 m, simd256_v32i_8 a, simd256_v32i_8 b)
{ simd256_v32i_8 r; r.lo = simd_select_i32(m.lo, a.lo, b.lo); r.hi = simd_select_i32(m.hi, a.hi, b.hi); return r; }
#endif

/* ============================================================
 * Mixed-sign byte operations
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v16i_16 simd256_maddubs_u8(simd256_v8u_32 a, simd256_v8i_32 b)
{ return _mm256_maddubs_epi16(a, b); }
static inline simd256_v8u_32 simd256_packus_i16(simd256_v16i_16 a, simd256_v16i_16 b)
{ return _mm256_packus_epi16(a, b); }
static inline simd256_v32i_8 simd256_madd_i16(simd256_v16i_16 a, simd256_v16i_16 b)
{ return _mm256_madd_epi16(a, b); }
static inline simd256_v64u_4 simd256_sad_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{ return _mm256_sad_epu8(a, b); }
#else
#if defined(__ARM_FEATURE_MATMUL_INT8)
/* I8MM: unsigned x signed dot product.  Interleave each byte with zero so
 * every 32-bit dot lane sums exactly one adjacent byte pair; vqmovn_s32
 * provides the int16 saturation required by maddubs_u8. */
static inline simd_v16i_8 simd256_priv_maddubs_u8_i8mm(uint8x16_t a, int8x16_t b)
{
    uint8x16_t zero_u8 = vdupq_n_u8(0);
    int8x16_t zero_s8 = vdupq_n_s8(0);
    int32x4_t lo = vusdotq_s32(vdupq_n_s32(0),
                               vzip1q_u8(a, zero_u8),
                               vzip1q_s8(b, zero_s8));
    int32x4_t hi = vusdotq_s32(vdupq_n_s32(0),
                               vzip2q_u8(a, zero_u8),
                               vzip2q_s8(b, zero_s8));
    return vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi));
}
#endif

#if defined(__ARM_FEATURE_DOTPROD)
/* DotProd: vdotq_u32 gives four 4-byte sums; vpadd_u32 combines them into
 * the two 8-byte sums expected by the sad_u8 layout. */
static inline uint64x2_t simd256_priv_sad_u8_dotprod(uint8x16_t a, uint8x16_t b)
{
    uint8x16_t d = vabdq_u8(a, b);
    uint32x4_t s = vdotq_u32(vdupq_n_u32(0), d, vdupq_n_u8(1));
    uint32x2_t pair = vpadd_u32(vget_low_u32(s), vget_high_u32(s));
    return vmovl_u32(pair);
}
#endif

static inline simd256_v16i_16 simd256_maddubs_u8(simd256_v8u_32 a, simd256_v8i_32 b)
{
    simd256_v16i_16 r;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    r.lo = simd256_priv_maddubs_u8_i8mm(a.lo, b.lo);
    r.hi = simd256_priv_maddubs_u8_i8mm(a.hi, b.hi);
#else
    r.lo = simd_maddubs_u8(a.lo, b.lo);
    r.hi = simd_maddubs_u8(a.hi, b.hi);
#endif
    return r;
}
static inline simd256_v8u_32 simd256_packus_i16(simd256_v16i_16 a, simd256_v16i_16 b)
{ simd256_v8u_32 r; r.lo = simd_packus_i16(a.lo, b.lo); r.hi = simd_packus_i16(a.hi, b.hi); return r; }
static inline simd256_v32i_8 simd256_madd_i16(simd256_v16i_16 a, simd256_v16i_16 b)
{ simd256_v32i_8 r; r.lo = simd_madd_i16(a.lo, b.lo); r.hi = simd_madd_i16(a.hi, b.hi); return r; }
static inline simd256_v64u_4 simd256_sad_u8(simd256_v8u_32 a, simd256_v8u_32 b)
{
    simd256_v64u_4 r;
#if defined(__ARM_FEATURE_DOTPROD)
    r.lo = simd256_priv_sad_u8_dotprod(a.lo, b.lo);
    r.hi = simd256_priv_sad_u8_dotprod(a.hi, b.hi);
#else
    r.lo = vreinterpretq_u64_u16(simd_sad_u8(a.lo, b.lo));
    r.hi = vreinterpretq_u64_u16(simd_sad_u8(a.hi, b.hi));
#endif
    return r;
}
#endif

/* ============================================================
 * Shifts (runtime count; count must stay below the element width)
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline simd256_v16u_16 simd256_shl_u16(simd256_v16u_16 v, int n)
{ return _mm256_sll_epi16(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v16i_16 simd256_shl_i16(simd256_v16i_16 v, int n)
{ return _mm256_sll_epi16(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v32i_8 simd256_shl_i32(simd256_v32i_8 v, int n)
{ return _mm256_sll_epi32(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v16u_16 simd256_shr_u16(simd256_v16u_16 v, int n)
{ return _mm256_srl_epi16(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v16i_16 simd256_srl_i16(simd256_v16i_16 v, int n)
{ return _mm256_srl_epi16(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v32i_8 simd256_srl_i32(simd256_v32i_8 v, int n)
{ return _mm256_srl_epi32(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v16i_16 simd256_sra_i16(simd256_v16i_16 v, int n)
{ return _mm256_sra_epi16(v, _mm_cvtsi32_si128(n)); }
static inline simd256_v32i_8 simd256_sra_i32(simd256_v32i_8 v, int n)
{ return _mm256_sra_epi32(v, _mm_cvtsi32_si128(n)); }
#else
static inline simd256_v16u_16 simd256_shl_u16(simd256_v16u_16 v, int n)
{ simd256_v16u_16 r; int16x8_t c = vdupq_n_s16((int16_t)n); r.lo = vshlq_u16(v.lo, c); r.hi = vshlq_u16(v.hi, c); return r; }
static inline simd256_v16i_16 simd256_shl_i16(simd256_v16i_16 v, int n)
{ simd256_v16i_16 r; int16x8_t c = vdupq_n_s16((int16_t)n); r.lo = vshlq_s16(v.lo, c); r.hi = vshlq_s16(v.hi, c); return r; }
static inline simd256_v32i_8 simd256_shl_i32(simd256_v32i_8 v, int n)
{ simd256_v32i_8 r; int32x4_t c = vdupq_n_s32(n); r.lo = vshlq_s32(v.lo, c); r.hi = vshlq_s32(v.hi, c); return r; }
static inline simd256_v16u_16 simd256_shr_u16(simd256_v16u_16 v, int n)
{ simd256_v16u_16 r; int16x8_t c = vdupq_n_s16((int16_t)-n); r.lo = vshlq_u16(v.lo, c); r.hi = vshlq_u16(v.hi, c); return r; }
static inline simd256_v16i_16 simd256_srl_i16(simd256_v16i_16 v, int n)
{
    simd256_v16i_16 r; int16x8_t c = vdupq_n_s16((int16_t)-n);
    r.lo = vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(v.lo), c));
    r.hi = vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(v.hi), c));
    return r;
}
static inline simd256_v32i_8 simd256_srl_i32(simd256_v32i_8 v, int n)
{
    simd256_v32i_8 r; int32x4_t c = vdupq_n_s32(-n);
    r.lo = vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(v.lo), c));
    r.hi = vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(v.hi), c));
    return r;
}
static inline simd256_v16i_16 simd256_sra_i16(simd256_v16i_16 v, int n)
{ simd256_v16i_16 r; int16x8_t c = vdupq_n_s16((int16_t)-n); r.lo = vshlq_s16(v.lo, c); r.hi = vshlq_s16(v.hi, c); return r; }
static inline simd256_v32i_8 simd256_sra_i32(simd256_v32i_8 v, int n)
{ simd256_v32i_8 r; int32x4_t c = vdupq_n_s32(-n); r.lo = vshlq_s32(v.lo, c); r.hi = vshlq_s32(v.hi, c); return r; }
#endif

/* ============================================================
 * Movemask
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline uint32_t simd256_movemask_u8(simd256_v8u_32 v)
{ return (uint32_t)_mm256_movemask_epi8(v); }
#else
static inline uint32_t simd256_movemask_u8(simd256_v8u_32 v)
{ return simd_movemask_u8(v.lo) | (simd_movemask_u8(v.hi) << 16); }
#endif

/* ============================================================
 * Horizontal sum
 * ============================================================ */
#if defined(SIMD256_ARCH_AVX2)
static inline int32_t simd256_hsum_i32(simd256_v32i_8 v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return simd_hsum_i32(_mm_add_epi32(lo, hi));
}
static inline float simd256_hsum_f32(simd256_v32f_8 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    return simd_hsum_f32(lo) + simd_hsum_f32(hi);
}
static inline int64_t simd256_hsum_i64(simd256_v64i_4 v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return simd_hsum_i64(_mm_add_epi64(lo, hi));
}
static inline uint64_t simd256_hsum_u64(simd256_v64u_4 v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return simd_hsum_u64(_mm_add_epi64(lo, hi));
}
static inline double simd256_hsum_f64(simd256_v64f_4 v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    return simd_hsum_f64(lo) + simd_hsum_f64(hi);
}
#else
static inline int32_t simd256_hsum_i32(simd256_v32i_8 v)
{ return (int32_t)((uint32_t)simd_hsum_i32(v.lo) + (uint32_t)simd_hsum_i32(v.hi)); }
static inline float simd256_hsum_f32(simd256_v32f_8 v)
{ return simd_hsum_f32(v.lo) + simd_hsum_f32(v.hi); }
static inline int64_t simd256_hsum_i64(simd256_v64i_4 v)
{ return (int64_t)((uint64_t)simd_hsum_i64(v.lo) + (uint64_t)simd_hsum_i64(v.hi)); }
static inline uint64_t simd256_hsum_u64(simd256_v64u_4 v)
{ return simd_hsum_u64(v.lo) + simd_hsum_u64(v.hi); }
static inline double simd256_hsum_f64(simd256_v64f_4 v)
{ return simd_hsum_f64(v.lo) + simd_hsum_f64(v.hi); }
#endif

/* ============================================================
 * Runtime ISA detection
 *
 * The backend is selected at compile time.  These helpers report CPU
 * capability for callers that dispatch between separately compiled
 * 256-bit and 128-bit/scalar translation units.  They cannot make a
 * binary compiled with AVX2 safe on a CPU without AVX2.
 * ============================================================ */
static inline int simd256_runtime_has_avx2(void)
{
#if defined(SIMD256_ARCH_AVX2)
#  if defined(_MSC_VER)
    int info[4];
    __cpuidex(info, 7, 0);
    return (info[1] >> 5) & 1;   /* EBX bit 5 = AVX2 */
#  elif defined(__GNUC__) || defined(__clang__)
#    if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#    endif
    return __builtin_cpu_supports("avx2") ? 1 : 0;
#  else
    return 0;
#  endif
#else
    return 0;
#endif
}

static inline int simd256_runtime_has_neon2(void)
{
#if defined(SIMD256_ARCH_NEON2)
    return 1;
#else
    return 0;
#endif
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* CCSIMD2_H */
