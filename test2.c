/*
 * test2.c — correctness tests for ccsimd2.h (256-bit layer)
 *
 * Build (x86_64 AVX2):
 *   cc -std=c11 -O2 -mavx2 -I. test2.c -o test2
 * Build (AArch64 NEON):
 *   cc -std=c11 -O2 -I. test2.c -o test2
 *
 * test2.c is intentionally independent from test.c.  It covers the
 * load/store/set1/partial/aligned/stream skeleton first; arithmetic
 * differential tests are added in the Phase 1 slice.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <time.h>

#if defined(CCSIMD_FORCE_SCALAR) || \
    !(defined(__AVX2__) || defined(_M_ARM64) || \
      ((defined(__ARM_NEON) || defined(__ARM_NEON__)) && \
       (defined(__aarch64__) || (defined(__ARM_ARCH) && __ARM_ARCH >= 8))))
/* ccsimd2.h has no scalar fallback.  The test binary still builds in
 * configurations without a 256-bit backend so the build matrix stays
 * uniform; ccsimd2.h itself is a hard #error when included directly.
 * Do not include ccsimd.h here: 32-bit x86 builds without -msse4.1 would
 * emit the scalar #warning and fail under -Werror. */
int main(int argc, char** argv)
{
    (void)argc; (void)argv;
    printf("SKIP: ccsimd2 requires x86 AVX2 or AArch64 NEON\n");
    return 0;
}
#else
#include "ccsimd2.h"

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

/* ============================================================
 * Test helpers (copied from test.c on purpose; no shared header yet)
 * ============================================================ */
static int g_fail = 0;
static volatile uint32_t g_sink = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

#define CHECK_MEM(a, b, n, msg) do { \
    if (memcmp((a), (b), (n)) != 0) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

static uint32_t rng_state = 0x9E3779B9u;
static uint32_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static uint8_t  rnd_u8 (void){ return (uint8_t) rng_next(); }
static uint16_t rnd_u16(void){ return (uint16_t)rng_next(); }
static int32_t  rnd_i32(void){ return (int32_t) rng_next(); }
static int64_t  rnd_i64(void){ return (int64_t)(((uint64_t)rng_next() << 32) | rng_next()); }
static float    rnd_f32(void){ return (float)((int32_t)rng_next()) / 65536.0f; }
static double   rnd_f64(void){ return (double)((int32_t)rng_next()) / 65536.0; }

#if defined(_WIN32)
#include <windows.h>
static double now_ns(void)
{
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e9 / (double)freq.QuadPart;
}
#else
static double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

static void* aligned32_ptr(void* raw)
{
    return (void*)(((uintptr_t)raw + 31u) & ~(uintptr_t)31u);
}

/* ============================================================
 * Type layout / alignment contract
 *
 * The header enforces these at compile time; this test records the
 * values in the binary and catches a toolchain that drops or ignores
 * the aligned/may_alias typedef attributes.
 * ============================================================ */
#if defined(_MSC_VER)
#  define TEST2_ALIGNOF(T) __alignof(T)
#else
#  define TEST2_ALIGNOF(T) __alignof__(T)
#endif

static void test2_layout(void)
{
    simd256_v8u_32 arr[2] = {0};

    CHECK(sizeof(simd256_v8u_32)  == 32, "sizeof v8u_32");
    CHECK(sizeof(simd256_v16u_16) == 32, "sizeof v16u_16");
    CHECK(sizeof(simd256_v32i_8)  == 32, "sizeof v32i_8");
    CHECK(sizeof(simd256_v32f_8)  == 32, "sizeof v32f_8");
    CHECK(sizeof(simd256_v64f_4)  == 32, "sizeof v64f_4");

    CHECK(TEST2_ALIGNOF(simd256_v8u_32)  == 32, "alignof v8u_32");
    CHECK(TEST2_ALIGNOF(simd256_v16u_16) == 32, "alignof v16u_16");
    CHECK(TEST2_ALIGNOF(simd256_v32i_8)  == 32, "alignof v32i_8");
    CHECK(TEST2_ALIGNOF(simd256_v32f_8)  == 32, "alignof v32f_8");
    CHECK(TEST2_ALIGNOF(simd256_v64f_4)  == 32, "alignof v64f_4");

    printf("layout: sizeof(v8u_32)=%zu alignof(v8u_32)=%zu stride=%zu\n",
           sizeof(simd256_v8u_32), (size_t)TEST2_ALIGNOF(simd256_v8u_32),
           (size_t)((uintptr_t)&arr[1] - (uintptr_t)&arr[0]));

    CHECK(sizeof(arr) == 64, "array size");
    CHECK(simd256_is_aligned32(&arr[0]), "array[0] 32-byte aligned");
    CHECK(simd256_is_aligned32(&arr[1]), "array[1] 32-byte aligned");
    CHECK((size_t)((uintptr_t)&arr[1] - (uintptr_t)&arr[0]) == 32,
          "array element stride");

#if defined(SIMD256_ARCH_NEON2)
    CHECK(offsetof(simd256_v8u_32, lo) == 0,  "NEON2 lo offset");
    CHECK(offsetof(simd256_v8u_32, hi) == 16, "NEON2 hi offset");
    CHECK(offsetof(simd256_v32f_8, hi) == 16, "NEON2 f32 hi offset");
#endif
}

/* ============================================================
 * Load / store
 * ============================================================ */
static void test2_load_store(void)
{
    uint8_t  a8[32],  o8[32];
    int8_t   ai8[32], oi8[32];
    uint16_t a16[16], o16[16];
    int16_t  ai16[16], oi16[16];
    int32_t  a32[8],  o32[8];
    float    af32[8], of32[8];
    int64_t  a64[4],  o64[4];
    uint64_t au64[4], ou64[4];
    double   af64[4], of64[4];
    int i;

    for (i = 0; i < 32; i++) { a8[i] = rnd_u8(); ai8[i] = (int8_t)rnd_u8(); }
    for (i = 0; i < 16; i++) { a16[i] = rnd_u16(); ai16[i] = (int16_t)rnd_u16(); }
    for (i = 0; i < 8;  i++) { a32[i] = rnd_i32(); af32[i] = rnd_f32(); }
    for (i = 0; i < 4;  i++) { a64[i] = rnd_i64(); au64[i] = (uint64_t)rnd_i64(); af64[i] = rnd_f64(); }

    simd256_store_u8 (o8,   simd256_load_u8 (a8));    CHECK_MEM(a8,   o8,   32, "load/store u8");
    simd256_store_i8 (oi8,  simd256_load_i8 (ai8));   CHECK_MEM(ai8,  oi8,  32, "load/store i8");
    simd256_store_u16(o16,  simd256_load_u16(a16));   CHECK_MEM(a16,  o16,  32, "load/store u16");
    simd256_store_i16(oi16, simd256_load_i16(ai16));  CHECK_MEM(ai16, oi16, 32, "load/store i16");
    simd256_store_i32(o32,  simd256_load_i32(a32));   CHECK_MEM(a32,  o32,  32, "load/store i32");
    simd256_store_f32(of32, simd256_load_f32(af32));  CHECK_MEM(af32, of32, 32, "load/store f32");
    simd256_store_i64(o64,  simd256_load_i64(a64));   CHECK_MEM(a64,  o64,  32, "load/store i64");
    simd256_store_u64(ou64, simd256_load_u64(au64));  CHECK_MEM(au64, ou64, 32, "load/store u64");
    simd256_store_f64(of64, simd256_load_f64(af64));  CHECK_MEM(af64, of64, 32, "load/store f64");
}

/* ============================================================
 * set1
 * ============================================================ */
static void test2_set1(void)
{
    uint8_t  o8[32];
    uint16_t o16[16];
    int32_t  o32[8];
    float    of32[8];
    int64_t  o64[4];
    double   of64[4];
    int i;

    simd256_store_u8(o8, simd256_set1_u8(0x5A));
    for (i = 0; i < 32; i++) CHECK(o8[i] == 0x5A, "set1 u8");

    simd256_store_u16(o16, simd256_set1_u16(0x1234));
    for (i = 0; i < 16; i++) CHECK(o16[i] == 0x1234, "set1 u16");

    simd256_store_i32(o32, simd256_set1_i32(-123456));
    for (i = 0; i < 8; i++) CHECK(o32[i] == -123456, "set1 i32");

    simd256_store_f32(of32, simd256_set1_f32(1.5f));
    for (i = 0; i < 8; i++) CHECK(of32[i] == 1.5f, "set1 f32");

    simd256_store_i64(o64, simd256_set1_i64(-1234567890123LL));
    for (i = 0; i < 4; i++) CHECK(o64[i] == -1234567890123LL, "set1 i64");

    simd256_store_f64(of64, simd256_set1_f64(2.5));
    for (i = 0; i < 4; i++) CHECK(of64[i] == 2.5, "set1 f64");
}

/* ============================================================
 * Partial load / store
 * ============================================================ */
static void test2_partial(void)
{
    uint8_t  in8[32],  out8[32];
    uint16_t in16[16], out16[16];
    int32_t  in32[8],  out32[8];
    float    in32f[8], out32f[8];
    size_t n;
    int i;

    for (i = 0; i < 32; i++) in8[i] = (uint8_t)(0x10 + i);
    for (i = 0; i < 16; i++) in16[i] = (uint16_t)(0x1000 + i);
    for (i = 0; i < 8;  i++) in32[i] = (int32_t)(0x20000000 + i);
    for (i = 0; i < 8;  i++) in32f[i] = (float)i + 0.5f;

    for (n = 0; n <= 32; n++) {
        size_t keep = n < 32 ? n : 32;
        for (i = 0; i < 32; i++) out8[i] = 0xEE;
        simd256_store_u8(out8, simd256_load_u8_partial(in8, n));
        for (i = 0; i < (int)keep; i++) CHECK(out8[i] == in8[i], "partial load u8 data");
        for (i = (int)keep; i < 32; i++) CHECK(out8[i] == 0, "partial load u8 zero");
    }
    for (n = 0; n <= 32; n++) {
        size_t keep = n < 32 ? n : 32;
        simd256_v8u_32 v = simd256_set1_u8(0x77);
        for (i = 0; i < 32; i++) out8[i] = 0xEE;
        simd256_store_u8_partial(out8, v, n);
        for (i = 0; i < (int)keep; i++) CHECK(out8[i] == 0x77, "partial store u8 written");
        for (i = (int)keep; i < 32; i++) CHECK(out8[i] == 0xEE, "partial store u8 untouched");
    }

    for (n = 0; n <= 16; n++) {
        size_t keep = n < 16 ? n : 16;
        for (i = 0; i < 16; i++) out16[i] = 0xEEEE;
        simd256_store_u16(out16, simd256_load_u16_partial(in16, n));
        for (i = 0; i < (int)keep; i++) CHECK(out16[i] == in16[i], "partial load u16 data");
        for (i = (int)keep; i < 16; i++) CHECK(out16[i] == 0, "partial load u16 zero");
    }
    for (n = 0; n <= 16; n++) {
        size_t keep = n < 16 ? n : 16;
        simd256_v16u_16 v = simd256_set1_u16(0x7777);
        for (i = 0; i < 16; i++) out16[i] = 0xEEEE;
        simd256_store_u16_partial(out16, v, n);
        for (i = 0; i < (int)keep; i++) CHECK(out16[i] == 0x7777, "partial store u16 written");
        for (i = (int)keep; i < 16; i++) CHECK(out16[i] == 0xEEEE, "partial store u16 untouched");
    }

    for (n = 0; n <= 8; n++) {
        size_t keep = n < 8 ? n : 8;
        for (i = 0; i < 8; i++) out32[i] = -1;
        simd256_store_i32(out32, simd256_load_i32_partial(in32, n));
        for (i = 0; i < (int)keep; i++) CHECK(out32[i] == in32[i], "partial load i32 data");
        for (i = (int)keep; i < 8; i++) CHECK(out32[i] == 0, "partial load i32 zero");
    }
    for (n = 0; n <= 8; n++) {
        size_t keep = n < 8 ? n : 8;
        simd256_v32i_8 v = simd256_set1_i32(0x77777777);
        for (i = 0; i < 8; i++) out32[i] = -1;
        simd256_store_i32_partial(out32, v, n);
        for (i = 0; i < (int)keep; i++) CHECK(out32[i] == 0x77777777, "partial store i32 written");
        for (i = (int)keep; i < 8; i++) CHECK(out32[i] == -1, "partial store i32 untouched");
    }

    for (n = 0; n <= 8; n++) {
        size_t keep = n < 8 ? n : 8;
        for (i = 0; i < 8; i++) out32f[i] = -1.0f;
        simd256_store_f32(out32f, simd256_load_f32_partial(in32f, n));
        for (i = 0; i < (int)keep; i++) CHECK(out32f[i] == in32f[i], "partial load f32 data");
        for (i = (int)keep; i < 8; i++) CHECK(out32f[i] == 0.0f, "partial load f32 zero");
    }
    for (n = 0; n <= 8; n++) {
        size_t keep = n < 8 ? n : 8;
        simd256_v32f_8 v = simd256_set1_f32(3.5f);
        for (i = 0; i < 8; i++) out32f[i] = -1.0f;
        simd256_store_f32_partial(out32f, v, n);
        for (i = 0; i < (int)keep; i++) CHECK(out32f[i] == 3.5f, "partial store f32 written");
        for (i = (int)keep; i < 8; i++) CHECK(out32f[i] == -1.0f, "partial store f32 untouched");
    }

    /* n > lanes clamps to the full width. */
    {
        uint8_t big[32];
        for (i = 0; i < 32; i++) out8[i] = 0xEE;
        simd256_store_u8(out8, simd256_load_u8_partial(in8, 100));
        for (i = 0; i < 32; i++) CHECK(out8[i] == in8[i], "partial load u8 clamp");
        for (i = 0; i < 32; i++) big[i] = 0xEE;
        simd256_store_u8_partial(big, simd256_set1_u8(0x33), 100);
        for (i = 0; i < 32; i++) CHECK(big[i] == 0x33, "partial store u8 clamp");
    }
}

/* ============================================================
 * Guard-page: any read/write past p[n-1] must fault.
 * ============================================================ */
#if !defined(_WIN32)
static void test2_partial_guard_page(void)
{
    long page = sysconf(_SC_PAGESIZE);
    void* mem = NULL;
    uint8_t* base;
    uint8_t* end;
    size_t n;
    int i;

    if (page <= 0) { CHECK(0, "guard page size"); return; }
    if (posix_memalign(&mem, (size_t)page, (size_t)page * 2) != 0) {
        CHECK(0, "guard page alloc");
        return;
    }
    base = (uint8_t*)mem;
    if (mprotect(base + page, (size_t)page, PROT_NONE) != 0) {
        free(mem);
        CHECK(0, "guard page mprotect");
        return;
    }
    end = base + page;

    /* u8 partial load: n = 1..31 */
    for (n = 1; n < 32; n++) {
        uint8_t* p = end - n;
        uint8_t out[32];
        for (i = 0; i < (int)n; i++) p[i] = (uint8_t)(0x40 + i);
        for (i = 0; i < 32; i++) out[i] = 0xEE;
        simd256_store_u8(out, simd256_load_u8_partial(p, n));
        for (i = 0; i < (int)n; i++) CHECK(out[i] == (uint8_t)(0x40 + i), "guard load u8 data");
        for (i = (int)n; i < 32; i++) CHECK(out[i] == 0, "guard load u8 zero");
    }

    /* u8 partial store: n = 1..31 */
    for (n = 1; n < 32; n++) {
        uint8_t* p = end - n;
        simd256_store_u8_partial(p, simd256_set1_u8(0x55), n);
        for (i = 0; i < (int)n; i++) CHECK(p[i] == 0x55, "guard store u8");
        g_sink += p[0];
    }

    /* u16: n = 1..15 */
    for (n = 1; n < 16; n++) {
        uint16_t* p = (uint16_t*)(void*)(end - n * sizeof(uint16_t));
        uint16_t out[16];
        for (i = 0; i < (int)n; i++) p[i] = (uint16_t)(0x6000 + i);
        for (i = 0; i < 16; i++) out[i] = 0xEEEE;
        simd256_store_u16(out, simd256_load_u16_partial(p, n));
        for (i = 0; i < (int)n; i++) CHECK(out[i] == (uint16_t)(0x6000 + i), "guard load u16 data");
        for (i = (int)n; i < 16; i++) CHECK(out[i] == 0, "guard load u16 zero");
    }
    for (n = 1; n < 16; n++) {
        uint16_t* p = (uint16_t*)(void*)(end - n * sizeof(uint16_t));
        simd256_store_u16_partial(p, simd256_set1_u16(0x6666), n);
        for (i = 0; i < (int)n; i++) CHECK(p[i] == 0x6666, "guard store u16");
        g_sink += p[0];
    }

    /* i32: n = 1..7 */
    for (n = 1; n < 8; n++) {
        int32_t* p = (int32_t*)(void*)(end - n * sizeof(int32_t));
        int32_t out[8];
        for (i = 0; i < (int)n; i++) p[i] = (int32_t)(0x70000000 + i);
        for (i = 0; i < 8; i++) out[i] = -1;
        simd256_store_i32(out, simd256_load_i32_partial(p, n));
        for (i = 0; i < (int)n; i++) CHECK(out[i] == (int32_t)(0x70000000 + i), "guard load i32 data");
        for (i = (int)n; i < 8; i++) CHECK(out[i] == 0, "guard load i32 zero");
    }
    for (n = 1; n < 8; n++) {
        int32_t* p = (int32_t*)(void*)(end - n * sizeof(int32_t));
        simd256_store_i32_partial(p, simd256_set1_i32(0x77777777), n);
        for (i = 0; i < (int)n; i++) CHECK(p[i] == 0x77777777, "guard store i32");
        g_sink += (uint32_t)p[0];
    }

    /* f32: n = 1..7 */
    for (n = 1; n < 8; n++) {
        float* p = (float*)(void*)(end - n * sizeof(float));
        float out[8];
        for (i = 0; i < (int)n; i++) p[i] = (float)i + 0.5f;
        for (i = 0; i < 8; i++) out[i] = -1.0f;
        simd256_store_f32(out, simd256_load_f32_partial(p, n));
        for (i = 0; i < (int)n; i++) CHECK(out[i] == (float)i + 0.5f, "guard load f32 data");
        for (i = (int)n; i < 8; i++) CHECK(out[i] == 0.0f, "guard load f32 zero");
    }
    for (n = 1; n < 8; n++) {
        float* p = (float*)(void*)(end - n * sizeof(float));
        simd256_store_f32_partial(p, simd256_set1_f32(3.5f), n);
        for (i = 0; i < (int)n; i++) CHECK(p[i] == 3.5f, "guard store f32");
        g_sink += (uint32_t)p[0];
    }

    mprotect(base + page, (size_t)page, PROT_READ | PROT_WRITE);
    free(mem);
}
#endif

/* ============================================================
 * Aligned load / store
 * ============================================================ */
static void test2_aligned(void)
{
    uint8_t  raw8[64 + 32],  out8[64 + 32];
    uint16_t raw16[64 + 16], out16[64 + 16];
    int32_t  raw32[32 + 8],  out32[32 + 8];
    float    rawf32[32 + 8], outf32[32 + 8];
    uint8_t*  p8  = (uint8_t*)aligned32_ptr(raw8);
    uint8_t*  o8  = (uint8_t*)aligned32_ptr(out8);
    uint16_t* p16 = (uint16_t*)aligned32_ptr(raw16);
    uint16_t* o16 = (uint16_t*)aligned32_ptr(out16);
    int32_t*  p32 = (int32_t*)aligned32_ptr(raw32);
    int32_t*  o32 = (int32_t*)aligned32_ptr(out32);
    float*    pf  = (float*)aligned32_ptr(rawf32);
    float*    of  = (float*)aligned32_ptr(outf32);
    int i;

    CHECK(simd256_is_aligned32(p8), "aligned32 pointer");
    CHECK(!simd256_is_aligned32(p8 + 1), "unaligned32 pointer");

    for (i = 0; i < 32; i++) p8[i] = rnd_u8();
    simd256_store_u8_aligned(o8, simd256_load_u8_aligned(p8));
    CHECK_MEM(p8, o8, 32, "aligned load/store u8");

    for (i = 0; i < 16; i++) p16[i] = rnd_u16();
    simd256_store_u16_aligned(o16, simd256_load_u16_aligned(p16));
    CHECK_MEM(p16, o16, 32, "aligned load/store u16");

    for (i = 0; i < 8; i++) p32[i] = rnd_i32();
    simd256_store_i32_aligned(o32, simd256_load_i32_aligned(p32));
    CHECK_MEM(p32, o32, 32, "aligned load/store i32");

    for (i = 0; i < 8; i++) pf[i] = rnd_f32();
    simd256_store_f32_aligned(of, simd256_load_f32_aligned(pf));
    CHECK_MEM(pf, of, 32, "aligned load/store f32");
}

/* ============================================================
 * Streaming store
 * ============================================================ */
static void test2_stream(void)
{
    uint8_t raw8[64 + 32], out8[64 + 32];
    float   rawf[32 + 8],  outf[32 + 8];
    uint8_t* p8 = (uint8_t*)aligned32_ptr(raw8);
    uint8_t* o8 = (uint8_t*)aligned32_ptr(out8);
    float*   pf = (float*)aligned32_ptr(rawf);
    float*   of = (float*)aligned32_ptr(outf);
    int i;

    for (i = 0; i < 32; i++) p8[i] = rnd_u8();
    simd256_store_u8_stream(o8, simd256_load_u8(p8));
    simd256_stream_fence();
    CHECK_MEM(p8, o8, 32, "stream store u8");

    for (i = 0; i < 8; i++) pf[i] = rnd_f32();
    simd256_store_f32_stream(of, simd256_load_f32(pf));
    simd256_stream_fence();
    CHECK_MEM(pf, of, 32, "stream store f32");
}

/* ============================================================
 * Runtime detection
 * ============================================================ */
static void test2_runtime_detect(void)
{
    int avx2 = simd256_runtime_has_avx2();
    int neon2 = simd256_runtime_has_neon2();

    CHECK(avx2 == 0 || avx2 == 1, "runtime avx2 boolean");
    CHECK(neon2 == 0 || neon2 == 1, "runtime neon2 boolean");
#if defined(__ARM_FEATURE_DOTPROD)
    printf("NEON2: dotprod path enabled\n");
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    printf("NEON2: i8mm path enabled\n");
#endif
#if defined(SIMD256_SVE_FAST)
    printf("NEON2: SVE partial/stream fast path compiled (VL=%u bits)\n",
           (unsigned)(svcntb() * 8));
#endif
#if defined(SIMD256_ARCH_AVX2)
    CHECK(avx2 == 1, "AVX2 backend requires runtime AVX2");
#endif
#if defined(SIMD256_ARCH_NEON2)
    CHECK(neon2 == 1, "NEON2 backend requires NEON");
#endif
}

/* ============================================================
 * Differential operator tests against the 128-bit layer
 * ============================================================ */
#define TEST_BINOP_U8(msg, op256, op128) do { \
    uint8_t a[32], b[32], o[32], r[32]; int i; \
    for (i = 0; i < 32; i++) { a[i] = rnd_u8(); b[i] = rnd_u8(); } \
    simd256_store_u8(o, op256(simd256_load_u8(a), simd256_load_u8(b))); \
    simd_store_u8(r, op128(simd_load_u8(a), simd_load_u8(b))); \
    simd_store_u8(r + 16, op128(simd_load_u8(a + 16), simd_load_u8(b + 16))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_I8(msg, op256, op128) do { \
    int8_t a[32], b[32], o[32], r[32]; int i; \
    for (i = 0; i < 32; i++) { a[i] = (int8_t)rnd_u8(); b[i] = (int8_t)rnd_u8(); } \
    simd256_store_i8(o, op256(simd256_load_i8(a), simd256_load_i8(b))); \
    simd_store_i8(r, op128(simd_load_i8(a), simd_load_i8(b))); \
    simd_store_i8(r + 16, op128(simd_load_i8(a + 16), simd_load_i8(b + 16))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_U16(msg, op256, op128) do { \
    uint16_t a[16], b[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) { a[i] = rnd_u16(); b[i] = rnd_u16(); } \
    simd256_store_u16(o, op256(simd256_load_u16(a), simd256_load_u16(b))); \
    simd_store_u16(r, op128(simd_load_u16(a), simd_load_u16(b))); \
    simd_store_u16(r + 8, op128(simd_load_u16(a + 8), simd_load_u16(b + 8))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_I16(msg, op256, op128) do { \
    int16_t a[16], b[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) { a[i] = (int16_t)rnd_u16(); b[i] = (int16_t)rnd_u16(); } \
    simd256_store_i16(o, op256(simd256_load_i16(a), simd256_load_i16(b))); \
    simd_store_i16(r, op128(simd_load_i16(a), simd_load_i16(b))); \
    simd_store_i16(r + 8, op128(simd_load_i16(a + 8), simd_load_i16(b + 8))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_I32(msg, op256, op128) do { \
    int32_t a[8], b[8], o[8], r[8]; int i; \
    for (i = 0; i < 8; i++) { a[i] = rnd_i32(); b[i] = rnd_i32(); } \
    simd256_store_i32(o, op256(simd256_load_i32(a), simd256_load_i32(b))); \
    simd_store_i32(r, op128(simd_load_i32(a), simd_load_i32(b))); \
    simd_store_i32(r + 4, op128(simd_load_i32(a + 4), simd_load_i32(b + 4))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_F32(msg, op256, op128) do { \
    float a[8], b[8], o[8], r[8]; int i; \
    for (i = 0; i < 8; i++) { a[i] = rnd_f32(); b[i] = rnd_f32(); } \
    simd256_store_f32(o, op256(simd256_load_f32(a), simd256_load_f32(b))); \
    simd_store_f32(r, op128(simd_load_f32(a), simd_load_f32(b))); \
    simd_store_f32(r + 4, op128(simd_load_f32(a + 4), simd_load_f32(b + 4))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_I64(msg, op256, op128) do { \
    int64_t a[4], b[4], o[4], r[4]; int i; \
    for (i = 0; i < 4; i++) { a[i] = rnd_i64(); b[i] = rnd_i64(); } \
    simd256_store_i64(o, op256(simd256_load_i64(a), simd256_load_i64(b))); \
    simd_store_i64(r, op128(simd_load_i64(a), simd_load_i64(b))); \
    simd_store_i64(r + 2, op128(simd_load_i64(a + 2), simd_load_i64(b + 2))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_U64(msg, op256, op128) do { \
    uint64_t a[4], b[4], o[4], r[4]; int i; \
    for (i = 0; i < 4; i++) { a[i] = (uint64_t)rnd_i64(); b[i] = (uint64_t)rnd_i64(); } \
    simd256_store_u64(o, op256(simd256_load_u64(a), simd256_load_u64(b))); \
    simd_store_u64(r, op128(simd_load_u64(a), simd_load_u64(b))); \
    simd_store_u64(r + 2, op128(simd_load_u64(a + 2), simd_load_u64(b + 2))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_BINOP_F64(msg, op256, op128) do { \
    double a[4], b[4], o[4], r[4]; int i; \
    for (i = 0; i < 4; i++) { a[i] = rnd_f64(); b[i] = rnd_f64(); } \
    simd256_store_f64(o, op256(simd256_load_f64(a), simd256_load_f64(b))); \
    simd_store_f64(r, op128(simd_load_f64(a), simd_load_f64(b))); \
    simd_store_f64(r + 2, op128(simd_load_f64(a + 2), simd_load_f64(b + 2))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_UNOP_U8(msg, op256, op128) do { \
    uint8_t a[32], o[32], r[32]; int i; \
    for (i = 0; i < 32; i++) a[i] = rnd_u8(); \
    simd256_store_u8(o, op256(simd256_load_u8(a))); \
    simd_store_u8(r, op128(simd_load_u8(a))); \
    simd_store_u8(r + 16, op128(simd_load_u8(a + 16))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_UNOP_I8(msg, op256, op128) do { \
    int8_t a[32], o[32], r[32]; int i; \
    for (i = 0; i < 32; i++) a[i] = (int8_t)rnd_u8(); \
    simd256_store_i8(o, op256(simd256_load_i8(a))); \
    simd_store_i8(r, op128(simd_load_i8(a))); \
    simd_store_i8(r + 16, op128(simd_load_i8(a + 16))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_UNOP_I16(msg, op256, op128) do { \
    int16_t a[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) a[i] = (int16_t)rnd_u16(); \
    simd256_store_i16(o, op256(simd256_load_i16(a))); \
    simd_store_i16(r, op128(simd_load_i16(a))); \
    simd_store_i16(r + 8, op128(simd_load_i16(a + 8))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_UNOP_I32(msg, op256, op128) do { \
    int32_t a[8], o[8], r[8]; int i; \
    for (i = 0; i < 8; i++) a[i] = rnd_i32(); \
    simd256_store_i32(o, op256(simd256_load_i32(a))); \
    simd_store_i32(r, op128(simd_load_i32(a))); \
    simd_store_i32(r + 4, op128(simd_load_i32(a + 4))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SELECT_U8(msg, op256, op128) do { \
    uint8_t m[32], a[32], b[32], o[32], r[32]; int i; \
    for (i = 0; i < 32; i++) { m[i] = rnd_u8(); a[i] = rnd_u8(); b[i] = rnd_u8(); } \
    simd256_store_u8(o, op256(simd256_load_u8(m), simd256_load_u8(a), simd256_load_u8(b))); \
    simd_store_u8(r, op128(simd_load_u8(m), simd_load_u8(a), simd_load_u8(b))); \
    simd_store_u8(r + 16, op128(simd_load_u8(m + 16), simd_load_u8(a + 16), simd_load_u8(b + 16))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SELECT_U16(msg, op256, op128) do { \
    uint16_t m[16], a[16], b[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) { m[i] = rnd_u16(); a[i] = rnd_u16(); b[i] = rnd_u16(); } \
    simd256_store_u16(o, op256(simd256_load_u16(m), simd256_load_u16(a), simd256_load_u16(b))); \
    simd_store_u16(r, op128(simd_load_u16(m), simd_load_u16(a), simd_load_u16(b))); \
    simd_store_u16(r + 8, op128(simd_load_u16(m + 8), simd_load_u16(a + 8), simd_load_u16(b + 8))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SELECT_I32(msg, op256, op128) do { \
    int32_t m[8], a[8], b[8], o[8], r[8]; int i; \
    for (i = 0; i < 8; i++) { m[i] = rnd_i32(); a[i] = rnd_i32(); b[i] = rnd_i32(); } \
    simd256_store_i32(o, op256(simd256_load_i32(m), simd256_load_i32(a), simd256_load_i32(b))); \
    simd_store_i32(r, op128(simd_load_i32(m), simd_load_i32(a), simd_load_i32(b))); \
    simd_store_i32(r + 4, op128(simd_load_i32(m + 4), simd_load_i32(a + 4), simd_load_i32(b + 4))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SHIFT_U16(msg, op256, op128, N) do { \
    uint16_t a[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) a[i] = rnd_u16(); \
    simd256_store_u16(o, op256(simd256_load_u16(a), (N))); \
    simd_store_u16(r, op128(simd_load_u16(a), (N))); \
    simd_store_u16(r + 8, op128(simd_load_u16(a + 8), (N))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SHIFT_I16(msg, op256, op128, N) do { \
    int16_t a[16], o[16], r[16]; int i; \
    for (i = 0; i < 16; i++) a[i] = (int16_t)rnd_u16(); \
    simd256_store_i16(o, op256(simd256_load_i16(a), (N))); \
    simd_store_i16(r, op128(simd_load_i16(a), (N))); \
    simd_store_i16(r + 8, op128(simd_load_i16(a + 8), (N))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

#define TEST_SHIFT_I32(msg, op256, op128, N) do { \
    int32_t a[8], o[8], r[8]; int i; \
    for (i = 0; i < 8; i++) a[i] = rnd_i32(); \
    simd256_store_i32(o, op256(simd256_load_i32(a), (N))); \
    simd_store_i32(r, op128(simd_load_i32(a), (N))); \
    simd_store_i32(r + 4, op128(simd_load_i32(a + 4), (N))); \
    CHECK_MEM(o, r, 32, msg); \
} while (0)

static void test2_arithmetic(void)
{
    TEST_BINOP_U8("add_u8", simd256_add_u8, simd_add_u8);
    TEST_BINOP_U8("sub_u8", simd256_sub_u8, simd_sub_u8);
    TEST_BINOP_U8("min_u8", simd256_min_u8, simd_min_u8);
    TEST_BINOP_U8("max_u8", simd256_max_u8, simd_max_u8);
    TEST_BINOP_U8("adds_u8", simd256_adds_u8, simd_adds_u8);
    TEST_BINOP_U8("subs_u8", simd256_subs_u8, simd_subs_u8);
    TEST_BINOP_U8("avg_u8", simd256_avg_u8, simd_avg_u8);

    TEST_BINOP_I8("add_i8", simd256_add_i8, simd_add_i8);
    TEST_BINOP_I8("sub_i8", simd256_sub_i8, simd_sub_i8);
    TEST_BINOP_I8("min_i8", simd256_min_i8, simd_min_i8);
    TEST_BINOP_I8("max_i8", simd256_max_i8, simd_max_i8);
    TEST_BINOP_I8("adds_i8", simd256_adds_i8, simd_adds_i8);
    TEST_BINOP_I8("subs_i8", simd256_subs_i8, simd_subs_i8);
    TEST_UNOP_I8("abs_i8", simd256_abs_i8, simd_abs_i8);

    TEST_BINOP_U16("add_u16", simd256_add_u16, simd_add_u16);
    TEST_BINOP_U16("sub_u16", simd256_sub_u16, simd_sub_u16);
    TEST_BINOP_U16("min_u16", simd256_min_u16, simd_min_u16);
    TEST_BINOP_U16("max_u16", simd256_max_u16, simd_max_u16);
    TEST_BINOP_U16("adds_u16", simd256_adds_u16, simd_adds_u16);
    TEST_BINOP_U16("subs_u16", simd256_subs_u16, simd_subs_u16);
    TEST_BINOP_U16("mul_u16", simd256_mul_u16, simd_mul_u16);
    TEST_BINOP_U16("mulhi_u16", simd256_mulhi_u16, simd_mulhi_u16);

    TEST_BINOP_I16("add_i16", simd256_add_i16, simd_add_i16);
    TEST_BINOP_I16("sub_i16", simd256_sub_i16, simd_sub_i16);
    TEST_BINOP_I16("min_i16", simd256_min_i16, simd_min_i16);
    TEST_BINOP_I16("max_i16", simd256_max_i16, simd_max_i16);
    TEST_BINOP_I16("adds_i16", simd256_adds_i16, simd_adds_i16);
    TEST_BINOP_I16("subs_i16", simd256_subs_i16, simd_subs_i16);
    TEST_BINOP_I16("mul_i16", simd256_mul_i16, simd_mul_i16);
    TEST_UNOP_I16("abs_i16", simd256_abs_i16, simd_abs_i16);

    TEST_BINOP_I32("add_i32", simd256_add_i32, simd_add_i32);
    TEST_BINOP_I32("sub_i32", simd256_sub_i32, simd_sub_i32);
    TEST_BINOP_I32("min_i32", simd256_min_i32, simd_min_i32);
    TEST_BINOP_I32("max_i32", simd256_max_i32, simd_max_i32);
    TEST_BINOP_I32("mul_i32", simd256_mul_i32, simd_mul_i32);
    TEST_UNOP_I32("abs_i32", simd256_abs_i32, simd_abs_i32);

    TEST_BINOP_F32("add_f32", simd256_add_f32, simd_add_f32);
    TEST_BINOP_F32("sub_f32", simd256_sub_f32, simd_sub_f32);
    TEST_BINOP_F32("mul_f32", simd256_mul_f32, simd_mul_f32);

    TEST_BINOP_I64("add_i64", simd256_add_i64, simd_add_i64);
    TEST_BINOP_U64("add_u64", simd256_add_u64, simd_add_u64);
    TEST_BINOP_U64("sub_u64", simd256_sub_u64, simd_sub_u64);
    TEST_BINOP_F64("add_f64", simd256_add_f64, simd_add_f64);
    TEST_BINOP_F64("sub_f64", simd256_sub_f64, simd_sub_f64);
    TEST_BINOP_F64("mul_f64", simd256_mul_f64, simd_mul_f64);
}

static void test2_bitwise(void)
{
    TEST_BINOP_U8("and_u8", simd256_and_u8, simd_and_u8);
    TEST_BINOP_U8("or_u8", simd256_or_u8, simd_or_u8);
    TEST_BINOP_U8("xor_u8", simd256_xor_u8, simd_xor_u8);
    TEST_BINOP_U8("andnot_u8", simd256_andnot_u8, simd_andnot_u8);
    TEST_UNOP_U8("not_u8", simd256_not_u8, simd_not_u8);
}

static void test2_shift(void)
{
    TEST_SHIFT_U16("shl_u16_0", simd256_shl_u16, simd_shl_u16, 0);
    TEST_SHIFT_U16("shl_u16_1", simd256_shl_u16, simd_shl_u16, 1);
    TEST_SHIFT_U16("shl_u16_4", simd256_shl_u16, simd_shl_u16, 4);
    TEST_SHIFT_U16("shl_u16_15", simd256_shl_u16, simd_shl_u16, 15);
    TEST_SHIFT_U16("shr_u16_1", simd256_shr_u16, simd_shr_u16, 1);
    TEST_SHIFT_U16("shr_u16_4", simd256_shr_u16, simd_shr_u16, 4);
    TEST_SHIFT_U16("shr_u16_15", simd256_shr_u16, simd_shr_u16, 15);

    TEST_SHIFT_I16("shl_i16_1", simd256_shl_i16, simd_shl_i16, 1);
    TEST_SHIFT_I16("shl_i16_4", simd256_shl_i16, simd_shl_i16, 4);
    TEST_SHIFT_I16("shl_i16_15", simd256_shl_i16, simd_shl_i16, 15);
    TEST_SHIFT_I16("srl_i16_1", simd256_srl_i16, simd_srl_i16, 1);
    TEST_SHIFT_I16("srl_i16_4", simd256_srl_i16, simd_srl_i16, 4);
    TEST_SHIFT_I16("srl_i16_15", simd256_srl_i16, simd_srl_i16, 15);
    TEST_SHIFT_I16("sra_i16_1", simd256_sra_i16, simd_sra_i16, 1);
    TEST_SHIFT_I16("sra_i16_4", simd256_sra_i16, simd_sra_i16, 4);
    TEST_SHIFT_I16("sra_i16_15", simd256_sra_i16, simd_sra_i16, 15);

    TEST_SHIFT_I32("shl_i32_1", simd256_shl_i32, simd_shl_i32, 1);
    TEST_SHIFT_I32("shl_i32_4", simd256_shl_i32, simd_shl_i32, 4);
    TEST_SHIFT_I32("shl_i32_31", simd256_shl_i32, simd_shl_i32, 31);
    TEST_SHIFT_I32("srl_i32_1", simd256_srl_i32, simd_srl_i32, 1);
    TEST_SHIFT_I32("srl_i32_4", simd256_srl_i32, simd_srl_i32, 4);
    TEST_SHIFT_I32("srl_i32_31", simd256_srl_i32, simd_srl_i32, 31);
    TEST_SHIFT_I32("sra_i32_1", simd256_sra_i32, simd_sra_i32, 1);
    TEST_SHIFT_I32("sra_i32_4", simd256_sra_i32, simd_sra_i32, 4);
    TEST_SHIFT_I32("sra_i32_31", simd256_sra_i32, simd_sra_i32, 31);
}

static void test2_cmp_select(void)
{
    TEST_BINOP_U8("cmp_eq_u8", simd256_cmp_eq_u8, simd_cmp_eq_u8);
    TEST_BINOP_I8("cmp_eq_i8", simd256_cmp_eq_i8, simd_cmp_eq_i8);
    TEST_BINOP_U16("cmp_eq_u16", simd256_cmp_eq_u16, simd_cmp_eq_u16);
    TEST_BINOP_I16("cmp_eq_i16", simd256_cmp_eq_i16, simd_cmp_eq_i16);
    TEST_BINOP_I32("cmp_eq_i32", simd256_cmp_eq_i32, simd_cmp_eq_i32);
    TEST_BINOP_I64("cmp_eq_i64", simd256_cmp_eq_i64, simd_cmp_eq_i64);
    TEST_BINOP_U64("cmp_eq_u64", simd256_cmp_eq_u64, simd_cmp_eq_u64);

    TEST_BINOP_U8("cmpgt_u8", simd256_cmpgt_u8, simd_cmpgt_u8);
    TEST_BINOP_I8("cmpgt_i8", simd256_cmpgt_i8, simd_cmpgt_i8);
    TEST_BINOP_U16("cmpgt_u16", simd256_cmpgt_u16, simd_cmpgt_u16);
    TEST_BINOP_I16("cmpgt_i16", simd256_cmpgt_i16, simd_cmpgt_i16);
    TEST_BINOP_I32("cmpgt_i32", simd256_cmpgt_i32, simd_cmpgt_i32);

    TEST_SELECT_U8("select_u8", simd256_select_u8, simd_select_u8);
    TEST_SELECT_U16("select_u16", simd256_select_u16, simd_select_u16);
    TEST_SELECT_I32("select_i32", simd256_select_i32, simd_select_i32);
}

static void test2_shuffle_unpack(void)
{
    TEST_BINOP_U8("shuffle_u8", simd256_shuffle_u8, simd_shuffle_u8);
    TEST_BINOP_U8("unpacklo_u8", simd256_unpacklo_u8, simd_unpacklo_u8);
    TEST_BINOP_U8("unpackhi_u8", simd256_unpackhi_u8, simd_unpackhi_u8);
}

static void test2_mixed(void)
{
    {
        uint8_t a[32]; int8_t b[32]; int16_t o[16], r[16]; int i;
        for (i = 0; i < 32; i++) { a[i] = rnd_u8(); b[i] = (int8_t)rnd_u8(); }
        simd256_store_i16(o, simd256_maddubs_u8(simd256_load_u8(a), simd256_load_i8(b)));
        simd_store_i16(r, simd_maddubs_u8(simd_load_u8(a), simd_load_i8(b)));
        simd_store_i16(r + 8, simd_maddubs_u8(simd_load_u8(a + 16), simd_load_i8(b + 16)));
        CHECK_MEM(o, r, sizeof o, "maddubs_u8");
    }
    {
        int16_t a[16], b[16]; uint8_t o[32], r[32]; int i;
        for (i = 0; i < 16; i++) { a[i] = (int16_t)rnd_u16(); b[i] = (int16_t)rnd_u16(); }
        simd256_store_u8(o, simd256_packus_i16(simd256_load_i16(a), simd256_load_i16(b)));
        simd_store_u8(r, simd_packus_i16(simd_load_i16(a), simd_load_i16(b)));
        simd_store_u8(r + 16, simd_packus_i16(simd_load_i16(a + 8), simd_load_i16(b + 8)));
        CHECK_MEM(o, r, sizeof o, "packus_i16");
    }
    {
        int16_t a[16], b[16]; int32_t o[8], r[8]; int i;
        for (i = 0; i < 16; i++) { a[i] = (int16_t)rnd_u16(); b[i] = (int16_t)rnd_u16(); }
        simd256_store_i32(o, simd256_madd_i16(simd256_load_i16(a), simd256_load_i16(b)));
        simd_store_i32(r, simd_madd_i16(simd_load_i16(a), simd_load_i16(b)));
        simd_store_i32(r + 4, simd_madd_i16(simd_load_i16(a + 8), simd_load_i16(b + 8)));
        CHECK_MEM(o, r, sizeof o, "madd_i16");
    }
    {
        uint8_t a[32], b[32]; uint64_t o[4], r[4]; uint16_t lo[8], hi[8]; int i;
        for (i = 0; i < 32; i++) { a[i] = rnd_u8(); b[i] = rnd_u8(); }
        simd256_store_u64(o, simd256_sad_u8(simd256_load_u8(a), simd256_load_u8(b)));
        simd_store_u16(lo, simd_sad_u8(simd_load_u8(a), simd_load_u8(b)));
        simd_store_u16(hi, simd_sad_u8(simd_load_u8(a + 16), simd_load_u8(b + 16)));
        r[0] = lo[0]; r[1] = lo[4]; r[2] = hi[0]; r[3] = hi[4];
        CHECK_MEM(o, r, sizeof o, "sad_u8");
    }
    {
        uint8_t a[32]; int8_t b[32]; int16_t o[16], r[16]; int i, p;
        for (i = 0; i < 32; i++) a[i] = 255;
        for (p = 0; p < 16; p++) {
            b[2 * p] = (p & 1) ? -128 : 127;
            b[2 * p + 1] = b[2 * p];
        }
        simd256_store_i16(o, simd256_maddubs_u8(simd256_load_u8(a), simd256_load_i8(b)));
        simd_store_i16(r, simd_maddubs_u8(simd_load_u8(a), simd_load_i8(b)));
        simd_store_i16(r + 8, simd_maddubs_u8(simd_load_u8(a + 16), simd_load_i8(b + 16)));
        CHECK_MEM(o, r, sizeof o, "maddubs_u8 saturation");
        for (p = 0; p < 16; p++) {
            int16_t expect = (p & 1) ? (int16_t)-32768 : (int16_t)32767;
            CHECK(o[p] == expect, "maddubs_u8 saturation value");
        }
    }
    {
        uint8_t a[32], b[32]; uint64_t o[4]; int i;
        for (i = 0; i < 32; i++) { a[i] = 0; b[i] = 255; }
        simd256_store_u64(o, simd256_sad_u8(simd256_load_u8(a), simd256_load_u8(b)));
        for (i = 0; i < 4; i++) CHECK(o[i] == 2040, "sad_u8 known value");
    }
}

static void test2_movemask(void)
{
    uint8_t a[32];
    uint32_t ref;
    int i;
    for (i = 0; i < 32; i++) a[i] = rnd_u8();
    ref = simd_movemask_u8(simd_load_u8(a)) |
          (simd_movemask_u8(simd_load_u8(a + 16)) << 16);
    CHECK(simd256_movemask_u8(simd256_load_u8(a)) == ref, "movemask_u8");
}

static void test2_hsum(void)
{
    int32_t a32[8];
    float af[8];
    int64_t a64[4];
    uint64_t au64[4];
    double ad[4];
    int i;

    for (i = 0; i < 8; i++) { a32[i] = rnd_i32(); af[i] = rnd_f32(); }
    for (i = 0; i < 4; i++) { a64[i] = rnd_i64(); au64[i] = (uint64_t)rnd_i64(); ad[i] = rnd_f64(); }

    CHECK(simd256_hsum_i32(simd256_load_i32(a32)) ==
          (int32_t)((uint32_t)simd_hsum_i32(simd_load_i32(a32)) +
                    (uint32_t)simd_hsum_i32(simd_load_i32(a32 + 4))), "hsum_i32");
    CHECK(simd256_hsum_f32(simd256_load_f32(af)) ==
          simd_hsum_f32(simd_load_f32(af)) + simd_hsum_f32(simd_load_f32(af + 4)), "hsum_f32");
    CHECK(simd256_hsum_i64(simd256_load_i64(a64)) ==
          (int64_t)((uint64_t)simd_hsum_i64(simd_load_i64(a64)) +
                    (uint64_t)simd_hsum_i64(simd_load_i64(a64 + 2))), "hsum_i64");
    CHECK(simd256_hsum_u64(simd256_load_u64(au64)) ==
          simd_hsum_u64(simd_load_u64(au64)) + simd_hsum_u64(simd_load_u64(au64 + 2)), "hsum_u64");
    CHECK(simd256_hsum_f64(simd256_load_f64(ad)) ==
          simd_hsum_f64(simd_load_f64(ad)) + simd_hsum_f64(simd_load_f64(ad + 2)), "hsum_f64");
}

/* ============================================================
 * Micro-benchmarks (order-of-magnitude indicators)
 * ============================================================ */
typedef struct { const char *name; double ns_per_vec; double ns_per_elem; } bench2_result;

#define BENCH2_ITERS 100000ULL
#define BENCH2_NVEC  64

static bench2_result make_bench2(const char *name, double ns, double vecs, double elems)
{
    bench2_result r;
    r.name = name;
    r.ns_per_vec = ns / vecs;
    r.ns_per_elem = ns / elems;
    return r;
}

static bench2_result bench2_add_u8(void)
{
    uint8_t a[BENCH2_NVEC][32], b[BENCH2_NVEC][32];
    simd256_v8u_32 acc0, acc1;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 32; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc0 = simd256_load_u8(a[0]);
    acc1 = simd256_load_u8(b[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++) {
            int k = (i + (int)(it & 63)) & 63;
            acc0 = simd256_add_u8(acc0, simd256_load_u8(b[k]));
            acc1 = simd256_add_u8(acc1, simd256_load_u8(a[k]));
        }
    t1 = now_ns();
    acc0 = simd256_add_u8(acc0, acc1);
    simd256_store_u8(a[0], acc0);
    g_sink = a[0][0];
    ns = t1 - t0;
    return make_bench2("add_u8", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC * 2.0,
        (double)BENCH2_ITERS * BENCH2_NVEC * 2.0 * 32.0);
}

static bench2_result bench2_mul_i16(void)
{
    int16_t a[BENCH2_NVEC][16], b[BENCH2_NVEC][16];
    simd256_v16i_16 acc;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 16; j++) { a[i][j] = (int16_t)rnd_u16(); b[i][j] = (int16_t)rnd_u16(); }
    }
    acc = simd256_load_i16(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++)
            acc = simd256_add_i16(acc, simd256_mul_i16(simd256_load_i16(a[i]), simd256_load_i16(b[i])));
    t1 = now_ns();
    simd256_store_i16(a[0], acc);
    g_sink = (uint32_t)a[0][0];
    ns = t1 - t0;
    return make_bench2("mul_i16", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC,
        (double)BENCH2_ITERS * BENCH2_NVEC * 16.0);
}

static bench2_result bench2_shuffle_u8(void)
{
    uint8_t a[BENCH2_NVEC][32], m[BENCH2_NVEC][32];
    simd256_v8u_32 acc;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 32; j++) { a[i][j] = rnd_u8(); m[i][j] = rnd_u8(); }
    }
    acc = simd256_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++)
            acc = simd256_shuffle_u8(acc, simd256_load_u8(m[i]));
    t1 = now_ns();
    simd256_store_u8(a[0], acc);
    g_sink = a[0][0];
    ns = t1 - t0;
    return make_bench2("shuffle_u8", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC,
        (double)BENCH2_ITERS * BENCH2_NVEC * 32.0);
}

static bench2_result bench2_movemask_u8(void)
{
    uint8_t a[BENCH2_NVEC][32];
    simd256_v8u_32 acc;
    uint32_t sum = 0;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 32; j++) a[i][j] = rnd_u8();
    }
    acc = simd256_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++) {
            acc = simd256_add_u8(acc, simd256_load_u8(a[i]));
            sum += simd256_movemask_u8(acc);
        }
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_bench2("movemask_u8", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC,
        (double)BENCH2_ITERS * BENCH2_NVEC * 32.0);
}

static bench2_result bench2_partial_load_u8(void)
{
    uint8_t a[BENCH2_NVEC][32];
    simd256_v8u_32 acc;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 32; j++) a[i][j] = rnd_u8();
    }
    acc = simd256_set1_u8(0);
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++)
            acc = simd256_add_u8(acc, simd256_load_u8_partial(a[i], 9));
    t1 = now_ns();
    simd256_store_u8(a[0], acc);
    g_sink = a[0][0];
    ns = t1 - t0;
    return make_bench2("partial_load_u8(9)", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC,
        (double)BENCH2_ITERS * BENCH2_NVEC * 9.0);
}

static bench2_result bench2_hsum_i32(void)
{
    int32_t a[BENCH2_NVEC][8];
    uint32_t sum = 0;
    int i;
    unsigned long long it;
    double t0, t1, ns;
    for (i = 0; i < BENCH2_NVEC; i++) {
        int j;
        for (j = 0; j < 8; j++) a[i][j] = rnd_i32();
    }
    t0 = now_ns();
    for (it = 0; it < BENCH2_ITERS; it++)
        for (i = 0; i < BENCH2_NVEC; i++)
            sum += (uint32_t)simd256_hsum_i32(simd256_load_i32(a[i]));
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_bench2("hsum_i32", ns,
        (double)BENCH2_ITERS * BENCH2_NVEC,
        (double)BENCH2_ITERS * BENCH2_NVEC * 8.0);
}

static void run_bench2(void)
{
    bench2_result r[6];
    int n = 0, i;
    r[n++] = bench2_add_u8();
    r[n++] = bench2_mul_i16();
    r[n++] = bench2_shuffle_u8();
    r[n++] = bench2_movemask_u8();
    r[n++] = bench2_partial_load_u8();
    r[n++] = bench2_hsum_i32();
    printf("\n256-bit benchmarks (ns/vector, ns/element)\n");
    printf("%-22s %12s %12s\n", "op", "ns/vec", "ns/elem");
    for (i = 0; i < n; i++)
        printf("%-22s %12.2f %12.4f\n", r[i].name, r[i].ns_per_vec, r[i].ns_per_elem);
}

/* ============================================================
 * main
 * ============================================================ */
int main(int argc, char** argv)
{
    int no_bench = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-bench") == 0) no_bench = 1;
    }

#if defined(SIMD256_ARCH_AVX2)
    if (!simd256_runtime_has_avx2()) {
        printf("SKIP: AVX2 is not available at runtime\n");
        return 0;
    }
#endif

    test2_layout();
    test2_load_store();
    test2_set1();
    test2_partial();
#if !defined(_WIN32)
    test2_partial_guard_page();
#endif
    test2_aligned();
    test2_stream();
    test2_arithmetic();
    test2_bitwise();
    test2_shift();
    test2_cmp_select();
    test2_shuffle_unpack();
    test2_mixed();
    test2_movemask();
    test2_hsum();
    test2_runtime_detect();

    if (!no_bench) run_bench2();

    if (g_fail == 0) {
        printf("ccsimd2 tests: all passed\n");
        return 0;
    }
    printf("ccsimd2 tests: %d failure(s)\n", g_fail);
    return 1;
}
#endif /* 256-bit backend available */
