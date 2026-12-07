/*
 * test.c — Differential correctness tests + micro-benchmarks for ccsimd.h
 *
 * Build:
 *   x86:    gcc -O2 -msse4.2 test.c -o test
 *   ARM:    clang -O2 test.c -o test
 *   scalar: gcc -O2 -DCCSIMD_FORCE_SCALAR test.c -o test
 */

/* clock_gettime/CLOCK_MONOTONIC are POSIX, but -std=c11 makes glibc hide
 * them unless a feature-test macro asks for POSIX.1-2001 visibility. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ccsimd.h"

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

/* MSVC's C11 mode has incomplete _Alignas support; use its own specifier. */
#if defined(_MSC_VER)
#define TEST_ALIGN16 __declspec(align(16))
#else
#define TEST_ALIGN16 _Alignas(16)
#endif

/* ============================================================
 * Monotonic clock
 * ============================================================ */
#if defined(_WIN32)
#include <windows.h>
static double now_ns(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e9 / (double)freq.QuadPart;
}
#else
static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

/* ============================================================
 * RNG
 * ============================================================ */
static uint32_t rng_state = 0x12345678u;
static uint32_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static uint8_t  rnd_u8 (void){ return (uint8_t) rng_next(); }
static uint16_t rnd_u16(void){ return (uint16_t)rng_next(); }
static int32_t  rnd_i32(void){ return (int32_t) rng_next(); }
static float    rnd_f32(void){ return (float)((int32_t)rng_next()) / 65536.0f; }

/* ============================================================
 * Scalar reference implementations
 * ============================================================ */
static void ref_add_u8 (const uint8_t *a, const uint8_t *b, uint8_t *o) { int i; for(i=0;i<16;i++) o[i]=(uint8_t)(a[i]+b[i]); }
static void ref_add_i8 (const int8_t  *a, const int8_t  *b, int8_t  *o) { int i; for(i=0;i<16;i++) o[i]=(int8_t)((uint8_t)a[i]+(uint8_t)b[i]); }
static void ref_add_u16(const uint16_t *a, const uint16_t *b, uint16_t *o){ int i; for(i=0;i<8;i++)  o[i]=(uint16_t)(a[i]+b[i]); }
static void ref_add_i32(const int32_t *a, const int32_t *b, int32_t *o)   { int i; for(i=0;i<4;i++)  o[i]=(int32_t)((uint32_t)a[i]+(uint32_t)b[i]); }
static void ref_add_f32(const float *a, const float *b, float *o)         { int i; for(i=0;i<4;i++)  o[i]=a[i]+b[i]; }
static void ref_mul_u16(const uint16_t *a, const uint16_t *b, uint16_t *o){ int i; for(i=0;i<8;i++)  o[i]=(uint16_t)((uint32_t)a[i]*(uint32_t)b[i]); }
static void ref_mul_i16(const int16_t *a, const int16_t *b, int16_t *o)   { int i; for(i=0;i<8;i++)  o[i]=(int16_t)((uint32_t)(uint16_t)a[i]*(uint32_t)(uint16_t)b[i]); }
static void ref_mul_i32(const int32_t *a, const int32_t *b, int32_t *o)   { int i; for(i=0;i<4;i++)  o[i]=(int32_t)((uint32_t)a[i]*(uint32_t)b[i]); }
static void ref_mul_f32(const float *a, const float *b, float *o)         { int i; for(i=0;i<4;i++)  o[i]=a[i]*b[i]; }
static void ref_shuffle_u8(const uint8_t *a, const uint8_t *m, uint8_t *o) { int i; for(i=0;i<16;i++) o[i]=(m[i]&0x80)?0:a[m[i]&0x0F]; }
static uint32_t ref_movemask_u8(const uint8_t *v) { uint32_t r=0; int i; for(i=0;i<16;i++) if(v[i]&0x80) r|=(1u<<i); return r; }
static void ref_select_u8 (const uint8_t  *m, const uint8_t  *a, const uint8_t  *b, uint8_t  *o){ int i; for(i=0;i<16;i++) o[i]=(m[i]&0x80)?a[i]:b[i]; }
static void ref_select_u16(const uint16_t *m, const uint16_t *a, const uint16_t *b, uint16_t *o){ int i; for(i=0;i<8;i++)  o[i]=(m[i]&0x8000)?a[i]:b[i]; }
static void ref_select_i32(const int32_t  *m, const int32_t  *a, const int32_t  *b, int32_t  *o){ int i; for(i=0;i<4;i++)  o[i]=(m[i]<0)?a[i]:b[i]; }

static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); return u; }

/* ============================================================
 * Test helpers
 * ============================================================ */
static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

#define CHECK_MEM(a, b, n, msg) do { \
    if (memcmp((a), (b), (n)) != 0) { printf("FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } \
} while (0)

/* ============================================================
 * Existing tests
 * ============================================================ */
static void test_load_store(void) {
    uint8_t  u8a[16], u8o[16];
    uint16_t u16a[8], u16o[8];
    int32_t  i32a[4], i32o[4];
    float    f32a[4], f32o[4];
    int i;
    for (i = 0; i < 16; i++) u8a[i]  = rnd_u8();
    for (i = 0; i < 8;  i++) u16a[i] = rnd_u16();
    for (i = 0; i < 4;  i++) i32a[i] = rnd_i32();
    for (i = 0; i < 4;  i++) f32a[i] = rnd_f32();

    simd_store_u8 (u8o,  simd_load_u8 (u8a));  CHECK_MEM(u8a,  u8o,  16, "load/store u8");
    simd_store_u16(u16o, simd_load_u16(u16a)); CHECK_MEM(u16a, u16o, 16, "load/store u16");
    simd_store_i32(i32o, simd_load_i32(i32a)); CHECK_MEM(i32a, i32o, 16, "load/store i32");
    simd_store_f32(f32o, simd_load_f32(f32a)); CHECK_MEM(f32a, f32o, 16, "load/store f32");
}

static void test_add(void) {
    uint8_t  u8a[16], u8b[16], u8s[16], u8r[16];
    int8_t   i8a[16], i8b[16], i8s[16], i8r[16];
    uint16_t u16a[8], u16b[8], u16s[8], u16r[8];
    int32_t  i32a[4], i32b[4], i32s[4], i32r[4];
    float    f32a[4], f32b[4], f32s[4], f32r[4];
    int i;
    for (i = 0; i < 16; i++) { u8a[i]= rnd_u8();  u8b[i]= rnd_u8();
                               i8a[i]=(int8_t)rnd_u8(); i8b[i]=(int8_t)rnd_u8(); }
    for (i = 0; i < 8;  i++) { u16a[i]=rnd_u16(); u16b[i]=rnd_u16(); }
    for (i = 0; i < 4;  i++) { i32a[i]=rnd_i32(); i32b[i]=rnd_i32(); }
    for (i = 0; i < 4;  i++) { f32a[i]=rnd_f32(); f32b[i]=rnd_f32(); }

    simd_store_u8 (u8s,  simd_add_u8 (simd_load_u8 (u8a),  simd_load_u8 (u8b)));
    ref_add_u8 (u8a, u8b, u8r); CHECK_MEM(u8s, u8r, 16, "add_u8");

    simd_store_i8 (i8s,  simd_add_i8 (simd_load_i8 (i8a),  simd_load_i8 (i8b)));
    ref_add_i8 (i8a, i8b, i8r); CHECK_MEM(i8s, i8r, 16, "add_i8");

    simd_store_u16(u16s, simd_add_u16(simd_load_u16(u16a), simd_load_u16(u16b)));
    ref_add_u16(u16a, u16b, u16r); CHECK_MEM(u16s, u16r, 16, "add_u16");

    simd_store_i32(i32s, simd_add_i32(simd_load_i32(i32a), simd_load_i32(i32b)));
    ref_add_i32(i32a, i32b, i32r); CHECK_MEM(i32s, i32r, 16, "add_i32");

    simd_store_f32(f32s, simd_add_f32(simd_load_f32(f32a), simd_load_f32(f32b)));
    ref_add_f32(f32a, f32b, f32r); CHECK_MEM(f32s, f32r, 16, "add_f32");
}

static void test_mul(void) {
    uint16_t u16a[8], u16b[8], u16s[8], u16r[8];
    int16_t  i16a[8], i16b[8], i16s[8], i16r[8];
    int32_t  i32a[4], i32b[4], i32s[4], i32r[4];
    float    f32a[4], f32b[4], f32s[4], f32r[4];
    int i;
    for (i = 0; i < 8;  i++) { u16a[i]=rnd_u16(); u16b[i]=rnd_u16();
                               i16a[i]=(int16_t)rnd_u16(); i16b[i]=(int16_t)rnd_u16(); }
    for (i = 0; i < 4;  i++) { i32a[i]=rnd_i32(); i32b[i]=rnd_i32(); }
    for (i = 0; i < 4;  i++) { f32a[i]=rnd_f32(); f32b[i]=rnd_f32(); }

    simd_store_u16(u16s, simd_mul_u16(simd_load_u16(u16a), simd_load_u16(u16b)));
    ref_mul_u16(u16a, u16b, u16r); CHECK_MEM(u16s, u16r, 16, "mul_u16");

    simd_store_i16(i16s, simd_mul_i16(simd_load_i16(i16a), simd_load_i16(i16b)));
    ref_mul_i16(i16a, i16b, i16r); CHECK_MEM(i16s, i16r, 16, "mul_i16");

    simd_store_i32(i32s, simd_mul_i32(simd_load_i32(i32a), simd_load_i32(i32b)));
    ref_mul_i32(i32a, i32b, i32r); CHECK_MEM(i32s, i32r, 16, "mul_i32");

    simd_store_f32(f32s, simd_mul_f32(simd_load_f32(f32a), simd_load_f32(f32b)));
    ref_mul_f32(f32a, f32b, f32r); CHECK_MEM(f32s, f32r, 16, "mul_f32");
}

static void test_cmp_select(void) {
    int32_t i32a[4], i32b[4], i32m[4], i32s[4], i32r[4];
    int32_t yes[4] = { 10, 20, 30, 40 };
    int32_t no[4]  = { -1, -2, -3, -4 };
    int i;
    for (i = 0; i < 4; i++) { i32a[i]=rnd_i32(); i32b[i]=(i&1)?i32a[i]:rnd_i32(); }

    simd_store_i32(i32m, simd_cmp_eq_i32(simd_load_i32(i32a), simd_load_i32(i32b)));
    for (i = 0; i < 4; i++) {
        int32_t expect = (i32a[i]==i32b[i]) ? -1 : 0;
        CHECK(i32m[i]==expect, "cmp_eq_i32 mask value");
    }

    simd_store_i32(i32s, simd_select_i32(
        simd_load_i32(i32m), simd_load_i32(yes), simd_load_i32(no)));
    for (i = 0; i < 4; i++) i32r[i] = (i32a[i]==i32b[i]) ? yes[i] : no[i];
    CHECK_MEM(i32s, i32r, 16, "select_i32");
}

/* Compare masks of every element width, including non-equality lanes. */
static void test_cmp_masks(void) {
    uint8_t  a8[16], b8[16], o8[16];
    uint16_t a16[8], b16[8], o16[8];
    int8_t   ai8[16], bi8[16], oi8[16];
    int16_t  ai16[8], bi16[8], oi16[8];
    int i;

    for (i = 0; i < 16; i++) {
        a8[i]  = (uint8_t)(i * 7 + 1);
        b8[i]  = (uint8_t)((i % 3 == 0) ? a8[i] : rnd_u8());
        ai8[i] = (int8_t)a8[i];
        bi8[i] = (int8_t)b8[i];
    }
    for (i = 0; i < 8; i++) {
        a16[i]  = (uint16_t)(i * 1111 + 3);
        b16[i]  = (uint16_t)((i % 3 == 0) ? a16[i] : rnd_u16());
        ai16[i] = (int16_t)a16[i];
        bi16[i] = (int16_t)b16[i];
    }

    simd_store_u8 (o8,  simd_cmp_eq_u8 (simd_load_u8 (a8),  simd_load_u8 (b8)));
    simd_store_i8 (oi8, simd_cmp_eq_i8 (simd_load_i8 (ai8), simd_load_i8 (bi8)));
    simd_store_u16(o16, simd_cmp_eq_u16(simd_load_u16(a16), simd_load_u16(b16)));
    simd_store_i16(oi16, simd_cmp_eq_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 16; i++) {
        CHECK(o8[i]  == (a8[i]  == b8[i]  ? 0xFF : 0x00), "cmp_eq_u8 mask");
        CHECK(oi8[i] == (ai8[i] == bi8[i] ? -1   : 0),    "cmp_eq_i8 mask");
    }
    for (i = 0; i < 8; i++) {
        CHECK(o16[i]  == (a16[i]  == b16[i]  ? 0xFFFF : 0x0000), "cmp_eq_u16 mask");
        CHECK(oi16[i] == (ai16[i] == bi16[i] ? -1     : 0),      "cmp_eq_i16 mask");
    }
}

/* Select must key off the element sign bit, not bit 7 of each byte. */
static void test_select_masks(void) {
    uint8_t  m8[16], a8[16], b8[16], o8[16],  r8[16];
    uint16_t m16[8], a16[8], b16[8], o16[8], r16[8];
    int32_t  m32[4], a32[4], b32[4], o32[4], r32[4];
    int i, pass;

    for (pass = 0; pass < 2; pass++) {
        for (i = 0; i < 16; i++) {
            a8[i] = (uint8_t)(0x10 + i);
            b8[i] = (uint8_t)(0xA0 + i);
            /* sign bit set on even lanes; low bits deliberately noisy */
            m8[i] = pass ? (uint8_t)((i & 1) ? 0x7F : (0x80 | i))
                         : (uint8_t)((i & 1) ? 0 : 0x80);
        }
        simd_store_u8(o8, simd_select_u8(simd_load_u8(m8), simd_load_u8(a8), simd_load_u8(b8)));
        ref_select_u8(m8, a8, b8, r8);
        CHECK_MEM(o8, r8, 16, "select_u8 element mask");

        for (i = 0; i < 8; i++) {
            a16[i] = (uint16_t)(0x1111 + i);
            b16[i] = (uint16_t)(0x2222 + i);
            m16[i] = pass ? (uint16_t)((i & 1) ? 0x7FFF : (0x8000 | i))
                          : (uint16_t)((i & 1) ? 0 : 0x8000);
        }
        simd_store_u16(o16, simd_select_u16(simd_load_u16(m16), simd_load_u16(a16), simd_load_u16(b16)));
        ref_select_u16(m16, a16, b16, r16);
        CHECK_MEM(o16, r16, 16, "select_u16 element mask");

        for (i = 0; i < 4; i++) {
            a32[i] = 0x11111111;
            b32[i] = 0x22222222;
            m32[i] = pass ? (int32_t)((i & 1) ? 0x7FFFFFFF : (int32_t)0x80000000u)
                          : (int32_t)((i & 1) ? 0 : (int32_t)0x80000000u);
        }
        simd_store_i32(o32, simd_select_i32(simd_load_i32(m32), simd_load_i32(a32), simd_load_i32(b32)));
        ref_select_i32(m32, a32, b32, r32);
        CHECK_MEM(o32, r32, 16, "select_i32 element mask");
    }
}

static void test_shuffle(void) {
    uint8_t a[16], mask[16], out[16], expect[16];
    int i;
    for (i = 0; i < 16; i++) a[i] = (uint8_t)(i*3+1);
    for (i = 0; i < 16; i++) mask[i] = (uint8_t)i;
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    CHECK_MEM(out, a, 16, "shuffle identity");

    for (i = 0; i < 16; i++) mask[i] = (uint8_t)(15-i);
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    for (i = 0; i < 16; i++) expect[i] = a[15-i];
    CHECK_MEM(out, expect, 16, "shuffle reverse");

    for (i = 0; i < 16; i++) mask[i] = (uint8_t)(0x80|i);
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    memset(expect, 0, 16);
    CHECK_MEM(out, expect, 16, "shuffle zero high-bit");

    for (i = 0; i < 16; i++) mask[i] = 7;
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    for (i = 0; i < 16; i++) expect[i] = a[7];
    CHECK_MEM(out, expect, 16, "shuffle broadcast");

    /* random masks: exercises index 0x00-0xFF including the zeroing bit */
    for (int n = 0; n < 64; n++) {
        for (i = 0; i < 16; i++) mask[i] = rnd_u8();
        simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
        ref_shuffle_u8(a, mask, expect);
        CHECK_MEM(out, expect, 16, "shuffle random mask");
    }
}

static void test_cmpgt(void) {
    uint8_t  a8[16], b8[16], o8[16];
    int8_t   ai8[16], bi8[16], oi8[16];
    uint16_t a16[8], b16[8], o16[8];
    int16_t  ai16[8], bi16[8], oi16[8];
    int32_t  a32[4], b32[4], o32[4];
    int i, n;

    /* boundary lanes: equal, adjacent, sign boundary, extremes */
    a8[0] = 0;   b8[0] = 0;    a8[1] = 0;   b8[1] = 255;
    a8[2] = 255; b8[2] = 0;    a8[3] = 127; b8[3] = 128;
    a8[4] = 128; b8[4] = 127;  a8[5] = 1;   b8[5] = 0;
    for (i = 6; i < 16; i++) { a8[i] = rnd_u8(); b8[i] = rnd_u8(); }
    for (i = 0; i < 16; i++) { ai8[i] = (int8_t)a8[i]; bi8[i] = (int8_t)b8[i]; }

    simd_store_u8(o8, simd_cmpgt_u8(simd_load_u8(a8), simd_load_u8(b8)));
    for (i = 0; i < 16; i++) CHECK(o8[i] == (a8[i] > b8[i] ? 0xFF : 0x00), "cmpgt_u8 boundary");
    simd_store_i8(oi8, simd_cmpgt_i8(simd_load_i8(ai8), simd_load_i8(bi8)));
    for (i = 0; i < 16; i++) CHECK(oi8[i] == (ai8[i] > bi8[i] ? -1 : 0), "cmpgt_i8 boundary");

    a16[0] = 0;    b16[0] = 0;      a16[1] = 0;    b16[1] = 0xFFFF;
    a16[2] = 0xFFFF; b16[2] = 0;    a16[3] = 0x7FFF; b16[3] = 0x8000;
    a16[4] = 0x8000; b16[4] = 0x7FFF;
    for (i = 5; i < 8; i++) { a16[i] = rnd_u16(); b16[i] = rnd_u16(); }
    for (i = 0; i < 8; i++) { ai16[i] = (int16_t)a16[i]; bi16[i] = (int16_t)b16[i]; }

    simd_store_u16(o16, simd_cmpgt_u16(simd_load_u16(a16), simd_load_u16(b16)));
    for (i = 0; i < 8; i++) CHECK(o16[i] == (a16[i] > b16[i] ? 0xFFFF : 0x0000), "cmpgt_u16 boundary");
    simd_store_i16(oi16, simd_cmpgt_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 8; i++) CHECK(oi16[i] == (ai16[i] > bi16[i] ? -1 : 0), "cmpgt_i16 boundary");

    a32[0] = INT32_MIN; b32[0] = INT32_MAX;
    a32[1] = INT32_MAX; b32[1] = INT32_MIN;
    a32[2] = 0;         b32[2] = 0;
    a32[3] = -1;        b32[3] = 1;
    simd_store_i32(o32, simd_cmpgt_i32(simd_load_i32(a32), simd_load_i32(b32)));
    for (i = 0; i < 4; i++) CHECK(o32[i] == (a32[i] > b32[i] ? -1 : 0), "cmpgt_i32 boundary");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 16; i++) { a8[i] = rnd_u8(); b8[i] = rnd_u8(); }
        simd_store_u8(o8, simd_cmpgt_u8(simd_load_u8(a8), simd_load_u8(b8)));
        for (i = 0; i < 16; i++) CHECK(o8[i] == (a8[i] > b8[i] ? 0xFF : 0x00), "cmpgt_u8 random");

        for (i = 0; i < 8; i++) { a16[i] = rnd_u16(); b16[i] = rnd_u16(); }
        simd_store_u16(o16, simd_cmpgt_u16(simd_load_u16(a16), simd_load_u16(b16)));
        for (i = 0; i < 8; i++) CHECK(o16[i] == (a16[i] > b16[i] ? 0xFFFF : 0x0000), "cmpgt_u16 random");

        for (i = 0; i < 8; i++) { ai16[i] = (int16_t)rnd_u16(); bi16[i] = (int16_t)rnd_u16(); }
        simd_store_i16(oi16, simd_cmpgt_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
        for (i = 0; i < 8; i++) CHECK(oi16[i] == (ai16[i] > bi16[i] ? -1 : 0), "cmpgt_i16 random");

        for (i = 0; i < 4; i++) { a32[i] = rnd_i32(); b32[i] = rnd_i32(); }
        simd_store_i32(o32, simd_cmpgt_i32(simd_load_i32(a32), simd_load_i32(b32)));
        for (i = 0; i < 4; i++) CHECK(o32[i] == (a32[i] > b32[i] ? -1 : 0), "cmpgt_i32 random");
    }
}

static void test_mulhi_avg(void) {
    static const uint16_t ea[8] = {0, 1, 2, 0x7FFF, 0x8000, 0xFFFF, 0xFFFF, 0x0100};
    static const uint16_t eb[8] = {0xFFFF, 0xFFFF, 0x8000, 0x8000, 0x8000, 0xFFFF, 0x0002, 0x0100};
    uint16_t a[8], b[8], o[8];
    uint8_t  x[16], y[16], z[16];
    int i, n;

    memcpy(a, ea, sizeof a);
    memcpy(b, eb, sizeof b);
    simd_store_u16(o, simd_mulhi_u16(simd_load_u16(a), simd_load_u16(b)));
    for (i = 0; i < 8; i++)
        CHECK(o[i] == (uint16_t)(((uint32_t)a[i] * (uint32_t)b[i]) >> 16), "mulhi_u16 boundary");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 8; i++) { a[i] = rnd_u16(); b[i] = rnd_u16(); }
        simd_store_u16(o, simd_mulhi_u16(simd_load_u16(a), simd_load_u16(b)));
        for (i = 0; i < 8; i++)
            CHECK(o[i] == (uint16_t)(((uint32_t)a[i] * (uint32_t)b[i]) >> 16), "mulhi_u16 random");
    }

    x[0] = 0;   y[0] = 0;    x[1] = 0;   y[1] = 1;
    x[2] = 255; y[2] = 255;  x[3] = 255; y[3] = 0;
    x[4] = 128; y[4] = 127;  x[5] = 1;   y[5] = 2;
    for (i = 6; i < 16; i++) { x[i] = rnd_u8(); y[i] = rnd_u8(); }
    simd_store_u8(z, simd_avg_u8(simd_load_u8(x), simd_load_u8(y)));
    for (i = 0; i < 16; i++)
        CHECK(z[i] == (uint8_t)(((unsigned)x[i] + (unsigned)y[i] + 1u) >> 1), "avg_u8 boundary");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 16; i++) { x[i] = rnd_u8(); y[i] = rnd_u8(); }
        simd_store_u8(z, simd_avg_u8(simd_load_u8(x), simd_load_u8(y)));
        for (i = 0; i < 16; i++)
            CHECK(z[i] == (uint8_t)(((unsigned)x[i] + (unsigned)y[i] + 1u) >> 1), "avg_u8 random");
    }
}

static void test_unpack(void) {
    uint8_t a[16], b[16], out[16], expect[16];
    int i, n;

    for (i = 0; i < 16; i++) { a[i] = (uint8_t)i; b[i] = (uint8_t)(0x80 + i); }
    simd_store_u8(out, simd_unpacklo_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 8; i++) { expect[2*i] = a[i]; expect[2*i+1] = b[i]; }
    CHECK_MEM(out, expect, 16, "unpacklo_u8");

    simd_store_u8(out, simd_unpackhi_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 8; i++) { expect[2*i] = a[8+i]; expect[2*i+1] = b[8+i]; }
    CHECK_MEM(out, expect, 16, "unpackhi_u8");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 16; i++) { a[i] = rnd_u8(); b[i] = rnd_u8(); }
        simd_store_u8(out, simd_unpacklo_u8(simd_load_u8(a), simd_load_u8(b)));
        for (i = 0; i < 8; i++) { expect[2*i] = a[i]; expect[2*i+1] = b[i]; }
        CHECK_MEM(out, expect, 16, "unpacklo_u8 random");
        simd_store_u8(out, simd_unpackhi_u8(simd_load_u8(a), simd_load_u8(b)));
        for (i = 0; i < 8; i++) { expect[2*i] = a[8+i]; expect[2*i+1] = b[8+i]; }
        CHECK_MEM(out, expect, 16, "unpackhi_u8 random");
    }
}

static void test_maddubs_packus(void) {
    uint8_t  a[16];
    int8_t   b[16];
    int16_t  o[8];
    int16_t  pa[8], pb[8];
    uint8_t  po[16];
    int i, n;

    a[0] = 255; b[0] = 127;  a[1] = 255; b[1] = 127;   /* saturate high */
    a[2] = 255; b[2] = -128; a[3] = 255; b[3] = -128;  /* saturate low */
    a[4] = 0;   b[4] = -128; a[5] = 0;   b[5] = 127;
    a[6] = 1;   b[6] = 1;    a[7] = 2;   b[7] = 2;
    for (i = 8; i < 16; i++) { a[i] = rnd_u8(); b[i] = (int8_t)rnd_u8(); }

    simd_store_i16(o, simd_maddubs_u8(simd_load_u8(a), simd_load_i8(b)));
    for (i = 0; i < 8; i++) {
        int s = (int)a[2*i] * (int)b[2*i] + (int)a[2*i+1] * (int)b[2*i+1];
        s = s > 32767 ? 32767 : (s < -32768 ? -32768 : s);
        CHECK(o[i] == (int16_t)s, "maddubs_u8 boundary");
    }

    for (n = 0; n < 128; n++) {
        for (i = 0; i < 16; i++) { a[i] = rnd_u8(); b[i] = (int8_t)rnd_u8(); }
        simd_store_i16(o, simd_maddubs_u8(simd_load_u8(a), simd_load_i8(b)));
        for (i = 0; i < 8; i++) {
            int s = (int)a[2*i] * (int)b[2*i] + (int)a[2*i+1] * (int)b[2*i+1];
            s = s > 32767 ? 32767 : (s < -32768 ? -32768 : s);
            CHECK(o[i] == (int16_t)s, "maddubs_u8 random");
        }
    }

    pa[0] = -32768; pb[0] = 32767;
    pa[1] = -1;     pb[1] = 256;
    pa[2] = 0;      pb[2] = 255;
    pa[3] = 127;    pb[3] = 128;
    for (i = 4; i < 8; i++) { pa[i] = (int16_t)rnd_u16(); pb[i] = (int16_t)rnd_u16(); }

    simd_store_u8(po, simd_packus_i16(simd_load_i16(pa), simd_load_i16(pb)));
    for (i = 0; i < 8; i++) {
        int va = pa[i], vb = pb[i];
        CHECK(po[i]     == (uint8_t)(va < 0 ? 0 : (va > 255 ? 255 : va)), "packus_i16 a boundary");
        CHECK(po[i + 8] == (uint8_t)(vb < 0 ? 0 : (vb > 255 ? 255 : vb)), "packus_i16 b boundary");
    }

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 8; i++) { pa[i] = (int16_t)rnd_u16(); pb[i] = (int16_t)rnd_u16(); }
        simd_store_u8(po, simd_packus_i16(simd_load_i16(pa), simd_load_i16(pb)));
        for (i = 0; i < 8; i++) {
            int va = pa[i], vb = pb[i];
            CHECK(po[i]     == (uint8_t)(va < 0 ? 0 : (va > 255 ? 255 : va)), "packus_i16 a random");
            CHECK(po[i + 8] == (uint8_t)(vb < 0 ? 0 : (vb > 255 ? 255 : vb)), "packus_i16 b random");
        }
    }
}

static void test_as_casts(void) {
    uint8_t b[16], out[16];
    int i, n;

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 16; i++) b[i] = rnd_u8();
        simd_v8u_16 u8v = simd_load_u8(b);

        simd_store_u8(out, simd_as_u8_i8(simd_as_i8_u8(u8v)));
        CHECK_MEM(out, b, 16, "as i8 roundtrip");
        simd_store_u8(out, simd_as_u8_u16(simd_as_u16_u8(u8v)));
        CHECK_MEM(out, b, 16, "as u16 roundtrip");
        simd_store_u8(out, simd_as_u8_i16(simd_as_i16_u8(u8v)));
        CHECK_MEM(out, b, 16, "as i16 roundtrip");
        simd_store_u8(out, simd_as_u8_i32(simd_as_i32_u8(u8v)));
        CHECK_MEM(out, b, 16, "as i32 roundtrip");
        simd_store_u8(out, simd_as_u8_f32(simd_as_f32_u8(u8v)));
        CHECK_MEM(out, b, 16, "as f32 roundtrip");
        simd_store_u8(out, simd_as_u8_i64(simd_as_i64_u8(u8v)));
        CHECK_MEM(out, b, 16, "as i64 roundtrip");
        simd_store_u8(out, simd_as_u8_u16(simd_as_u16_i64(
                              simd_as_i64_u16(simd_as_u16_u8(u8v)))));
        CHECK_MEM(out, b, 16, "as u16/i64 roundtrip");
        simd_store_u8(out, simd_as_u8_u64(simd_as_u64_u8(u8v)));
        CHECK_MEM(out, b, 16, "as u64 roundtrip");
        simd_store_u8(out, simd_as_u8_i64(simd_as_i64_u64(simd_as_u64_i64(
                              simd_as_i64_u8(u8v)))));
        CHECK_MEM(out, b, 16, "as u64/i64 roundtrip");
        simd_store_u8(out, simd_as_u8_f64(simd_as_f64_u8(u8v)));
        CHECK_MEM(out, b, 16, "as f64 roundtrip");
        simd_store_u8(out, simd_as_u8_f64(simd_as_f64_u64(
                              simd_as_u64_u8(u8v))));
        CHECK_MEM(out, b, 16, "as f64/u64 roundtrip");
        simd_store_u8(out, simd_as_u8_f64(simd_as_f64_i64(
                              simd_as_i64_u8(u8v))));
        CHECK_MEM(out, b, 16, "as f64/i64 roundtrip");
        simd_store_u8(out, simd_as_u8_f64(simd_as_f64_f32(
                              simd_as_f32_u8(u8v))));
        CHECK_MEM(out, b, 16, "as f64/f32 roundtrip");
    }

    {
        int64_t src[2] = { INT64_MIN, INT64_MAX };
        int64_t dst[2];
        simd_store_i64(dst, simd_load_i64(src));
        CHECK_MEM(dst, src, sizeof src, "i64 load/store");
        simd_store_i64(dst, simd_set1_i64(-42));
        CHECK(dst[0] == -42 && dst[1] == -42, "set1_i64");
    }
}

static void test_adler_helpers(void) {
    uint8_t  a8[16], b8[16];
    int16_t  a16[8], b16[8];
    int64_t  a64[2], b64[2], o64[2];
    int i, n;

    memset(a8, 0, 16);
    memset(b8, 0xFF, 16);
    {
        uint16_t o[8];
        simd_store_u16(o, simd_sad_u8(simd_load_u8(a8), simd_load_u8(b8)));
        CHECK(o[0] == 8 * 255 && o[4] == 8 * 255, "sad_u8 all-max");
        for (i = 1; i < 4; i++) CHECK(o[i] == 0, "sad_u8 low pad");
        for (i = 5; i < 8; i++) CHECK(o[i] == 0, "sad_u8 high pad");
    }

    for (n = 0; n < 64; n++) {
        uint16_t o[8];
        uint16_t lo = 0, hi = 0;
        for (i = 0; i < 16; i++) { a8[i] = rnd_u8(); b8[i] = rnd_u8(); }
        simd_store_u16(o, simd_sad_u8(simd_load_u8(a8), simd_load_u8(b8)));
        for (i = 0; i < 8; i++) {
            lo = (uint16_t)(lo + (uint16_t)abs((int)a8[i] - (int)b8[i]));
            hi = (uint16_t)(hi + (uint16_t)abs((int)a8[i+8] - (int)b8[i+8]));
        }
        CHECK(o[0] == lo && o[4] == hi, "sad_u8 random");
        for (i = 1; i < 4; i++) CHECK(o[i] == 0, "sad_u8 low pad random");
        for (i = 5; i < 8; i++) CHECK(o[i] == 0, "sad_u8 high pad random");
    }

    for (n = 0; n < 64; n++) {
        int32_t o[4];
        for (i = 0; i < 8; i++) { a16[i] = (int16_t)rnd_u16(); b16[i] = (int16_t)rnd_u16(); }
        simd_store_i32(o, simd_madd_i16(simd_load_i16(a16), simd_load_i16(b16)));
        for (i = 0; i < 4; i++) {
            int64_t p0 = (int64_t)a16[2*i]     * (int64_t)b16[2*i];
            int64_t p1 = (int64_t)a16[2*i + 1] * (int64_t)b16[2*i + 1];
            uint32_t u = (uint32_t)((uint64_t)p0 + (uint64_t)p1);
            CHECK((uint32_t)o[i] == u, "madd_i16 random");
        }
    }

    a64[0] = INT64_MAX; b64[0] = 1;
    a64[1] = INT64_MIN; b64[1] = -1;
    simd_store_i64(o64, simd_add_i64(simd_load_i64(a64), simd_load_i64(b64)));
    CHECK(o64[0] == INT64_MIN && o64[1] == INT64_MAX, "add_i64 boundary");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 2; i++) { a64[i] = (int64_t)rnd_u16() << 32 | (int64_t)rnd_u16(); b64[i] = (int64_t)rnd_u16() << 32 | (int64_t)rnd_u16(); }
        simd_store_i64(o64, simd_add_i64(simd_load_i64(a64), simd_load_i64(b64)));
        for (i = 0; i < 2; i++)
            CHECK((uint64_t)o64[i] == (uint64_t)a64[i] + (uint64_t)b64[i], "add_i64 random");
        CHECK((uint64_t)simd_hsum_i64(simd_load_i64(a64)) ==
              (uint64_t)a64[0] + (uint64_t)a64[1], "hsum_i64 random");
    }
}

static uint32_t adler32_ref(const uint8_t *p, size_t n) {
    uint32_t a = 1, b = 0;
    size_t i;
    for (i = 0; i < n; i++) { a = (a + p[i]) % 65521u; b = (b + a) % 65521u; }
    return (b << 16) | a;
}

static uint32_t adler32_ccsimd(const uint8_t *p, size_t n) {
    static const int8_t W[4][16] = {
        {64,63,62,61,60,59,58,57,56,55,54,53,52,51,50,49},
        {48,47,46,45,44,43,42,41,40,39,38,37,36,35,34,33},
        {32,31,30,29,28,27,26,25,24,23,22,21,20,19,18,17},
        {16,15,14,13,12,11,10, 9, 8, 7, 6, 5, 4, 3, 2, 1},
    };
    uint32_t a = 1, b = 0;
    simd_v8u_16 zero = simd_set1_u8(0);
    simd_v16i_8 ones = simd_set1_i16(1);
    simd_v8i_16 w0 = simd_load_i8(W[0]), w1 = simd_load_i8(W[1]);
    simd_v8i_16 w2 = simd_load_i8(W[2]), w3 = simd_load_i8(W[3]);

    while (n >= 64) {
        simd_v8u_16 v0 = simd_load_u8(p);
        simd_v8u_16 v1 = simd_load_u8(p + 16);
        simd_v8u_16 v2 = simd_load_u8(p + 32);
        simd_v8u_16 v3 = simd_load_u8(p + 48);

        simd_v64i_2 sv = simd_add_i64(simd_as_i64_u16(simd_sad_u8(v0, zero)),
                                      simd_as_i64_u16(simd_sad_u8(v1, zero)));
        sv = simd_add_i64(sv, simd_add_i64(simd_as_i64_u16(simd_sad_u8(v2, zero)),
                                           simd_as_i64_u16(simd_sad_u8(v3, zero))));
        uint32_t S = (uint32_t)simd_hsum_i64(sv);

        simd_v32i_4 t0 = simd_madd_i16(simd_maddubs_u8(v0, w0), ones);
        simd_v32i_4 t1 = simd_madd_i16(simd_maddubs_u8(v1, w1), ones);
        simd_v32i_4 t2 = simd_madd_i16(simd_maddubs_u8(v2, w2), ones);
        simd_v32i_4 t3 = simd_madd_i16(simd_maddubs_u8(v3, w3), ones);
        uint32_t Wsum = (uint32_t)simd_hsum_i32(simd_add_i32(simd_add_i32(t0, t1),
                                                             simd_add_i32(t2, t3)));

        b = (b + 64u * a + Wsum) % 65521u;
        a = (a + S) % 65521u;
        p += 64; n -= 64;
    }
    while (n--) { a = (a + *p) % 65521u; b = (b + a) % 65521u; p++; }
    return (b << 16) | a;
}

static void test_adler_composite(void) {
    uint8_t buf[512];
    int n, i;
    for (n = 0; n < 200; n++) {
        size_t len = (size_t)((n * 37) % 513);
        for (i = 0; i < (int)len; i++) buf[i] = rnd_u8();
        CHECK(adler32_ccsimd(buf, len) == adler32_ref(buf, len), "adler32 composite");
    }
}

static void test_u64_f64(void) {
    uint64_t au[2], bu[2], ou[2];
    int64_t  ai[2], bi[2], oi[2];
    double   ad[2], bd[2], od[2];
    int i, n;

    au[0] = UINT64_MAX; au[1] = 0;
    bu[0] = 1;          bu[1] = UINT64_MAX;
    simd_store_u64(ou, simd_add_u64(simd_load_u64(au), simd_load_u64(bu)));
    CHECK(ou[0] == 0 && ou[1] == UINT64_MAX, "add_u64 boundary");
    simd_store_u64(ou, simd_sub_u64(simd_load_u64(au), simd_load_u64(bu)));
    CHECK(ou[0] == UINT64_MAX - 1 && ou[1] == 1, "sub_u64 boundary");
    simd_store_u64(ou, simd_cmp_eq_u64(simd_load_u64(au), simd_load_u64(au)));
    CHECK(ou[0] == UINT64_MAX && ou[1] == UINT64_MAX, "cmp_eq_u64 true");
    simd_store_u64(ou, simd_cmp_eq_u64(simd_load_u64(au), simd_load_u64(bu)));
    CHECK(ou[0] == 0 && ou[1] == 0, "cmp_eq_u64 false");
    CHECK(simd_hsum_u64(simd_load_u64(au)) == UINT64_MAX, "hsum_u64 boundary");
    CHECK(simd_get_u64(simd_load_u64(au), 0) == UINT64_MAX, "get_u64");
    CHECK(simd_get_u64_var(simd_load_u64(au), 1) == 0, "get_u64_var");
    simd_store_u64(ou, simd_set_lane_u64(simd_load_u64(au), 1, 42));
    CHECK(ou[0] == UINT64_MAX && ou[1] == 42, "set_lane_u64");
    simd_store_u64(ou, simd_set1_u64(7));
    CHECK(ou[0] == 7 && ou[1] == 7, "set1_u64");

    ai[0] = INT64_MIN; ai[1] = INT64_MAX;
    bi[0] = INT64_MIN; bi[1] = 0;
    simd_store_i64(oi, simd_cmp_eq_i64(simd_load_i64(ai), simd_load_i64(bi)));
    CHECK(oi[0] == -1 && oi[1] == 0, "cmp_eq_i64");

    ad[0] = 1.5;  ad[1] = -2.25;
    bd[0] = 2.0;  bd[1] = 0.25;
    simd_store_f64(od, simd_add_f64(simd_load_f64(ad), simd_load_f64(bd)));
    CHECK(od[0] == 3.5 && od[1] == -2.0, "add_f64 boundary");
    simd_store_f64(od, simd_sub_f64(simd_load_f64(ad), simd_load_f64(bd)));
    CHECK(od[0] == -0.5 && od[1] == -2.5, "sub_f64 boundary");
    simd_store_f64(od, simd_mul_f64(simd_load_f64(ad), simd_load_f64(bd)));
    CHECK(od[0] == 3.0 && od[1] == -0.5625, "mul_f64 boundary");
    CHECK(simd_hsum_f64(simd_load_f64(ad)) == -0.75, "hsum_f64 boundary");
    CHECK(simd_get_f64(simd_load_f64(ad), 0) == 1.5, "get_f64");
    CHECK(simd_get_f64_var(simd_load_f64(ad), 1) == -2.25, "get_f64_var");
    simd_store_f64(od, simd_set_lane_f64(simd_load_f64(ad), 1, 3.5));
    CHECK(od[0] == 1.5 && od[1] == 3.5, "set_lane_f64");
    simd_store_f64(od, simd_set1_f64(2.5));
    CHECK(od[0] == 2.5 && od[1] == 2.5, "set1_f64");

    for (n = 0; n < 64; n++) {
        for (i = 0; i < 2; i++) {
            au[i] = ((uint64_t)rnd_u16() << 48) | ((uint64_t)rnd_u16() << 32) |
                    ((uint64_t)rnd_u16() << 16) | (uint64_t)rnd_u16();
            bu[i] = ((uint64_t)rnd_u16() << 48) | ((uint64_t)rnd_u16() << 32) |
                    ((uint64_t)rnd_u16() << 16) | (uint64_t)rnd_u16();
            ai[i] = (int64_t)au[i];
            bi[i] = (int64_t)bu[i];
            ad[i] = (double)rnd_i32() / 1024.0;
            bd[i] = (double)rnd_i32() / 1024.0;
        }
        simd_store_u64(ou, simd_add_u64(simd_load_u64(au), simd_load_u64(bu)));
        for (i = 0; i < 2; i++) CHECK(ou[i] == au[i] + bu[i], "add_u64 random");
        simd_store_u64(ou, simd_sub_u64(simd_load_u64(au), simd_load_u64(bu)));
        for (i = 0; i < 2; i++) CHECK(ou[i] == au[i] - bu[i], "sub_u64 random");
        CHECK(simd_hsum_u64(simd_load_u64(au)) == au[0] + au[1], "hsum_u64 random");
        simd_store_i64(oi, simd_cmp_eq_i64(simd_load_i64(ai), simd_load_i64(bi)));
        for (i = 0; i < 2; i++) CHECK(oi[i] == (ai[i] == bi[i] ? -1 : 0), "cmp_eq_i64 random");

        simd_store_f64(od, simd_add_f64(simd_load_f64(ad), simd_load_f64(bd)));
        for (i = 0; i < 2; i++) CHECK(od[i] == ad[i] + bd[i], "add_f64 random");
        simd_store_f64(od, simd_sub_f64(simd_load_f64(ad), simd_load_f64(bd)));
        for (i = 0; i < 2; i++) CHECK(od[i] == ad[i] - bd[i], "sub_f64 random");
        simd_store_f64(od, simd_mul_f64(simd_load_f64(ad), simd_load_f64(bd)));
        for (i = 0; i < 2; i++) CHECK(od[i] == ad[i] * bd[i], "mul_f64 random");
        CHECK(simd_hsum_f64(simd_load_f64(ad)) == ad[0] + ad[1], "hsum_f64 random");
    }
}

static void test_movemask(void) {
    uint8_t v[16];
    int i;
    memset(v, 0, 16);
    CHECK(simd_movemask_u8(simd_load_u8(v))==0, "movemask all zero");
    memset(v, 0xFF, 16);
    CHECK(simd_movemask_u8(simd_load_u8(v))==0xFFFFu, "movemask all ones");
    memset(v, 0, 16); v[0]=0x80;
    CHECK(simd_movemask_u8(simd_load_u8(v))==0x0001u, "movemask bit0");
    memset(v, 0, 16); v[15]=0x80;
    CHECK(simd_movemask_u8(simd_load_u8(v))==0x8000u, "movemask bit15");
    for (i = 0; i < 16; i++) v[i] = rnd_u8();
    CHECK(simd_movemask_u8(simd_load_u8(v))==ref_movemask_u8(v), "movemask random");
}

/* ============================================================
 * Tests for the extended load/store API
 * ============================================================ */
static void test_aligned(void) {
    /* x86 aligned load/store requires 16-byte alignment. */
    TEST_ALIGN16 union { uint8_t  u8[16]; uint16_t u16[8]; int32_t i32[4]; float f32[4]; }
        in, out;
    int i;

    for (i = 0; i < 16; i++) in.u8[i]  = rnd_u8();
    for (i = 0; i < 8;  i++) in.u16[i] = rnd_u16();
    for (i = 0; i < 4;  i++) in.i32[i] = rnd_i32();
    for (i = 0; i < 4;  i++) in.f32[i] = rnd_f32();

    CHECK(simd_is_aligned16(&in.u8[0])==1, "aligned probe positive");
    CHECK(simd_is_aligned16(&in.u8[1])==0, "aligned probe negative");

    simd_store_u8_aligned (out.u8,  simd_load_u8_aligned (in.u8));  CHECK_MEM(in.u8,  out.u8,  16, "aligned u8");
    simd_store_u16_aligned(out.u16, simd_load_u16_aligned(in.u16)); CHECK_MEM(in.u16, out.u16, 16, "aligned u16");
    simd_store_i32_aligned(out.i32, simd_load_i32_aligned(in.i32)); CHECK_MEM(in.i32, out.i32, 16, "aligned i32");
    simd_store_f32_aligned(out.f32, simd_load_f32_aligned(in.f32)); CHECK_MEM(in.f32, out.f32, 16, "aligned f32");
}

static void test_set1(void) {
    uint8_t  u8o[16];
    uint16_t u16o[8];
    int32_t  i32o[4];
    float    f32o[4];
    int i;

    simd_store_u8(u8o, simd_set1_u8(0xA5));
    for (i = 0; i < 16; i++) CHECK(u8o[i]==0xA5, "set1_u8");

    simd_store_u16(u16o, simd_set1_u16(0xBEEF));
    for (i = 0; i < 8; i++) CHECK(u16o[i]==0xBEEF, "set1_u16");

    simd_store_i32(i32o, simd_set1_i32(-1234567));
    for (i = 0; i < 4; i++) CHECK(i32o[i]==-1234567, "set1_i32");

    simd_store_f32(f32o, simd_set1_f32(3.25f));
    for (i = 0; i < 4; i++) CHECK(f32o[i]==3.25f, "set1_f32");
}

static void test_partial(void) {
    uint8_t  u8_in[16], u8_out[16];
    uint16_t u16_in[8], u16_out[8];
    int32_t  i32_in[4], i32_out[4];
    float    f32_in[4], f32_out[4];
    size_t n, k;

    /* u8: 所有可能 n */
    for (n = 0; n <= 16; n++) {
        for (k = 0; k < 16; k++) u8_in[k] = rnd_u8();
        memset(u8_out, 0xEE, 16);
        simd_v8u_16 v = simd_load_u8_partial(u8_in, n);
        {
            uint8_t check[16];
            simd_store_u8(check, v);
            for (k = 0; k < n; k++)  CHECK(check[k]==u8_in[k], "partial u8 load [0..n)");
            for (k = n; k < 16; k++) CHECK(check[k]==0,         "partial u8 load [n..16) zero");
        }
        simd_store_u8_partial(u8_out, v, n);
        for (k = 0; k < n; k++)
            if (u8_out[k] != u8_in[k]) {
                size_t z;
                printf("DBG u8 n=%u k=%u got=%02x want=%02x\n  in :",
                       (unsigned)n, (unsigned)k, u8_out[k], u8_in[k]);
                for (z = 0; z < 16; z++) printf(" %02x", u8_in[z]);
                printf("\n  out:");
                for (z = 0; z < 16; z++) printf(" %02x", u8_out[z]);
                printf("\n");
                break;
            }
        for (k = 0; k < n; k++)  CHECK(u8_out[k]==u8_in[k], "partial u8 store [0..n)");
        for (k = n; k < 16; k++) CHECK(u8_out[k]==0xEE,     "partial u8 store [n..16) untouched");
    }

    /* u16: memset 填的是字节，所以 uint16 元素值是 0xEEEE */
    for (n = 0; n <= 8; n++) {
        for (k = 0; k < 8; k++) u16_in[k] = rnd_u16();
        memset(u16_out, 0xEE, sizeof u16_out);
        simd_v16u_8 v = simd_load_u16_partial(u16_in, n);
        {
            uint16_t check[8];
            simd_store_u16(check, v);
            for (k = 0; k < n; k++)  CHECK(check[k]==u16_in[k], "partial u16 load [0..n)");
            for (k = n; k < 8; k++) CHECK(check[k]==0,         "partial u16 load [n..8) zero");
        }
        simd_store_u16_partial(u16_out, v, n);
        for (k = 0; k < n; k++)
            if (u16_out[k] != u16_in[k]) {
                size_t z;
                printf("DBG u16 n=%u k=%u got=%04x want=%04x\n  in :",
                       (unsigned)n, (unsigned)k, u16_out[k], u16_in[k]);
                for (z = 0; z < 8; z++) printf(" %04x", u16_in[z]);
                printf("\n  out:");
                for (z = 0; z < 8; z++) printf(" %04x", u16_out[z]);
                printf("\n");
                break;
            }
        for (k = 0; k < n; k++) CHECK(u16_out[k]==u16_in[k], "partial u16 store [0..n)");
        /* 修复：memset 0xEE 后，uint16 元素是 0xEEEE，而非 0xEE */
        for (k = n; k < 8; k++) CHECK(u16_out[k]==0xEEEEu,   "partial u16 store [n..8) untouched");
    }

    /* i32: memset 0xEE 后，int32 元素是 0xEEEEEEEE（有符号） */
    for (n = 0; n <= 4; n++) {
        for (k = 0; k < 4; k++) i32_in[k] = rnd_i32();
        memset(i32_out, 0xEE, sizeof i32_out);
        simd_v32i_4 v = simd_load_i32_partial(i32_in, n);
        {
            int32_t check[4];
            simd_store_i32(check, v);
            for (k = 0; k < n; k++)  CHECK(check[k]==i32_in[k], "partial i32 load [0..n)");
            for (k = n; k < 4; k++) CHECK(check[k]==0,         "partial i32 load [n..4) zero");
        }
        simd_store_i32_partial(i32_out, v, n);
        for (k = 0; k < n; k++) CHECK(i32_out[k]==i32_in[k], "partial i32 store [0..n)");
        /* 修复：memset 0xEE 后，int32 元素是 0xEEEEEEEE（有符号，即 -286331154） */
        for (k = n; k < 4; k++) CHECK(i32_out[k]==(int32_t)0xEEEEEEEEu, "partial i32 store [n..4) untouched");
    }

    /* f32 */
    for (n = 0; n <= 4; n++) {
        for (k = 0; k < 4; k++) f32_in[k] = rnd_f32();
        memset(f32_out, 0xEE, sizeof f32_out);
        simd_v32f_4 v = simd_load_f32_partial(f32_in, n);
        {
            float check[4];
            simd_store_f32(check, v);
            for (k = 0; k < n; k++)  CHECK(check[k]==f32_in[k], "partial f32 load [0..n)");
            for (k = n; k < 4; k++) CHECK(check[k]==0.0f,      "partial f32 load [n..4) zero");
        }
        simd_store_f32_partial(f32_out, v, n);
        for (k = 0; k < n; k++) CHECK(f32_out[k]==f32_in[k], "partial f32 store [0..n)");
        {
            const uint8_t *tail = (const uint8_t*)f32_out + n * sizeof(float);
            size_t b, nbytes = (4 - n) * sizeof(float);
            for (b = 0; b < nbytes; b++) CHECK(tail[b]==0xEE, "partial f32 store [n..4) untouched");
        }
    }
}

/* Partial loads must not read beyond p[n-1]: run this under ASan/valgrind. */
static void test_partial_short_buffer(void) {
    uint8_t *p = (uint8_t*)malloc(9);
    uint8_t out[16];
    int i;
    if (!p) { CHECK(0, "malloc(9)"); return; }
    for (i = 0; i < 9; i++) p[i] = (uint8_t)(i + 1);
    simd_store_u8(out, simd_load_u8_partial(p, 9));
    for (i = 0; i < 9; i++)  CHECK(out[i] == p[i], "short buffer partial [0..n)");
    for (i = 9; i < 16; i++) CHECK(out[i] == 0,    "short buffer partial [n..16) zero");
    free(p);
}

#if !defined(_WIN32)
/* End the buffer at a PROT_NONE page so any read past p[n-1] faults. */
static void test_partial_guard_page(void) {
    long page = sysconf(_SC_PAGESIZE);
    void *mem = NULL;
    uint8_t *base, *end;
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

    {
        uint8_t *p = end - 9;
        uint8_t out[16];
        for (i = 0; i < 16; i++) out[i] = 0xEE;
        for (i = 0; i < 9; i++) p[i] = (uint8_t)(0x40 + i);
        simd_store_u8(out, simd_load_u8_partial(p, 9));
        for (i = 0; i < 9; i++)  CHECK(out[i] == (uint8_t)(0x40 + i), "guard u8 [0..9)");
        for (i = 9; i < 16; i++) CHECK(out[i] == 0, "guard u8 zero fill");
    }
    {
        uint8_t *p = end - 15;
        uint8_t out[16];
        for (i = 0; i < 15; i++) p[i] = (uint8_t)(0x50 + i);
        simd_store_u8(out, simd_load_u8_partial(p, 15));
        for (i = 0; i < 15; i++) CHECK(out[i] == (uint8_t)(0x50 + i), "guard u8 [0..15)");
        CHECK(out[15] == 0, "guard u8 [15] zero");
    }
    {
        uint16_t *p = (uint16_t*)(void*)(end - 5 * (long)sizeof(uint16_t));
        uint16_t out[8];
        for (i = 0; i < 5; i++) p[i] = (uint16_t)(0x6000 + i);
        simd_store_u16(out, simd_load_u16_partial(p, 5));
        for (i = 0; i < 5; i++) CHECK(out[i] == (uint16_t)(0x6000 + i), "guard u16 [0..5)");
        for (i = 5; i < 8; i++) CHECK(out[i] == 0, "guard u16 zero fill");
    }
    {
        int32_t *p = (int32_t*)(void*)(end - 3 * (long)sizeof(int32_t));
        int32_t out[4];
        for (i = 0; i < 3; i++) p[i] = (int32_t)(0x70000000 + i);
        simd_store_i32(out, simd_load_i32_partial(p, 3));
        for (i = 0; i < 3; i++) CHECK(out[i] == (int32_t)(0x70000000 + i), "guard i32 [0..3)");
        CHECK(out[3] == 0, "guard i32 zero fill");
    }
    {
        float *p = (float*)(void*)(end - 3 * (long)sizeof(float));
        float out[4];
        for (i = 0; i < 3; i++) p[i] = (float)i + 0.5f;
        simd_store_f32(out, simd_load_f32_partial(p, 3));
        for (i = 0; i < 3; i++) CHECK(out[i] == (float)i + 0.5f, "guard f32 [0..3)");
        CHECK(out[3] == 0.0f, "guard f32 zero fill");
    }

    mprotect(base + page, (size_t)page, PROT_READ | PROT_WRITE);
    free(mem);
}
#endif

/* n > lanes must clamp; `_safe` aliases must behave like the partial loads. */static void test_partial_bounds(void) {
    uint8_t  in8[16],  out8[16];
    uint16_t in16[8],  out16[8];
    int32_t  in32[4],  out32[4];
    float    in32f[4], out32f[4];
    size_t k;

    for (k = 0; k < 16; k++) in8[k] = (uint8_t)(0xA0 + k);
    for (k = 0; k < 8;  k++) in16[k] = (uint16_t)(0xB000 + k);
    for (k = 0; k < 4;  k++) { in32[k] = (int32_t)(0xC0000000u + k); in32f[k] = (float)k + 0.5f; }

    simd_store_u8(out8, simd_load_u8_partial(in8, 100));
    CHECK_MEM(in8, out8, 16, "partial u8 clamps n > 16");
    simd_store_u16(out16, simd_load_u16_partial(in16, 100));
    CHECK_MEM(in16, out16, 16, "partial u16 clamps n > 8");
    simd_store_i32(out32, simd_load_i32_partial(in32, 100));
    CHECK_MEM(in32, out32, 16, "partial i32 clamps n > 4");
    simd_store_f32(out32f, simd_load_f32_partial(in32f, 100));
    CHECK_MEM(in32f, out32f, 16, "partial f32 clamps n > 4");

    memset(out8, 0, 16);
    simd_store_u8(out8, simd_load_u8_partial_safe(in8, 7));
    for (k = 0; k < 7;  k++) CHECK(out8[k]==in8[k], "safe u8 load [0..n)");
    for (k = 7; k < 16; k++) CHECK(out8[k]==0,      "safe u8 load [n..16) zero");

    memset(out16, 0, 16);
    simd_store_u16(out16, simd_load_u16_partial_safe(in16, 3));
    for (k = 0; k < 3; k++) CHECK(out16[k]==in16[k], "safe u16 load [0..n)");
    for (k = 3; k < 8; k++) CHECK(out16[k]==0,       "safe u16 load [n..8) zero");

    memset(out32, 0, 16);
    simd_store_i32(out32, simd_load_i32_partial_safe(in32, 2));
    for (k = 0; k < 2; k++) CHECK(out32[k]==in32[k], "safe i32 load [0..n)");
    for (k = 2; k < 4; k++) CHECK(out32[k]==0,       "safe i32 load [n..4) zero");

    memset(out32f, 0, 16);
    simd_store_f32(out32f, simd_load_f32_partial_safe(in32f, 1));
    CHECK(out32f[0]==in32f[0], "safe f32 load [0]");
    for (k = 1; k < 4; k++) CHECK(out32f[k]==0.0f, "safe f32 load [1..4) zero");
}

static void test_stream(void) {
    /* 只验证语义正确性；非临时存储的性能收益需用真实 bench 观察 */
    TEST_ALIGN16 union { uint8_t u8[16]; uint16_t u16[8]; int32_t i32[4]; float f32[4]; }
        in, out;
    int i;

    for (i = 0; i < 16; i++) in.u8[i]  = rnd_u8();
    for (i = 0; i < 8;  i++) in.u16[i] = rnd_u16();
    for (i = 0; i < 4;  i++) in.i32[i] = rnd_i32();
    for (i = 0; i < 4;  i++) in.f32[i] = rnd_f32();

    memset(&out, 0, sizeof out);
    simd_store_u8_stream (out.u8,  simd_load_u8 (in.u8));  simd_stream_fence();
    CHECK_MEM(in.u8,  out.u8,  16, "stream u8");
    memset(&out, 0, sizeof out);
    simd_store_u16_stream(out.u16, simd_load_u16(in.u16)); simd_stream_fence();
    CHECK_MEM(in.u16, out.u16, 16, "stream u16");
    memset(&out, 0, sizeof out);
    simd_store_i32_stream(out.i32, simd_load_i32(in.i32)); simd_stream_fence();
    CHECK_MEM(in.i32, out.i32, 16, "stream i32");
    memset(&out, 0, sizeof out);
    simd_store_f32_stream(out.f32, simd_load_f32(in.f32)); simd_stream_fence();
    CHECK_MEM(in.f32, out.f32, 16, "stream f32");
}

static void test_lane(void) {
    uint8_t  u8_in[16],  u8_out[16];
    uint16_t u16_in[8],  u16_out[8];
    int32_t  i32_in[4],  i32_out[4];
    float    f32_in[4],  f32_out[4];
    int i;

    for (i = 0; i < 16; i++) u8_in[i]  = (uint8_t)(i*7+3);
    for (i = 0; i < 8;  i++) u16_in[i] = (uint16_t)(i*1111+1);
    for (i = 0; i < 4;  i++) i32_in[i] = rnd_i32();
    for (i = 0; i < 4;  i++) f32_in[i] = rnd_f32();

    /* 循环变量 i 不是编译期常量，必须用 _var 函数版本 */
    {
        simd_v8u_16 v = simd_load_u8(u8_in);
        for (i = 0; i < 16; i++)
            CHECK(simd_get_u8_var(v, i) == u8_in[i], "get_u8 lane");
        v = simd_set_lane_u8_var(v, 5, 0x5A);
        u8_in[5] = 0x5A;
        simd_store_u8(u8_out, v);
        CHECK_MEM(u8_in, u8_out, 16, "set_lane_u8");
    }
    {
        simd_v16u_8 v = simd_load_u16(u16_in);
        for (i = 0; i < 8; i++)
            CHECK(simd_get_u16_var(v, i) == u16_in[i], "get_u16 lane");
        v = simd_set_lane_u16_var(v, 3, 0xBEEF);
        u16_in[3] = 0xBEEF;
        simd_store_u16(u16_out, v);
        CHECK_MEM(u16_in, u16_out, 16, "set_lane_u16");
    }
    {
        simd_v32i_4 v = simd_load_i32(i32_in);
        for (i = 0; i < 4; i++)
            CHECK(simd_get_i32_var(v, i) == i32_in[i], "get_i32 lane");
        v = simd_set_lane_i32_var(v, 2, -777);
        i32_in[2] = -777;
        simd_store_i32(i32_out, v);
        CHECK_MEM(i32_in, i32_out, 16, "set_lane_i32");
    }
    {
        simd_v32f_4 v = simd_load_f32(f32_in);
        for (i = 0; i < 4; i++)
            CHECK(simd_get_f32_var(v, i) == f32_in[i], "get_f32 lane");
        v = simd_set_lane_f32_var(v, 1, 42.5f);
        f32_in[1] = 42.5f;
        simd_store_f32(f32_out, v);
        CHECK_MEM(f32_in, f32_out, 16, "set_lane_f32");
    }
}

/* ============================================================
 * Extended operator tests
 * ============================================================ */
static void test_sub(void) {
    uint8_t  a8[16], b8[16], o8[16];
    int8_t   ai8[16], bi8[16], oi8[16];
    uint16_t a16[8], b16[8], o16[8];
    int16_t  ai16[8], bi16[8], oi16[8];
    int32_t  a32[4], b32[4], o32[4];
    float    af32[4], bf32[4], of32[4];
    int i;

    for (i = 0; i < 16; i++) { a8[i]=rnd_u8(); b8[i]=rnd_u8();
                               ai8[i]=(int8_t)rnd_u8(); bi8[i]=(int8_t)rnd_u8(); }
    for (i = 0; i < 8;  i++) { a16[i]=rnd_u16(); b16[i]=rnd_u16();
                               ai16[i]=(int16_t)rnd_u16(); bi16[i]=(int16_t)rnd_u16(); }
    for (i = 0; i < 4;  i++) { a32[i]=rnd_i32(); b32[i]=rnd_i32();
                               af32[i]=rnd_f32(); bf32[i]=rnd_f32(); }

    simd_store_u8 (o8,   simd_sub_u8 (simd_load_u8 (a8),   simd_load_u8 (b8)));
    simd_store_i8 (oi8,  simd_sub_i8 (simd_load_i8 (ai8),  simd_load_i8 (bi8)));
    simd_store_u16(o16,  simd_sub_u16(simd_load_u16(a16),  simd_load_u16(b16)));
    simd_store_i16(oi16, simd_sub_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    simd_store_i32(o32,  simd_sub_i32(simd_load_i32(a32),  simd_load_i32(b32)));
    simd_store_f32(of32, simd_sub_f32(simd_load_f32(af32), simd_load_f32(bf32)));

    for (i = 0; i < 16; i++) {
        CHECK(o8[i]  == (uint8_t)(a8[i] - b8[i]), "sub_u8");
        CHECK(oi8[i] == (int8_t)((uint8_t)ai8[i] - (uint8_t)bi8[i]), "sub_i8");
    }
    for (i = 0; i < 8; i++) {
        CHECK(o16[i]  == (uint16_t)(a16[i] - b16[i]), "sub_u16");
        CHECK(oi16[i] == (int16_t)((uint16_t)ai16[i] - (uint16_t)bi16[i]), "sub_i16");
    }
    for (i = 0; i < 4; i++) {
        CHECK(o32[i]  == (int32_t)((uint32_t)a32[i] - (uint32_t)b32[i]), "sub_i32");
        CHECK(of32[i] == af32[i] - bf32[i], "sub_f32");
    }
}

static void test_bitwise(void) {
    uint8_t a[16], b[16], o[16];
    int i;
    for (i = 0; i < 16; i++) { a[i] = rnd_u8(); b[i] = rnd_u8(); }

    simd_store_u8(o, simd_and_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 16; i++) CHECK(o[i] == (uint8_t)(a[i] & b[i]), "and_u8");

    simd_store_u8(o, simd_or_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 16; i++) CHECK(o[i] == (uint8_t)(a[i] | b[i]), "or_u8");

    simd_store_u8(o, simd_xor_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 16; i++) CHECK(o[i] == (uint8_t)(a[i] ^ b[i]), "xor_u8");

    simd_store_u8(o, simd_andnot_u8(simd_load_u8(a), simd_load_u8(b)));
    for (i = 0; i < 16; i++) CHECK(o[i] == (uint8_t)(a[i] & (uint8_t)~b[i]), "andnot_u8");

    simd_store_u8(o, simd_not_u8(simd_load_u8(a)));
    for (i = 0; i < 16; i++) CHECK(o[i] == (uint8_t)~a[i], "not_u8");
}

static void test_minmax(void) {
    uint8_t  a8[16], b8[16], o8[16];
    int8_t   ai8[16], bi8[16], oi8[16];
    uint16_t a16[8], b16[8], o16[8];
    int16_t  ai16[8], bi16[8], oi16[8];
    int32_t  a32[4], b32[4], o32[4];
    int i;

    for (i = 0; i < 16; i++) {
        a8[i]  = (uint8_t)((i & 1) ? rnd_u8() : 0x00 + i);
        b8[i]  = (uint8_t)((i & 2) ? rnd_u8() : 0xFF - i);
        ai8[i] = (int8_t)a8[i];
        bi8[i] = (int8_t)b8[i];
    }
    for (i = 0; i < 8; i++) {
        a16[i]  = (uint16_t)((i & 1) ? rnd_u16() : 0x8000 + i);
        b16[i]  = (uint16_t)((i & 2) ? rnd_u16() : 0x7FFF - i);
        ai16[i] = (int16_t)a16[i];
        bi16[i] = (int16_t)b16[i];
    }
    for (i = 0; i < 4; i++) { a32[i] = rnd_i32(); b32[i] = rnd_i32(); }

    simd_store_u8 (o8,   simd_min_u8 (simd_load_u8 (a8),  simd_load_u8 (b8)));
    for (i = 0; i < 16; i++) CHECK(o8[i] == (a8[i] < b8[i] ? a8[i] : b8[i]), "min_u8");
    simd_store_u8 (o8,   simd_max_u8 (simd_load_u8 (a8),  simd_load_u8 (b8)));
    for (i = 0; i < 16; i++) CHECK(o8[i] == (a8[i] > b8[i] ? a8[i] : b8[i]), "max_u8");

    simd_store_i8 (oi8,  simd_min_i8 (simd_load_i8 (ai8), simd_load_i8 (bi8)));
    for (i = 0; i < 16; i++) CHECK(oi8[i] == (ai8[i] < bi8[i] ? ai8[i] : bi8[i]), "min_i8");
    simd_store_i8 (oi8,  simd_max_i8 (simd_load_i8 (ai8), simd_load_i8 (bi8)));
    for (i = 0; i < 16; i++) CHECK(oi8[i] == (ai8[i] > bi8[i] ? ai8[i] : bi8[i]), "max_i8");

    simd_store_u16(o16,  simd_min_u16(simd_load_u16(a16), simd_load_u16(b16)));
    for (i = 0; i < 8; i++) CHECK(o16[i] == (a16[i] < b16[i] ? a16[i] : b16[i]), "min_u16");
    simd_store_u16(o16,  simd_max_u16(simd_load_u16(a16), simd_load_u16(b16)));
    for (i = 0; i < 8; i++) CHECK(o16[i] == (a16[i] > b16[i] ? a16[i] : b16[i]), "max_u16");

    simd_store_i16(oi16, simd_min_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 8; i++) CHECK(oi16[i] == (ai16[i] < bi16[i] ? ai16[i] : bi16[i]), "min_i16");
    simd_store_i16(oi16, simd_max_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 8; i++) CHECK(oi16[i] == (ai16[i] > bi16[i] ? ai16[i] : bi16[i]), "max_i16");

    simd_store_i32(o32,  simd_min_i32(simd_load_i32(a32), simd_load_i32(b32)));
    for (i = 0; i < 4; i++) CHECK(o32[i] == (a32[i] < b32[i] ? a32[i] : b32[i]), "min_i32");
    simd_store_i32(o32,  simd_max_i32(simd_load_i32(a32), simd_load_i32(b32)));
    for (i = 0; i < 4; i++) CHECK(o32[i] == (a32[i] > b32[i] ? a32[i] : b32[i]), "max_i32");
}

static void test_saturating(void) {
    uint8_t  a8[16], b8[16], o8[16];
    int8_t   ai8[16], bi8[16], oi8[16];
    uint16_t a16[8], b16[8], o16[8];
    int16_t  ai16[8], bi16[8], oi16[8];
    int i;

    for (i = 0; i < 16; i++) {
        a8[i] = rnd_u8(); b8[i] = rnd_u8();
        ai8[i] = (int8_t)rnd_u8(); bi8[i] = (int8_t)rnd_u8();
    }
    for (i = 0; i < 8; i++) {
        a16[i] = rnd_u16(); b16[i] = rnd_u16();
        ai16[i] = (int16_t)rnd_u16(); bi16[i] = (int16_t)rnd_u16();
    }
    /* boundary lanes */
    a8[0] = 0xFF; b8[0] = 0x01;  a8[1] = 0x00; b8[1] = 0x01;
    a8[2] = 0x80; b8[2] = 0x80;  a8[3] = 0x7F; b8[3] = 0x7F;
    ai8[0] = 127; bi8[0] = 1;  ai8[1] = -128; bi8[1] = 1;
    ai8[2] = -100; bi8[2] = 100;  ai8[3] = -128; bi8[3] = -1;
    a16[0] = 0xFFFF; b16[0] = 1;  a16[1] = 0; b16[1] = 1;
    ai16[0] = 32767; bi16[0] = 1; ai16[1] = -32768; bi16[1] = 1;
    ai16[2] = -20000; bi16[2] = 20000; ai16[3] = -32768; bi16[3] = -1;

    simd_store_u8(o8, simd_adds_u8(simd_load_u8(a8), simd_load_u8(b8)));
    for (i = 0; i < 16; i++) { unsigned s=(unsigned)a8[i]+(unsigned)b8[i]; CHECK(o8[i]==(uint8_t)(s>255u?255u:s), "adds_u8"); }
    simd_store_u8(o8, simd_subs_u8(simd_load_u8(a8), simd_load_u8(b8)));
    for (i = 0; i < 16; i++) CHECK(o8[i]==(uint8_t)(a8[i]>b8[i]?(a8[i]-b8[i]):0), "subs_u8");

    simd_store_i8(oi8, simd_adds_i8(simd_load_i8(ai8), simd_load_i8(bi8)));
    for (i = 0; i < 16; i++) { int s=(int)ai8[i]+(int)bi8[i]; CHECK(oi8[i]==(int8_t)(s>127?127:(s<-128?-128:s)), "adds_i8"); }
    simd_store_i8(oi8, simd_subs_i8(simd_load_i8(ai8), simd_load_i8(bi8)));
    for (i = 0; i < 16; i++) { int s=(int)ai8[i]-(int)bi8[i]; CHECK(oi8[i]==(int8_t)(s>127?127:(s<-128?-128:s)), "subs_i8"); }

    simd_store_u16(o16, simd_adds_u16(simd_load_u16(a16), simd_load_u16(b16)));
    for (i = 0; i < 8; i++) { uint32_t s=(uint32_t)a16[i]+(uint32_t)b16[i]; CHECK(o16[i]==(uint16_t)(s>65535u?65535u:s), "adds_u16"); }
    simd_store_u16(o16, simd_subs_u16(simd_load_u16(a16), simd_load_u16(b16)));
    for (i = 0; i < 8; i++) CHECK(o16[i]==(uint16_t)(a16[i]>b16[i]?(a16[i]-b16[i]):0), "subs_u16");

    simd_store_i16(oi16, simd_adds_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 8; i++) { int s=(int)ai16[i]+(int)bi16[i]; CHECK(oi16[i]==(int16_t)(s>32767?32767:(s<-32768?-32768:s)), "adds_i16"); }
    simd_store_i16(oi16, simd_subs_i16(simd_load_i16(ai16), simd_load_i16(bi16)));
    for (i = 0; i < 8; i++) { int s=(int)ai16[i]-(int)bi16[i]; CHECK(oi16[i]==(int16_t)(s>32767?32767:(s<-32768?-32768:s)), "subs_i16"); }
}

static void test_abs(void) {
    int8_t  a8[16],  o8[16];
    int16_t a16[8],  o16[8];
    int32_t a32[4],  o32[4];
    int i;

    for (i = 0; i < 16; i++) a8[i]  = (int8_t)rnd_u8();
    for (i = 0; i < 8;  i++) a16[i] = (int16_t)rnd_u16();
    for (i = 0; i < 4;  i++) a32[i] = rnd_i32();
    a8[0] = -128; a8[1] = 127; a8[2] = 0; a8[3] = -1;
    a16[0] = -32768; a16[1] = 32767; a16[2] = 0; a16[3] = -1;
    a32[0] = INT32_MIN; a32[1] = INT32_MAX; a32[2] = 0; a32[3] = -1;

    simd_store_i8(o8, simd_abs_i8(simd_load_i8(a8)));
    for (i = 0; i < 16; i++) {
        uint8_t u = (uint8_t)a8[i];
        CHECK(o8[i] == (int8_t)(a8[i] < 0 ? (uint8_t)(0u - u) : u), "abs_i8");
    }
    simd_store_i16(o16, simd_abs_i16(simd_load_i16(a16)));
    for (i = 0; i < 8; i++) {
        uint16_t u = (uint16_t)a16[i];
        CHECK(o16[i] == (int16_t)(a16[i] < 0 ? (uint16_t)(0u - u) : u), "abs_i16");
    }
    simd_store_i32(o32, simd_abs_i32(simd_load_i32(a32)));
    for (i = 0; i < 4; i++) {
        uint32_t u = (uint32_t)a32[i];
        CHECK(o32[i] == (int32_t)(a32[i] < 0 ? (uint32_t)(0u - u) : u), "abs_i32");
    }
}

#define CHECK_SHIFT(N) do { \
    int k; \
    simd_store_u16(o16, simd_shl_u16(simd_load_u16(a16), (N))); \
    for (k = 0; k < 8; k++) CHECK(o16[k] == (uint16_t)((uint32_t)a16[k] << (N)), "shl_u16"); \
    simd_store_u16(o16, simd_shr_u16(simd_load_u16(a16), (N))); \
    for (k = 0; k < 8; k++) CHECK(o16[k] == (uint16_t)(a16[k] >> (N)), "shr_u16"); \
    simd_store_i16(oi16, simd_shl_i16(simd_load_i16(ai16), (N))); \
    for (k = 0; k < 8; k++) CHECK(oi16[k] == (int16_t)(uint16_t)((uint32_t)(uint16_t)ai16[k] << (N)), "shl_i16"); \
    simd_store_i16(oi16, simd_srl_i16(simd_load_i16(ai16), (N))); \
    for (k = 0; k < 8; k++) CHECK(oi16[k] == (int16_t)((uint16_t)ai16[k] >> (N)), "srl_i16"); \
    simd_store_i16(oi16, simd_sra_i16(simd_load_i16(ai16), (N))); \
    for (k = 0; k < 8; k++) CHECK(oi16[k] == (int16_t)(ai16[k] >> (N)), "sra_i16"); \
    simd_store_i32(o32, simd_shl_i32(simd_load_i32(a32), (N))); \
    for (k = 0; k < 4; k++) CHECK(o32[k] == (int32_t)((uint32_t)a32[k] << (N)), "shl_i32"); \
    simd_store_i32(o32, simd_srl_i32(simd_load_i32(a32), (N))); \
    for (k = 0; k < 4; k++) CHECK(o32[k] == (int32_t)((uint32_t)a32[k] >> (N)), "srl_i32"); \
    simd_store_i32(o32, simd_sra_i32(simd_load_i32(a32), (N))); \
    for (k = 0; k < 4; k++) CHECK(o32[k] == (a32[k] >> (N)), "sra_i32"); \
} while (0)

static void test_shift(void) {
    uint16_t a16[8], o16[8];
    int16_t  ai16[8], oi16[8];
    int32_t  a32[4], o32[4];
    int i;

    for (i = 0; i < 8; i++) { a16[i] = rnd_u16(); ai16[i] = (int16_t)rnd_u16(); }
    for (i = 0; i < 4; i++) a32[i] = rnd_i32();

    CHECK_SHIFT(0);
    CHECK_SHIFT(1);
    CHECK_SHIFT(3);
    CHECK_SHIFT(7);
    CHECK_SHIFT(15);
}
#undef CHECK_SHIFT

static void test_hsum(void) {
    int32_t a[4] = { 1, -2, INT32_MAX, INT32_MAX };
    float   f[4] = { 1.5f, -2.25f, 3.0f, 4.75f };
    uint32_t s = 0;
    int i;

    for (i = 0; i < 4; i++) s += (uint32_t)a[i];
    CHECK(simd_hsum_i32(simd_load_i32(a)) == (int32_t)s, "hsum_i32 wraps");
    CHECK(simd_hsum_f32(simd_load_f32(f)) == 7.0f, "hsum_f32");
}

static void test_runtime_detect(void) {
    int sse  = simd_runtime_has_sse41();
    int neon = simd_runtime_has_neon();

    CHECK(sse == 0 || sse == 1, "runtime sse41 is boolean");
    CHECK(neon == 0 || neon == 1, "runtime neon is boolean");
#if defined(SIMD_ARCH_X86)
    CHECK(sse == 1, "SSE4.1 backend requires runtime SSE4.1");
#endif
#if defined(SIMD_ARCH_NEON)
    CHECK(neon == 1, "NEON backend requires NEON");
#endif
}

/* ============================================================
 * Benchmark infrastructure (unchanged from original)
 * ============================================================ */
typedef struct { const char *name; double ns_per_vec; double ns_per_elem; } bench_result;

#define BENCH_ITERS 200000ULL
#define BENCH_NVEC  64
static volatile uint32_t g_sink;

static bench_result make_result(const char *name, double ns, double vecs, double elems) {
    bench_result r;
    r.name = name;
    r.ns_per_vec  = ns / vecs;
    r.ns_per_elem = ns / elems;
    return r;
}

static bench_result bench_add_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_u8(acc, simd_load_u8(b[i]));
            acc = simd_add_u8(acc, simd_load_u8(a[i]));
        }
    }
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("add_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC*2.0,
        (double)BENCH_ITERS*BENCH_NVEC*2.0*16.0);
}

static bench_result bench_mul_u16(void) {
    uint16_t a[BENCH_NVEC][8], b[BENCH_NVEC][8];
    simd_v16u_8 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 8; j++) { a[i][j] = rnd_u16(); b[i][j] = rnd_u16(); }
    }
    acc = simd_load_u16(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++)
            acc = simd_add_u16(acc, simd_mul_u16(simd_load_u16(a[i]), simd_load_u16(b[i])));
    }
    t1 = now_ns();
    simd_store_u16(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("mul_u16", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*8.0);
}

static bench_result bench_add_f32(void) {
    float a[BENCH_NVEC][4], b[BENCH_NVEC][4];
    simd_v32f_4 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 4; j++) { a[i][j] = rnd_f32(); b[i][j] = rnd_f32(); }
    }
    acc = simd_load_f32(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++)
            acc = simd_add_f32(acc, simd_load_f32(b[i]));
    t1 = now_ns();
    simd_store_f32(a[0], acc); g_sink = f32_bits(a[0][0]);
    ns = t1 - t0;
    return make_result("add_f32", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*4.0);
}

static bench_result bench_shuffle_u8(void) {
    uint8_t a[BENCH_NVEC][16], m[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); m[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++)
            acc = simd_shuffle_u8(acc, simd_load_u8(m[i]));
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("shuffle_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*16.0);
}

static bench_result bench_movemask_u8(void) {
    uint8_t a[BENCH_NVEC][16];
    simd_v8u_16 acc; uint32_t sum = 0;
    int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) a[i][j] = rnd_u8();
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_u8(acc, simd_load_u8(a[i]));
            sum += simd_movemask_u8(acc);
        }
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_result("movemask_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*16.0);
}

/* 新增加载接口 bench: partial load, several n values.  N must stay a
 * literal so the partial-load fast paths are specialised per call site. */
#define BENCH_PARTIAL_U8(N, NAME)                                          \
static bench_result bench_partial_load_u8_##N(void) {                      \
    uint8_t a[BENCH_NVEC][16];                                             \
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;     \
    for (i = 0; i < BENCH_NVEC; i++) {                                     \
        int j; for (j = 0; j < 16; j++) a[i][j] = rnd_u8();               \
    }                                                                      \
    acc = simd_set1_u8(0);                                                 \
    t0 = now_ns();                                                         \
    for (it = 0; it < BENCH_ITERS; it++)                                   \
        for (i = 0; i < BENCH_NVEC; i++)                                   \
            acc = simd_add_u8(acc, simd_load_u8_partial(a[i], N));         \
    t1 = now_ns();                                                         \
    simd_store_u8(a[0], acc); g_sink = a[0][0];                            \
    ns = t1 - t0;                                                          \
    return make_result(NAME, ns,                                           \
        (double)BENCH_ITERS*BENCH_NVEC,                                    \
        (double)BENCH_ITERS*BENCH_NVEC*(double)(N));                       \
}

BENCH_PARTIAL_U8(1,  "load_partial1_u8")
BENCH_PARTIAL_U8(8,  "load_partial8_u8")
BENCH_PARTIAL_U8(9,  "load_partial9_u8")
BENCH_PARTIAL_U8(15, "load_partial15_u8")

/* Partial-store bench: n stays a literal so the specialised lengths are
 * visible at the call site, same rule as the partial-load benches above.
 * The accumulator changes every iteration, so the store cannot be hoisted
 * out of the loop, and out[] is summed into g_sink so nothing is dead. */
#define BENCH_PARTIAL_STORE_U8(N, NAME)                                    \
static bench_result bench_partial_store_u8_##N(void) {                     \
    uint8_t a[BENCH_NVEC][16], out[BENCH_NVEC][16];                        \
    simd_v8u_16 acc; uint32_t sink = 0;                                    \
    int i; unsigned long long it; double t0, t1, ns;                       \
    for (i = 0; i < BENCH_NVEC; i++) {                                     \
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); out[i][j] = 0; } \
    }                                                                      \
    acc = simd_load_u8(a[0]);                                              \
    t0 = now_ns();                                                         \
    for (it = 0; it < BENCH_ITERS; it++)                                   \
        for (i = 0; i < BENCH_NVEC; i++) {                                 \
            simd_store_u8_partial(out[i], acc, N);                         \
            acc = simd_add_u8(acc, simd_load_u8(a[i]));                    \
        }                                                                  \
    t1 = now_ns();                                                         \
    for (i = 0; i < BENCH_NVEC; i++) sink += out[i][0];                    \
    g_sink = sink;                                                         \
    ns = t1 - t0;                                                          \
    return make_result(NAME, ns,                                           \
        (double)BENCH_ITERS*BENCH_NVEC,                                    \
        (double)BENCH_ITERS*BENCH_NVEC*(double)(N));                       \
}

BENCH_PARTIAL_STORE_U8(1,  "store_partial1_u8")
BENCH_PARTIAL_STORE_U8(4,  "store_partial4_u8")
BENCH_PARTIAL_STORE_U8(8,  "store_partial8_u8")
BENCH_PARTIAL_STORE_U8(12, "store_partial12_u8")

static bench_result bench_partial_store_u16_4(void) {
    uint16_t a[BENCH_NVEC][8], out[BENCH_NVEC][8];
    simd_v16u_8 acc; uint32_t sink = 0;
    int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 8; j++) { a[i][j] = rnd_u16(); out[i][j] = 0; }
    }
    acc = simd_load_u16(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            simd_store_u16_partial(out[i], acc, 4);
            acc = simd_add_u16(acc, simd_load_u16(a[i]));
        }
    t1 = now_ns();
    for (i = 0; i < BENCH_NVEC; i++) sink += out[i][0];
    g_sink = sink;
    ns = t1 - t0;
    return make_result("store_partial4_u16", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*4.0);
}

static bench_result bench_partial_store_i32_2(void) {
    int32_t a[BENCH_NVEC][4], out[BENCH_NVEC][4];
    simd_v32i_4 acc; uint32_t sink = 0;
    int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 4; j++) { a[i][j] = (int32_t)rng_next(); out[i][j] = 0; }
    }
    acc = simd_load_i32(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            simd_store_i32_partial(out[i], acc, 2);
            acc = simd_add_i32(acc, simd_load_i32(a[i]));
        }
    t1 = now_ns();
    for (i = 0; i < BENCH_NVEC; i++) sink += (uint32_t)out[i][0];
    g_sink = sink;
    ns = t1 - t0;
    return make_result("store_partial2_i32", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*2.0);
}

static bench_result bench_partial_store_f32_1(void) {
    float a[BENCH_NVEC][4], out[BENCH_NVEC][4];
    simd_v32f_4 acc; uint32_t sink = 0;
    int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 4; j++) { a[i][j] = rnd_f32(); out[i][j] = 0.0f; }
    }
    acc = simd_load_f32(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            simd_store_f32_partial(out[i], acc, 1);
            acc = simd_add_f32(acc, simd_load_f32(a[i]));
        }
    t1 = now_ns();
    for (i = 0; i < BENCH_NVEC; i++) sink += f32_bits(out[i][0]);
    g_sink = sink;
    ns = t1 - t0;
    return make_result("store_partial1_f32", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*1.0);
}

/* 新增加载接口 bench: aligned load (aligned 数组) */
static bench_result bench_aligned_load_u8(void) {
    static TEST_ALIGN16 uint8_t a[BENCH_NVEC][16];
    static TEST_ALIGN16 uint8_t b[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8_aligned(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_u8(acc, simd_load_u8_aligned(b[i]));
            acc = simd_add_u8(acc, simd_load_u8_aligned(a[i]));
        }
    }
    t1 = now_ns();
    simd_store_u8_aligned(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("add_u8_aligned", ns,
        (double)BENCH_ITERS*BENCH_NVEC*2.0,
        (double)BENCH_ITERS*BENCH_NVEC*2.0*16.0);
}

static bench_result bench_sub_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_sub_u8(acc, simd_load_u8(b[i]));
            acc = simd_add_u8(acc, simd_load_u8(a[i]));
        }
    }
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("sub_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC*2.0,
        (double)BENCH_ITERS*BENCH_NVEC*2.0*16.0);
}

static bench_result bench_minmax_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++)
            acc = simd_min_u8(acc, simd_max_u8(simd_load_u8(a[i]), simd_load_u8(b[i])));
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("minmax_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*16.0);
}

static bench_result bench_bitwise_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_and_u8(acc, simd_load_u8(a[i]));
            acc = simd_or_u8 (acc, simd_load_u8(b[i]));
        }
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("bitwise_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC*2.0,
        (double)BENCH_ITERS*BENCH_NVEC*2.0*16.0);
}

static bench_result bench_satadd_u8(void) {
    uint8_t a[BENCH_NVEC][16];
    simd_v8u_16 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) a[i][j] = (uint8_t)(j * 3);
    }
    acc = simd_set1_u8(1);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++)
            acc = simd_adds_u8(acc, simd_load_u8(a[i]));
    t1 = now_ns();
    simd_store_u8(a[0], acc); g_sink = a[0][0];
    ns = t1 - t0;
    return make_result("satadd_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*16.0);
}

static bench_result bench_hsum_i32(void) {
    int32_t a[BENCH_NVEC][4];
    uint32_t sum = 0; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 4; j++) a[i][j] = (int32_t)rnd_i32();
    }
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++)
            sum += (uint32_t)simd_hsum_i32(simd_load_i32(a[i]));
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_result("hsum_i32", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*4.0);
}

static bench_result bench_sad_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    uint16_t t[8];
    uint32_t sum = 0; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    }
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            simd_store_u16(t, simd_sad_u8(simd_load_u8(a[i]), simd_load_u8(b[i])));
            sum += (uint32_t)t[0] + t[4];
        }
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_result("sad_u8", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*16.0);
}

static bench_result bench_madd_i16(void) {
    int16_t a[BENCH_NVEC][8], b[BENCH_NVEC][8];
    int32_t t[4];
    uint32_t sum = 0; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 8; j++) { a[i][j] = (int16_t)rnd_u16(); b[i][j] = (int16_t)rnd_u16(); }
    }
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            simd_store_i32(t, simd_madd_i16(simd_load_i16(a[i]), simd_load_i16(b[i])));
            sum += (uint32_t)t[0] + (uint32_t)t[1] + (uint32_t)t[2] + (uint32_t)t[3];
        }
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_result("madd_i16", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*8.0);
}

static bench_result bench_add_i64(void) {
    int64_t a[BENCH_NVEC][2], b[BENCH_NVEC][2], out[2];
    simd_v64i_2 acc; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        a[i][0] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
        a[i][1] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
        b[i][0] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
        b[i][1] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
    }
    acc = simd_load_i64(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_i64(acc, simd_load_i64(b[i]));
            acc = simd_add_i64(acc, simd_load_i64(a[i]));
        }
    t1 = now_ns();
    simd_store_i64(out, acc); g_sink = (uint32_t)out[0];
    ns = t1 - t0;
    return make_result("add_i64", ns,
        (double)BENCH_ITERS*BENCH_NVEC*2.0,
        (double)BENCH_ITERS*BENCH_NVEC*2.0*2.0);
}

static bench_result bench_hsum_i64(void) {
    int64_t a[BENCH_NVEC][2];
    simd_v64i_2 acc;
    uint32_t sum = 0; int i; unsigned long long it; double t0, t1, ns;
    for (i = 0; i < BENCH_NVEC; i++) {
        a[i][0] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
        a[i][1] = ((int64_t)rnd_u16() << 32) | (int64_t)rnd_u16();
    }
    acc = simd_load_i64(a[0]);
    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++)
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_i64(acc, simd_load_i64(a[i]));
            sum += (uint32_t)simd_hsum_i64(acc);
        }
    t1 = now_ns();
    g_sink = sum;
    ns = t1 - t0;
    return make_result("hsum_i64", ns,
        (double)BENCH_ITERS*BENCH_NVEC,
        (double)BENCH_ITERS*BENCH_NVEC*2.0);
}

static bench_result run_bench(bench_result (*fn)(void)) {
    bench_result samples[5]; int i, j;
    for (i = 0; i < 5; i++) samples[i] = fn();
    for (i = 1; i < 5; i++) {
        bench_result key = samples[i]; j = i - 1;
        while (j >= 0 && samples[j].ns_per_vec > key.ns_per_vec) {
            samples[j+1] = samples[j]; j--;
        }
        samples[j+1] = key;
    }
    return samples[2];
}

/* ============================================================
 * Main
 * ============================================================ */
int main(int argc, char **argv) {
    int i;
    bench_result results[26];
    printf("ccsimd.h correctness tests\n");
    printf("--------------------------\n");
    test_load_store();
    test_add();
    test_mul();
    test_sub();
    test_cmp_select();
    test_cmp_masks();
    test_select_masks();
    test_bitwise();
    test_minmax();
    test_saturating();
    test_abs();
    test_shift();
    test_hsum();
    test_shuffle();
    test_cmpgt();
    test_mulhi_avg();
    test_unpack();
    test_maddubs_packus();
    test_as_casts();
    test_adler_helpers();
    test_adler_composite();
    test_u64_f64();
    test_movemask();
    /* extended load/store */
    test_aligned();
    test_set1();
    test_partial();
    test_partial_short_buffer();
    test_partial_bounds();
#if !defined(_WIN32)
    test_partial_guard_page();
#endif
    test_stream();
    test_lane();
    test_runtime_detect();

    if (g_fail == 0) printf("Correctness: ALL TESTS PASSED\n\n");
    else             printf("Correctness: %d TEST(S) FAILED\n\n", g_fail);

    if (argc > 1 && strcmp(argv[1], "--no-bench") == 0)
        return g_fail == 0 ? 0 : 1;

    printf("ccsimd.h micro-benchmarks\n");
    printf("-------------------------\n");
    printf("Note: no CPU pinning, no frequency scaling control. Numbers are\n");
    printf("order-of-magnitude indicators, not cycle-accurate measurements.\n\n");

    results[0]  = run_bench(bench_add_u8);
    results[1]  = run_bench(bench_sub_u8);
    results[2]  = run_bench(bench_mul_u16);
    results[3]  = run_bench(bench_minmax_u8);
    results[4]  = run_bench(bench_bitwise_u8);
    results[5]  = run_bench(bench_satadd_u8);
    results[6]  = run_bench(bench_add_f32);
    results[7]  = run_bench(bench_hsum_i32);
    results[8]  = run_bench(bench_shuffle_u8);
    results[9]  = run_bench(bench_movemask_u8);
    results[10] = run_bench(bench_partial_load_u8_9);
    results[11] = run_bench(bench_aligned_load_u8);
    results[12] = run_bench(bench_partial_load_u8_1);
    results[13] = run_bench(bench_partial_load_u8_8);
    results[14] = run_bench(bench_partial_load_u8_15);
    results[15] = run_bench(bench_sad_u8);
    results[16] = run_bench(bench_madd_i16);
    results[17] = run_bench(bench_add_i64);
    results[18] = run_bench(bench_hsum_i64);
    results[19] = run_bench(bench_partial_store_u8_1);
    results[20] = run_bench(bench_partial_store_u8_4);
    results[21] = run_bench(bench_partial_store_u8_8);
    results[22] = run_bench(bench_partial_store_u8_12);
    results[23] = run_bench(bench_partial_store_u16_4);
    results[24] = run_bench(bench_partial_store_i32_2);
    results[25] = run_bench(bench_partial_store_f32_1);

    printf("%-20s %14s %14s\n", "operation", "ns/vector", "ns/element");
    printf("%-20s %14s %14s\n", "---------", "---------", "----------");
    for (i = 0; i < 26; i++) {
        printf("%-20s %14.3f %14.3f\n",
               results[i].name, results[i].ns_per_vec, results[i].ns_per_elem);
    }
    printf("\n(sink=%u)\n", (unsigned)g_sink);
    return g_fail == 0 ? 0 : 1;
}
