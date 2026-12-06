/*
 * test.c — Differential correctness tests + micro-benchmarks for ccsimd.h
 *
 * Build:
 *   x86:    gcc -O2 -msse4.2 test.c -o test
 *   ARM:    clang -O2 test.c -o test            (NEON is baseline on ARM64)
 *   scalar: gcc -O2 -DCCSIMD_FORCE_SCALAR test.c -o test
 *
 * The correctness section uses a scalar reference implementation and
 * compares against the SIMD path byte-for-byte.  The benchmark section
 * measures throughput of a fixed set of operations and prints
 * nanoseconds-per-vector and nanoseconds-per-element.  It is NOT a
 * substitute for a full benchmark harness (no CPU pinning, no perf
 * counters, no frequency scaling control); treat the numbers as
 * order-of-magnitude indicators, not cycle-accurate measurements.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ccsimd.h"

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
 * Random number generator (xorshift32)
 * ============================================================ */
static uint32_t rng_state = 0x12345678u;
static uint32_t rng_next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static uint8_t  rnd_u8(void)  { return (uint8_t)rng_next(); }
static uint16_t rnd_u16(void) { return (uint16_t)rng_next(); }
static int32_t  rnd_i32(void) { return (int32_t)rng_next(); }
static float    rnd_f32(void) { return (float)((int32_t)rng_next()) / 65536.0f; }

/* ============================================================
 * Scalar reference implementations
 * ============================================================ */
static void ref_add_u8 (const uint8_t  *a, const uint8_t  *b, uint8_t  *o) { int i; for(i=0;i<16;i++) o[i]=(uint8_t)(a[i]+b[i]); }
static void ref_add_u16(const uint16_t *a, const uint16_t *b, uint16_t *o) { int i; for(i=0;i<8;i++)  o[i]=(uint16_t)(a[i]+b[i]); }
static void ref_add_i32(const int32_t  *a, const int32_t  *b, int32_t  *o) { int i; for(i=0;i<4;i++)  o[i]=(int32_t)((uint32_t)a[i]+(uint32_t)b[i]); }
static void ref_add_f32(const float    *a, const float    *b, float    *o) { int i; for(i=0;i<4;i++)  o[i]=a[i]+b[i]; }
static void ref_mul_u16(const uint16_t *a, const uint16_t *b, uint16_t *o) { int i; for(i=0;i<8;i++)  o[i]=(uint16_t)(a[i]*b[i]); }
static void ref_mul_i32(const int32_t  *a, const int32_t  *b, int32_t  *o) { int i; for(i=0;i<4;i++)  o[i]=(int32_t)((uint32_t)a[i]*(uint32_t)b[i]); }
static void ref_mul_f32(const float    *a, const float    *b, float    *o) { int i; for(i=0;i<4;i++)  o[i]=a[i]*b[i]; }
static void ref_cmp_eq_i32(const int32_t *a, const int32_t *b, int32_t *o) { int i; for(i=0;i<4;i++) o[i]=(a[i]==b[i])?-1:0; }
static void ref_shuffle_u8(const uint8_t *a, const uint8_t *m, uint8_t *o) { int i; for(i=0;i<16;i++) o[i]=(m[i]&0x80)?0:a[m[i]&0x0F]; }
static uint32_t ref_movemask_u8(const uint8_t *v) { uint32_t r=0; int i; for(i=0;i<16;i++) if(v[i]&0x80) r|=(1u<<i); return r; }

/* ============================================================
 * Assertion helpers
 * ============================================================ */
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("FAIL: %s  (line %d)\n", msg, __LINE__); \
        g_fail++; \
    } \
} while (0)

#define CHECK_MEM(a, b, n, msg) do { \
    if (memcmp((a), (b), (n)) != 0) { \
        printf("FAIL: %s  (line %d)\n", msg, __LINE__); \
        g_fail++; \
    } \
} while (0)

/* ============================================================
 * Correctness tests (differential against scalar reference)
 * ============================================================ */
static void test_load_store(void) {
    uint8_t  u8a[16],  u8o[16];
    uint16_t u16a[8],  u16o[8];
    int32_t  i32a[4],  i32o[4];
    float    f32a[4],  f32o[4];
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
    uint16_t u16a[8], u16b[8], u16s[8], u16r[8];
    int32_t  i32a[4], i32b[4], i32s[4], i32r[4];
    float    f32a[4], f32b[4], f32s[4], f32r[4];
    int i;

    for (i = 0; i < 16; i++) { u8a[i] = rnd_u8();  u8b[i] = rnd_u8();  }
    for (i = 0; i < 8;  i++) { u16a[i]= rnd_u16(); u16b[i]= rnd_u16(); }
    for (i = 0; i < 4;  i++) { i32a[i]= rnd_i32(); i32b[i]= rnd_i32(); }
    for (i = 0; i < 4;  i++) { f32a[i]= rnd_f32(); f32b[i]= rnd_f32(); }

    simd_store_u8 (u8s,  simd_add_u8 (simd_load_u8 (u8a),  simd_load_u8 (u8b)));
    ref_add_u8 (u8a,  u8b,  u8r);  CHECK_MEM(u8s,  u8r,  16, "add_u8");

    simd_store_u16(u16s, simd_add_u16(simd_load_u16(u16a), simd_load_u16(u16b)));
    ref_add_u16(u16a, u16b, u16r); CHECK_MEM(u16s, u16r, 16, "add_u16");

    simd_store_i32(i32s, simd_add_i32(simd_load_i32(i32a), simd_load_i32(i32b)));
    ref_add_i32(i32a, i32b, i32r); CHECK_MEM(i32s, i32r, 16, "add_i32");

    simd_store_f32(f32s, simd_add_f32(simd_load_f32(f32a), simd_load_f32(f32b)));
    ref_add_f32(f32a, f32b, f32r); CHECK_MEM(f32s, f32r, 16, "add_f32");
}

static void test_mul(void) {
    uint16_t u16a[8], u16b[8], u16s[8], u16r[8];
    int32_t  i32a[4], i32b[4], i32s[4], i32r[4];
    float    f32a[4], f32b[4], f32s[4], f32r[4];
    int i;

    for (i = 0; i < 8;  i++) { u16a[i]= rnd_u16(); u16b[i]= rnd_u16(); }
    for (i = 0; i < 4;  i++) { i32a[i]= rnd_i32(); i32b[i]= rnd_i32(); }
    for (i = 0; i < 4;  i++) { f32a[i]= rnd_f32(); f32b[i]= rnd_f32(); }

    simd_store_u16(u16s, simd_mul_u16(simd_load_u16(u16a), simd_load_u16(u16b)));
    ref_mul_u16(u16a, u16b, u16r); CHECK_MEM(u16s, u16r, 16, "mul_u16");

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

    for (i = 0; i < 4; i++) { i32a[i] = rnd_i32(); i32b[i] = (i & 1) ? i32a[i] : rnd_i32(); }

    simd_store_i32(i32m, simd_cmp_eq_i32(simd_load_i32(i32a), simd_load_i32(i32b)));
    for (i = 0; i < 4; i++) {
        int32_t expect = (i32a[i] == i32b[i]) ? -1 : 0;
        CHECK(i32m[i] == expect, "cmp_eq_i32 mask value");
    }

    simd_store_i32(i32s, simd_select_i32(
        simd_load_i32(i32m), simd_load_i32(yes), simd_load_i32(no)));
    for (i = 0; i < 4; i++) i32r[i] = (i32a[i] == i32b[i]) ? yes[i] : no[i];
    CHECK_MEM(i32s, i32r, 16, "select_i32");
}

static void test_shuffle(void) {
    uint8_t a[16], mask[16], out[16], expect[16];
    int i;

    for (i = 0; i < 16; i++) a[i] = (uint8_t)(i * 3 + 1);

    for (i = 0; i < 16; i++) mask[i] = (uint8_t)i;
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    CHECK_MEM(out, a, 16, "shuffle identity");

    for (i = 0; i < 16; i++) mask[i] = (uint8_t)(15 - i);
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    for (i = 0; i < 16; i++) expect[i] = a[15 - i];
    CHECK_MEM(out, expect, 16, "shuffle reverse");

    for (i = 0; i < 16; i++) mask[i] = (uint8_t)(0x80 | i);
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    memset(expect, 0, 16);
    CHECK_MEM(out, expect, 16, "shuffle zero high-bit");

    for (i = 0; i < 16; i++) mask[i] = 7;
    simd_store_u8(out, simd_shuffle_u8(simd_load_u8(a), simd_load_u8(mask)));
    for (i = 0; i < 16; i++) expect[i] = a[7];
    CHECK_MEM(out, expect, 16, "shuffle broadcast");
}

static void test_movemask(void) {
    uint8_t v[16];
    int i;

    memset(v, 0, 16);
    CHECK(simd_movemask_u8(simd_load_u8(v)) == 0, "movemask all zero");

    memset(v, 0xFF, 16);
    CHECK(simd_movemask_u8(simd_load_u8(v)) == 0xFFFFu, "movemask all ones");

    memset(v, 0, 16); v[0] = 0x80;
    CHECK(simd_movemask_u8(simd_load_u8(v)) == 0x0001u, "movemask bit0");

    memset(v, 0, 16); v[15] = 0x80;
    CHECK(simd_movemask_u8(simd_load_u8(v)) == 0x8000u, "movemask bit15");

    for (i = 0; i < 16; i++) v[i] = rnd_u8();
    CHECK(simd_movemask_u8(simd_load_u8(v)) == ref_movemask_u8(v), "movemask random");
}

/* ============================================================
 * Benchmark infrastructure
 *
 * Each benchmark runs `iters` iterations over a working set of
 * `n_vec` vectors.  The output of each iteration feeds the next
 * iteration's input (accumulator chain) so the compiler cannot
 * elide the loop body.  The accumulator is printed at the end to
 * further prevent dead-code elimination.
 * ============================================================ */

typedef struct {
    const char *name;
    double ns_per_vec;
    double ns_per_elem;
} bench_result;

#define BENCH_ITERS  200000ULL   /* 2e5 iters * 64 vecs = 1.28e7 vector ops */
#define BENCH_NVEC   64          /* working set: 64 * 16 = 1 KiB, fits L1 */

static volatile uint32_t g_sink;  /* consumed at the end to defeat DCE */

static bench_result make_result(const char *name, double ns, double vecs, double elems) {
    bench_result r;
    r.name = name;
    r.ns_per_vec  = ns / vecs;
    r.ns_per_elem = ns / elems;
    return r;
}

/* Benchmark: integer add (u8) */
static bench_result bench_add_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    simd_v8u_16 acc;
    int i, it;
    double t0, t1, ns;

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
    simd_store_u8(a[0], acc);
    g_sink = a[0][0];

    ns = t1 - t0;
    return make_result("add_u8", ns,
                       (double)BENCH_ITERS * BENCH_NVEC * 2.0,
                       (double)BENCH_ITERS * BENCH_NVEC * 2.0 * 16.0);
}

/* Benchmark: integer multiply (u16) */
static bench_result bench_mul_u16(void) {
    uint16_t a[BENCH_NVEC][8], b[BENCH_NVEC][8];
    simd_v16u_8 acc;
    int i, it;
    double t0, t1, ns;

    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 8; j++) { a[i][j] = rnd_u16(); b[i][j] = rnd_u16(); }
    }
    acc = simd_load_u16(a[0]);

    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_u16(acc, simd_mul_u16(simd_load_u16(a[i]), simd_load_u16(b[i])));
        }
    }
    t1 = now_ns();
    simd_store_u16(a[0], acc);
    g_sink = a[0][0];

    ns = t1 - t0;
    return make_result("mul_u16", ns,
                       (double)BENCH_ITERS * BENCH_NVEC,
                       (double)BENCH_ITERS * BENCH_NVEC * 8.0);
}

/* Benchmark: float add */
static bench_result bench_add_f32(void) {
    float a[BENCH_NVEC][4], b[BENCH_NVEC][4];
    simd_v32f_4 acc;
    int i, it;
    double t0, t1, ns;

    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 4; j++) { a[i][j] = rnd_f32(); b[i][j] = rnd_f32(); }
    }
    acc = simd_load_f32(a[0]);

    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_f32(acc, simd_load_f32(b[i]));
        }
    }
    t1 = now_ns();
    simd_store_f32(a[0], acc);
    g_sink = (uint32_t)a[0][0];

    ns = t1 - t0;
    return make_result("add_f32", ns,
                       (double)BENCH_ITERS * BENCH_NVEC,
                       (double)BENCH_ITERS * BENCH_NVEC * 4.0);
}

/* Benchmark: byte shuffle */
static bench_result bench_shuffle_u8(void) {
    uint8_t a[BENCH_NVEC][16], m[BENCH_NVEC][16];
    simd_v8u_16 acc;
    int i, it;
    double t0, t1, ns;

    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); m[i][j] = rnd_u8(); }
    }
    acc = simd_load_u8(a[0]);

    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_shuffle_u8(acc, simd_load_u8(m[i]));
        }
    }
    t1 = now_ns();
    simd_store_u8(a[0], acc);
    g_sink = a[0][0];

    ns = t1 - t0;
    return make_result("shuffle_u8", ns,
                       (double)BENCH_ITERS * BENCH_NVEC,
                       (double)BENCH_ITERS * BENCH_NVEC * 16.0);
}

/* Benchmark: movemask */
static bench_result bench_movemask_u8(void) {
    uint8_t a[BENCH_NVEC][16];
    simd_v8u_16 acc;
    uint32_t sum = 0;
    int i, it;
    double t0, t1, ns;

    for (i = 0; i < BENCH_NVEC; i++) {
        int j; for (j = 0; j < 16; j++) a[i][j] = rnd_u8();
    }
    acc = simd_load_u8(a[0]);

    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            acc = simd_add_u8(acc, simd_load_u8(a[i]));
            sum += simd_movemask_u8(acc);
        }
    }
    t1 = now_ns();
    g_sink = sum;

    ns = t1 - t0;
    return make_result("movemask_u8", ns,
                       (double)BENCH_ITERS * BENCH_NVEC,
                       (double)BENCH_ITERS * BENCH_NVEC * 16.0);
}

/* ============================================================
 * Scalar baselines for comparison
 * ============================================================ */
static bench_result bench_scalar_add_u8(void) {
    uint8_t a[BENCH_NVEC][16], b[BENCH_NVEC][16];
    uint8_t acc[16];
    int i, j, it;
    double t0, t1, ns;

    for (i = 0; i < BENCH_NVEC; i++)
        for (j = 0; j < 16; j++) { a[i][j] = rnd_u8(); b[i][j] = rnd_u8(); }
    memcpy(acc, a[0], 16);

    t0 = now_ns();
    for (it = 0; it < BENCH_ITERS; it++) {
        for (i = 0; i < BENCH_NVEC; i++) {
            for (j = 0; j < 16; j++) {
                acc[j] = (uint8_t)(acc[j] + b[i][j]);
                acc[j] = (uint8_t)(acc[j] + a[i][j]);
            }
        }
    }
    t1 = now_ns();
    g_sink = acc[0];

    ns = t1 - t0;
    return make_result("scalar_add_u8", ns,
                       (double)BENCH_ITERS * BENCH_NVEC * 2.0,
                       (double)BENCH_ITERS * BENCH_NVEC * 2.0 * 16.0);
}

/* ============================================================
 * Benchmark runner: median of 5 runs
 * ============================================================ */
static bench_result run_bench(bench_result (*fn)(void)) {
    bench_result samples[5];
    int i, j;
    for (i = 0; i < 5; i++) samples[i] = fn();
    /* insertion sort by ns_per_vec */
    for (i = 1; i < 5; i++) {
        bench_result key = samples[i];
        j = i - 1;
        while (j >= 0 && samples[j].ns_per_vec > key.ns_per_vec) {
            samples[j + 1] = samples[j];
            j--;
        }
        samples[j + 1] = key;
    }
    return samples[2];  /* median */
}

/* ============================================================
 * Main
 * ============================================================ */
int main(void) {
    int i;
    bench_result results[5];
    bench_result scalar;

    printf("ccsimd.h correctness tests\n");
    printf("--------------------------\n");

    test_load_store();
    test_add();
    test_mul();
    test_cmp_select();
    test_shuffle();
    test_movemask();

    if (g_fail == 0) printf("Correctness: ALL TESTS PASSED\n\n");
    else             printf("Correctness: %d TEST(S) FAILED\n\n", g_fail);

    printf("ccsimd.h micro-benchmarks\n");
    printf("-------------------------\n");
    printf("Note: no CPU pinning, no frequency scaling control.  Numbers are\n");
    printf("order-of-magnitude indicators, not cycle-accurate measurements.\n\n");

    results[0] = run_bench(bench_add_u8);
    results[1] = run_bench(bench_mul_u16);
    results[2] = run_bench(bench_add_f32);
    results[3] = run_bench(bench_shuffle_u8);
    results[4] = run_bench(bench_movemask_u8);
    scalar     = run_bench(bench_scalar_add_u8);

    printf("%-16s %14s %14s\n", "operation", "ns/vector", "ns/element");
    printf("%-16s %14s %14s\n", "---------", "---------", "----------");
    for (i = 0; i < 5; i++) {
        printf("%-16s %14.3f %14.3f\n",
               results[i].name, results[i].ns_per_vec, results[i].ns_per_elem);
    }
    printf("%-16s %14.3f %14.3f  (reference)\n",
           scalar.name, scalar.ns_per_vec, scalar.ns_per_elem);

    if (scalar.ns_per_vec > 0.0 && results[0].ns_per_vec > 0.0) {
        printf("\nadd_u8 speedup over scalar: %.2fx\n",
               scalar.ns_per_vec / results[0].ns_per_vec);
    }

    printf("\n(sink=%u)\n", (unsigned)g_sink);
    return g_fail == 0 ? 0 : 1;
}