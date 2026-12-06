# simd wrapper base x86 and arm

  simd wrapper by c/c++ single-header.

## Build and test

 supported: 

 *   x86:    gcc -O2 -msse4.2 test.c -o test
 *   ARM:    clang -O2 test.c -o test            (NEON is baseline on ARM64)
 *   scalar: gcc -O2 -DCCSIMD_FORCE_SCALAR test.c -o test