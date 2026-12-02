// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
//
// Below sm_90 neither cvt form exists, so the decodes run in software (BASALT_NARROW_SOFTWARE): the code's value
// is formed in f32, where every E2M1 and E4M3 value is exact, and rounded once to bf16, which holds it exactly.
// The values formed are the ones the byte_perm lookup table encodes (the pattern in
// src/models/deepseek41/dspark_kernels.cu), evaluated arithmetically instead of by table.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define BASALT_NARROW_SOFTWARE 1
#else
#define BASALT_NARROW_SOFTWARE 0
#endif

namespace basalt::kernels {

#if BASALT_NARROW_SOFTWARE
/// one E2M1 nibble as f32 (exact): sign, two exponent bits (bias 1), one mantissa bit
__device__ __forceinline__ float e2m1_f32(unsigned n) {
    const unsigned e = (n >> 1) & 3u, m = n & 1u;
    const float mag = e == 0u ? (float) m * 0.5f : ldexpf(2.0f + (float) m, (int) e - 2);
    return (n & 8u) ? -mag : mag;
}

/// one E4M3 byte as f32 (exact): sign, four exponent bits (bias 7), three mantissa bits; the
/// e = 15, m = 7 code is NaN, as the cvt yields (E4M3 has no infinities)
__device__ __forceinline__ float e4m3_f32(unsigned b) {
    const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 0xfu, m = b & 7u;
    if (e == 0xfu && m == 7u) return __int_as_float(0x7fc00000u | (s << 31));
    const float mag = e == 0u ? ldexpf((float) m, -9) : ldexpf(8.0f + (float) m, (int) e - 10);
    return s ? -mag : mag;
}

/// two f32 values as bf16x2 (lo the lower half); both decoders' values are exact in bf16
__device__ __forceinline__ unsigned bf16x2_pack(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}
#endif

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
#if BASALT_NARROW_SOFTWARE
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (w >> (8 * i)) & 0xffu;
        h[i] = bf16x2_pack(e2m1_f32(byte & 0xfu), e2m1_f32(byte >> 4));
    }
#else
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
#endif
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_NARROW_SOFTWARE
    return bf16x2_pack(e4m3_f32(x & 0xffu), e4m3_f32((x >> 8) & 0xffu));
#elif BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_NARROW_SOFTWARE
    const __nv_bfloat162 scv = *reinterpret_cast<const __nv_bfloat162*>(&sc);
    const float s0 = __bfloat162float(scv.x), s1 = __bfloat162float(scv.y);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (w >> (8 * i)) & 0xffu;
        h[i] = bf16x2_pack(e2m1_f32(byte & 0xfu) * s0, e2m1_f32(byte >> 4) * s1);
    }
#elif BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#endif
}

}  // namespace basalt::kernels
