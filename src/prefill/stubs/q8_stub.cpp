// src/prefill/stubs/q8_stub.cpp - the Q8_0 prompt GEMM (prefill_q8), gated off below sm_90 (the
// Ampere/Ada port's milestone 2): q8_gemm.cu stages its tiles with TMA (cp.async.bulk.tensor) and
// mbarrier, which do not exist on sm_86/sm_89. Every entry point fails loudly rather than silently
// miscomputing a prompt.
#include "basalt/prefill/q8_gemm.hpp"

#include <stdexcept>

namespace basalt::prefill::q8 {
namespace {
[[noreturn]] void gated() {
    throw std::runtime_error(
        "basalt: the Q8 prompt GEMM (prefill_q8, TMA) is not built for this architecture (Ampere/Ada "
        "port, milestone 2)");
}
}  // namespace

size_t act_bytes(int64_t, int64_t) { gated(); }
float* act_scales(void*, int64_t, int64_t) { gated(); }
size_t scale_plane_bytes(int64_t, int64_t) { gated(); }
void transpose_scales(const uint16_t*, int64_t, int64_t, uint16_t*, void*) { gated(); }
void quantize(const float*, int64_t, int64_t, int64_t, void*, void*) { gated(); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*) { gated(); }
void gemm(const int8_t*, const uint16_t*, int64_t, int64_t, const void*, int64_t, float*, int64_t, Epilogue,
          void*) {
    gated();
}

}  // namespace basalt::prefill::q8
