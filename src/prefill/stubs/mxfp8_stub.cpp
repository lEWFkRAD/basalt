// src/prefill/stubs/mxfp8_stub.cpp - the MXFP8 block-scaled prompt path (prefill_mxfp8), gated off
// below sm_90 (the Ampere/Ada port's milestone 2): its MMA form (kind::mxf8f6f4 block scale) does not
// exist on sm_86/sm_89. Every entry point fails loudly rather than silently miscomputing a prompt.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <stdexcept>

namespace basalt::prefill::mxfp8 {
namespace {
[[noreturn]] void gated() {
    throw std::runtime_error(
        "basalt: the MXFP8 block-scaled prompt path (prefill_mxfp8) is not built for this architecture "
        "(Ampere/Ada port, milestone 2)");
}
}  // namespace

size_t act_bytes(int64_t, int64_t) { gated(); }
void plan_blocks(const int32_t*, int, int32_t*, void*) { gated(); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, void*) { gated(); }
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) { gated(); }
void run(const Product&, void*) { gated(); }

}  // namespace basalt::prefill::mxfp8
