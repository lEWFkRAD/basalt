// src/prefill/stubs/fp4_stub.cpp - the NVFP4 block-scaled prompt paths (prefill_fp4: moe_fp4 and
// fp4_dense), gated off below sm_90 (the Ampere/Ada port's milestone 2): their MMA form
// (kind::nvf4 block scale) does not exist on sm_86/sm_89. Every entry point fails loudly rather than
// silently miscomputing a prompt.
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <stdexcept>

namespace {
[[noreturn]] void gated() {
    throw std::runtime_error(
        "basalt: the NVFP4 block-scaled prompt path (prefill_fp4) is not built for this architecture "
        "(Ampere/Ada port, milestone 2)");
}
}  // namespace

namespace basalt::prefill::fp4 {

size_t a4_bytes(int64_t, int64_t, int) { gated(); }
size_t scale_count(int64_t, int) { gated(); }
void plan(const int32_t*, int, int32_t*, void*) { gated(); }
void rebase(const int32_t*, int, int32_t*, void*) { gated(); }
void quantize(const float*, const int32_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t,
              int64_t, int64_t, void*, bool) {
    gated();
}
void quantize_f16(const uint16_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t,
                  int64_t, void*) {
    gated();
}
void plan_blocks(const int32_t*, int, int32_t*, int32_t*, void*) { gated(); }
size_t token_bytes(int64_t, int64_t) { gated(); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { gated(); }
void run(const Product&, void*) { gated(); }
void gather_tails(const Product&, size_t, float*, void*) { gated(); }
void run_experts(const Group&, int, int, void*) { gated(); }
int run_length(const Group&, int, int64_t) { gated(); }
int run_group(const Group&, int64_t, void*) { gated(); }
void cut_pieces(const int32_t*, int, int64_t, Pieces&) { gated(); }

}  // namespace basalt::prefill::fp4

namespace basalt::prefill::fp4_dense {

size_t act_bytes(int64_t, int64_t) { gated(); }
void quantize(const float*, int64_t, int64_t, int64_t, void*, float*, void*) { gated(); }
void quantize_amax(const uint16_t*, const float*, int64_t, int64_t, int64_t, void*, float*, void*) { gated(); }
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, float*, void*) {
    gated();
}
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, float*, uint16_t*,
                       void*) {
    gated();
}
void product(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t,
             bool, void*) {
    gated();
}
void product_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*,
                  int64_t, void*) {
    gated();
}
void product_add_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t,
                      uint16_t*, int64_t, void*) {
    gated();
}
void swiglu(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*,
            int64_t, uint16_t*, int64_t, void*, float*) {
    gated();
}

}  // namespace basalt::prefill::fp4_dense
