// src/prefill/stubs/mmq_stub.cpp - the MMQ prompt path, gated off on the sm_86 lane (the Ampere/Ada
// port's milestone 2): the ggml MMQ sources admit compute capability 8.9 and 12.x only
// (mmq_common.cuh). built() reports the path unbuilt, the header's designed off state, and every other
// entry point fails loudly rather than silently miscomputing a prompt.
#include "basalt/prefill/moe_mmq.hpp"

#include <stdexcept>

namespace basalt::prefill::mmq {
namespace {
[[noreturn]] void gated() {
    throw std::runtime_error("basalt: the MMQ prompt path is not built for sm_86 (Ampere/Ada port, milestone 2)");
}
}  // namespace

bool built() { return false; }
bool supported(int) { return false; }
bool fits(int, int64_t) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { gated(); }
size_t read_past_bytes(int, int64_t) { gated(); }
size_t gu_slot_bytes(int, int, int64_t, int64_t) { gated(); }
size_t q8_bytes(int64_t, int64_t) { gated(); }
int64_t q8_blocks(int64_t) { gated(); }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) { gated(); }
void gather_q8(const void*, int64_t, const int32_t*, void*, int64_t, int64_t, void*) { gated(); }
void load(int, int64_t) { gated(); }

Context::Context() = default;
Context::~Context() = default;
void Context::run(const Product&, void*) { gated(); }

void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*, const void*,
                   void*, size_t) {
    gated();
}
bool gather_native_group(const GatherGroup&, size_t, size_t, size_t, size_t, void*, size_t, void*, size_t,
                         void*, size_t, void*, size_t) {
    gated();
}
void gather_q2(const uint8_t*, void*, void*, void*) { gated(); }
void swiglu(const float*, float*, int64_t, int64_t, bool, void*, const float*, const int32_t*, int,
            const SwigluForm&) {
    gated();
}
void iota(int32_t*, int64_t, void*) { gated(); }

}  // namespace basalt::prefill::mmq
