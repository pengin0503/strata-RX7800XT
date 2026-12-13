// Included in native_mmvq.cu inside strata::kernels, HIP only.
namespace mtp_q4_packed {
namespace {

// One Wave32 per draft token. Each lane takes the four half-blocks
// previously handled by the same lane in four waves. Preserve the ordinary
// 2048-wide single-column Q4_0 VDR=2 correction and reduction order.
__launch_bounds__(128, 4)
__global__ void native_q4_0_packed_mtp_kernel(const uint8_t* __restrict__ packed,
                                              const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int rows) {
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= rows) return;
    const int lane = int(threadIdx.x), b = lane / 2, iqs = 2 * (lane % 2);
    const uint8_t* base = packed + std::size_t(row) * row_bytes;
    const auto* q = reinterpret_cast<const uint4*>(base) + lane;
    const uint4 q01 = q[0], q23 = q[32];
    const uint32_t words[] = {q01.x, q01.y, q01.z, q01.w, q23.x, q23.y, q23.z, q23.w};
    const auto* scales = reinterpret_cast<const half*>(base + 1024) + 4 * b;
    x += std::size_t(blockIdx.y) * blocks + b;
    float acc = 0;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const auto& act = x[g * 16];
        const auto* u = reinterpret_cast<const int*>(act.qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t v = words[2 * g + i];
            sumi = mmvq_dp4a(v & 0x0f0f0f0f, u[i], sumi);
            sumi = mmvq_dp4a((v >> 4) & 0x0f0f0f0f, u[i + 4], sumi);
        }
        const float2 ds = __half22float2(act.ds);
        // In the reference each partial is rounded before going through LDS.
        // Explicit +0 matches tmp=0 in each reference wave and prevents
        // HIP fast contraction of the scale multiply into the next add.
        const float term = __builtin_fmaf(__half2float(scales[g]), sumi * ds.x - 4 * ds.y, 0.0f);
        acc += term;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[std::size_t(blockIdx.y) * rows + row] = acc;
}

}  // namespace

void project(const uint8_t* packed, const void* xq, float* y, int rows, int cols, void* stream) {
    validate_shape(width, cols, 32);
    if (rows <= 0 || cols > 65535) throw std::invalid_argument("invalid packed MTP head shape");
    if (!packed || reinterpret_cast<std::uintptr_t>(packed) % 16)
        throw std::invalid_argument("packed MTP weights must be 16-byte aligned");
    validate_pointer(xq);
    validate_pointer(y);
    validate_stream(stream);
    const dim3 grid((unsigned(rows) + 3u) / 4u, unsigned(cols));
    native_q4_0_packed_mtp_kernel<<<grid, dim3(32, 4), 0, static_cast<cudaStream_t>(stream)>>>(
        packed, static_cast<const Q81Block*>(xq), y, rows);
    launch_check();
}

}  // namespace mtp_q4_packed
