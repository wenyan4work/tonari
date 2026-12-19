// Peak throughput probes: warp-level MMA variants and FP32 FMA on this GPU.
#include <cstdint>
#include <cstdio>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e != cudaSuccess) {                                                                    \
            std::printf("%s\n", cudaGetErrorString(e));                                            \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

constexpr int iterations = 1 << 14;

__global__ void s8(int* out, uint32_t seed) {
    uint32_t a0 = seed ^ threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11,
             b1 = a0 * 13;
    int d[4][4] = {};
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, "
                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d[j][0]), "+r"(d[j][1]), "+r"(d[j][2]), "+r"(d[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    int s = 0;
    for (auto& r : d)
        for (int v : r)
            s += v;
    if (s == 12345)
        out[0] = s;
}

__global__ void f16f32(float* out, uint32_t seed) {
    uint32_t a0 = 0x3c003c00 ^ (seed & threadIdx.x), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0;
    float d[4][4] = {};
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float s = 0;
    for (auto& r : d)
        for (float v : r)
            s += v;
    if (s == 12345)
        out[0] = s;
}

__global__ void e4m3(float* out, uint32_t seed) {
    uint32_t a0 = 0x38383838 ^ (seed & threadIdx.x), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0;
    float d[4][4] = {};
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, "
                         "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    float s = 0;
    for (auto& r : d)
        for (float v : r)
            s += v;
    if (s == 12345)
        out[0] = s;
}

__global__ void ffma(float* out, float seed) {
    float x[8];
    for (int j = 0; j < 8; ++j)
        x[j] = seed + threadIdx.x + j;
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int k = 0; k < 16; ++k)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                x[j] = fmaf(x[j], 0.999f, 0.001f);
    }
    float s = 0;
    for (float v : x)
        s += v;
    if (s == 12345)
        out[0] = s;
}

int main() {
    int sms = 0, clock = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, 0);
    float* out;
    CHECK(cudaMalloc(&out, 16));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int blocks = sms * 8, threads = 256;
    const double warps = double(blocks) * threads / 32;
    auto time = [&](auto launch) {
        launch();
        cudaDeviceSynchronize();
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        return ms * 1e-3;
    };
    const double mmas = warps * iterations * 4;
    double t = time([&] { s8<<<blocks, threads>>>((int*)out, 1); });
    std::printf("{\"sms\": %d, \"clock_mhz\": %d,\n", sms, clock / 1000);
    std::printf(" \"s8_m16n8k32\": {\"tops\": %.1f, \"tile_pairs_per_s\": %.3e},\n",
                mmas * 16 * 8 * 32 * 2 / t * 1e-12, mmas * 128 / t);
    t = time([&] { f16f32<<<blocks, threads>>>(out, 1); });
    std::printf(" \"f16_f32acc_m16n8k16\": {\"tflops\": %.1f, \"tile_pairs_per_s\": %.3e},\n",
                mmas * 16 * 8 * 16 * 2 / t * 1e-12, mmas * 128 / t);
    t = time([&] { e4m3<<<blocks, threads>>>(out, 1); });
    std::printf(" \"e4m3_f32acc_m16n8k32\": {\"tflops\": %.1f, \"tile_pairs_per_s\": %.3e},\n",
                mmas * 16 * 8 * 32 * 2 / t * 1e-12, mmas * 128 / t);
    t = time([&] { ffma<<<blocks, threads>>>(out, 1.0f); });
    const double fmas = double(blocks) * threads * iterations * 16 * 8;
    std::printf(" \"fp32_fma\": {\"tflops\": %.1f, \"lane_ops_per_s\": %.3e}}\n",
                fmas * 2 / t * 1e-12, fmas / t);
}
