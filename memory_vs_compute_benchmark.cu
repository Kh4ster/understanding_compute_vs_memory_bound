#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <iostream>

namespace {

constexpr int kBlockSize = 256;

inline void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s: %s\n", msg, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

template <int K>
__global__ void saxpy_fma_kernel(const float* __restrict__ x,
                                 const float* __restrict__ y,
                                 float* __restrict__ z,
                                 float a, float b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float xi = x[i];
    float yi = y[i];

    float r = xi + yi;

    #pragma unroll
    for (int k = 0; k < K; ++k) {
        r = a * r + b;
    }

    z[i] = r;
}

template <int K>
float run_kernel(const float* d_x, const float* d_y, float* d_z,
                 float a, float b, int N, int iters, bool warmup) {
    dim3 block(kBlockSize);
    dim3 grid((N + block.x - 1) / block.x);

    cudaEvent_t start{};
    cudaEvent_t stop{};
    check_cuda(cudaEventCreate(&start), "event create start");
    check_cuda(cudaEventCreate(&stop), "event create stop");

    if (warmup) {
        saxpy_fma_kernel<K><<<grid, block>>>(d_x, d_y, d_z, a, b, N);
        check_cuda(cudaGetLastError(), "warm-up launch");
        check_cuda(cudaDeviceSynchronize(), "warm-up sync");
    }

    check_cuda(cudaEventRecord(start), "event record start");
    for (int i = 0; i < iters; ++i) {
        saxpy_fma_kernel<K><<<grid, block>>>(d_x, d_y, d_z, a, b, N);
    }
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaEventRecord(stop), "event record stop");
    check_cuda(cudaEventSynchronize(stop), "event sync stop");

    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, start, stop), "event elapsed");

    check_cuda(cudaEventDestroy(start), "event destroy start");
    check_cuda(cudaEventDestroy(stop), "event destroy stop");

    return ms / static_cast<float>(iters);
}

void print_header() {
    std::printf("%-14s %6s %10s %12s %12s %12s\n",
                "Kernel", "K", "Time(ms)", "GB/s", "TFLOP/s", "F/B");
    std::printf("%-14s %6s %10s %12s %12s %12s\n",
                "--------------", "------", "----------", "----------", "----------", "----------");
}

void print_metrics(const char* name, int K, float ms, int N) {
    const double bytes = static_cast<double>(N) * 3.0 * sizeof(float);
    const double flops = static_cast<double>(N) * (2.0 * K + 2.0);
    const double sec = ms * 1e-3;

    const double bandwidth_gbs = (bytes / sec) / 1e9;
    const double tflops = (flops / sec) / 1e12;
    const double intensity = flops / bytes;

    std::printf("%-14s %6d %10.3f %12.2f %12.2f %12.2f\n",
                name, K, ms, bandwidth_gbs, tflops, intensity);
}

int sm_to_cores(int major, int minor) {
    const int sm = major * 10 + minor;
    switch (sm) {
        case 50: return 128;
        case 52: return 128;
        case 53: return 128;
        case 60: return 64;
        case 61: return 128;
        case 62: return 128;
        case 70: return 64;
        case 72: return 64;
        case 75: return 64;
        case 80: return 64;
        case 86: return 128;
        case 87: return 128;
        case 89: return 128;
        case 90: return 128;
        default: return 128;
    }
}

void print_peak_metrics() {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");

    const double mem_clock_hz = static_cast<double>(prop.memoryClockRate) * 1000.0;
    const double mem_bus_bytes = static_cast<double>(prop.memoryBusWidth) / 8.0;
    const double peak_bw_bytes = 2.0 * mem_clock_hz * mem_bus_bytes;
    const double peak_bw_gbs = peak_bw_bytes / 1e9;

    const int cores_per_sm = sm_to_cores(prop.major, prop.minor);
    const double core_clock_hz = static_cast<double>(prop.clockRate) * 1000.0;
    const double peak_fp32_flops =
        static_cast<double>(prop.multiProcessorCount) * cores_per_sm * 2.0 * core_clock_hz;
    const double peak_fp32_tflops = peak_fp32_flops / 1e12;

    std::printf("GPU: %s\n", prop.name);
    std::printf("GPU Peak: %.2f GB/s memory bandwidth, %.2f TFLOP/s FP32\n",
                peak_bw_gbs, peak_fp32_tflops);
}

}  // namespace

int main(int argc, char** argv) {
    const int N = 1 << 24;
    int iters = 100;
    const float a = 1.0001f;
    const float b = 0.9997f;

    bool run_once = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--once") == 0 || std::strcmp(argv[i], "--ncu") == 0) {
            run_once = true;
            std::cout << "Running once" << std::endl;
        }
    }
    if (run_once) {
        iters = 1;
    }

    print_peak_metrics();

    std::vector<float> h_x(N, 1.0f);
    std::vector<float> h_y(N, 2.0f);

    float* d_x = nullptr;
    float* d_y = nullptr;
    float* d_z = nullptr;
    check_cuda(cudaMalloc(&d_x, N * sizeof(float)), "cudaMalloc d_x");
    check_cuda(cudaMalloc(&d_y, N * sizeof(float)), "cudaMalloc d_y");
    check_cuda(cudaMalloc(&d_z, N * sizeof(float)), "cudaMalloc d_z");

    check_cuda(cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy x");
    check_cuda(cudaMemcpy(d_y, h_y.data(), N * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy y");

    // K choices tuned for RTX 4070 to span memory -> mixed -> compute bound.
    const int K_mem = 4;
    const int K_mid = 512;
    const int K_comp = 2048;

    const bool warmup = !run_once;
    float ms_mem = run_kernel<K_mem>(d_x, d_y, d_z, a, b, N, iters, warmup);
    float ms_mid = run_kernel<K_mid>(d_x, d_y, d_z, a, b, N, iters, warmup);
    float ms_comp = run_kernel<K_comp>(d_x, d_y, d_z, a, b, N, iters, warmup);

    std::printf("\n");
    print_header();
    print_metrics("Memory-bound", K_mem, ms_mem, N);
    print_metrics("Middle", K_mid, ms_mid, N);
    print_metrics("Compute-bound", K_comp, ms_comp, N);

    check_cuda(cudaFree(d_x), "cudaFree d_x");
    check_cuda(cudaFree(d_y), "cudaFree d_y");
    check_cuda(cudaFree(d_z), "cudaFree d_z");

    return 0;
}