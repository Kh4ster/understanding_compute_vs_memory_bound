#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <chrono>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace {

constexpr int kBlockSize = 256;

// ============================================================================
// CPU configuration for Intel Core i9-13900HX with DDR5-5600
// Adjust these values for your specific system.
// See README.md for how to compute these for your CPU.
// ============================================================================
constexpr const char* kCpuName = "Intel Core i9-13900HX";
constexpr const char* kRamConfig = "DDR5-5600 dual-channel";
// Peak memory bandwidth: 2 channels * 5600 MT/s * 64 bits / 8 = 89.6 GB/s
constexpr double kCpuPeakBandwidthGBs = 89.6;
// Peak FP32: (8 P-cores * 16 FLOPs * 4.0 GHz) + (16 E-cores * 16 FLOPs * 3.0 GHz) = 1.28 TFLOP/s
constexpr double kCpuPeakFP32TFlops = 1.28;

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

void print_header(const char* title) {
    std::printf("%s\n", title);
    std::printf("%-14s %6s %12s %12s %12s %12s\n",
                "Kernel", "K", "Time(ms)", "GB/s", "TFLOP/s", "F/B");
    std::printf("%-14s %6s %12s %12s %12s %12s\n",
                "--------------", "------", "------------", "----------", "----------", "----------");
}

void print_metrics(const char* name, int K, float ms, int N) {
    const double bytes = static_cast<double>(N) * 3.0 * sizeof(float);
    const double flops = static_cast<double>(N) * (2.0 * K + 2.0);
    const double sec = ms * 1e-3;

    const double bandwidth_gbs = (bytes / sec) / 1e9;
    const double tflops = (flops / sec) / 1e12;
    const double intensity = flops / bytes;

    std::printf("%-14s %6d %12.6f %12.2f %12.2f %12.2f\n",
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

void print_cpu_info() {
#ifdef _OPENMP
    std::printf("CPU threads (OpenMP): %d\n", omp_get_max_threads());
#else
    std::printf("CPU threads (OpenMP): 1 (OpenMP disabled)\n");
#endif
#ifdef __AVX2__
    std::printf("CPU SIMD: AVX2 + FMA enabled\n");
#else
    std::printf("CPU SIMD: disabled (scalar fallback)\n");
#endif
}

void print_cpu_peak_estimates() {
    std::printf("CPU: %s\n", kCpuName);
    std::printf("RAM: %s\n", kRamConfig);
    std::printf("CPU Peak (theory): %.1f GB/s bandwidth, %.2f TFLOP/s FP32\n",
                kCpuPeakBandwidthGBs, kCpuPeakFP32TFlops);
}

template <int K>
float run_cpu(const float* x, const float* y, float* z,
              float a, float b, int N, int iters, bool warmup) {
#ifdef __AVX2__
    // Use AVX2 with multiple accumulators to hide FMA latency.
    // Process 8 x 8 = 64 floats per iteration for better memory bandwidth.
    // Use streaming stores (non-temporal) to bypass cache on writes.
    // Use prefetching to hide memory latency.
    constexpr int kSimdWidth = 8;
    constexpr int kUnroll = 8;  // Increased unroll for better bandwidth
    constexpr int kChunk = kSimdWidth * kUnroll;  // 64 floats = 256 bytes = 4 cache lines
    constexpr int kPrefetchDist = 16;  // Prefetch 16 chunks ahead
    const int N_aligned = (N / kChunk) * kChunk;

    const __m256 va = _mm256_set1_ps(a);
    const __m256 vb = _mm256_set1_ps(b);

    auto run_once = [&]() {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N_aligned; i += kChunk) {
            // Prefetch future data
            if (i + kPrefetchDist * kChunk < N_aligned) {
                _mm_prefetch(reinterpret_cast<const char*>(&x[i + kPrefetchDist * kChunk]), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(&y[i + kPrefetchDist * kChunk]), _MM_HINT_T0);
            }

            // Load and add
            __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 0 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 0 * kSimdWidth]));
            __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 1 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 1 * kSimdWidth]));
            __m256 r2 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 2 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 2 * kSimdWidth]));
            __m256 r3 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 3 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 3 * kSimdWidth]));
            __m256 r4 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 4 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 4 * kSimdWidth]));
            __m256 r5 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 5 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 5 * kSimdWidth]));
            __m256 r6 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 6 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 6 * kSimdWidth]));
            __m256 r7 = _mm256_add_ps(_mm256_loadu_ps(&x[i + 7 * kSimdWidth]),
                                      _mm256_loadu_ps(&y[i + 7 * kSimdWidth]));

            // FMA iterations
            for (int k = 0; k < K; ++k) {
                r0 = _mm256_fmadd_ps(va, r0, vb);
                r1 = _mm256_fmadd_ps(va, r1, vb);
                r2 = _mm256_fmadd_ps(va, r2, vb);
                r3 = _mm256_fmadd_ps(va, r3, vb);
                r4 = _mm256_fmadd_ps(va, r4, vb);
                r5 = _mm256_fmadd_ps(va, r5, vb);
                r6 = _mm256_fmadd_ps(va, r6, vb);
                r7 = _mm256_fmadd_ps(va, r7, vb);
            }

            // Streaming stores - bypass cache, write directly to memory
            // This avoids read-for-ownership traffic on the write side
            _mm256_stream_ps(&z[i + 0 * kSimdWidth], r0);
            _mm256_stream_ps(&z[i + 1 * kSimdWidth], r1);
            _mm256_stream_ps(&z[i + 2 * kSimdWidth], r2);
            _mm256_stream_ps(&z[i + 3 * kSimdWidth], r3);
            _mm256_stream_ps(&z[i + 4 * kSimdWidth], r4);
            _mm256_stream_ps(&z[i + 5 * kSimdWidth], r5);
            _mm256_stream_ps(&z[i + 6 * kSimdWidth], r6);
            _mm256_stream_ps(&z[i + 7 * kSimdWidth], r7);
        }

        // Memory fence to ensure streaming stores complete
        _mm_sfence();

        // Scalar remainder
        for (int i = N_aligned; i < N; ++i) {
            float r = x[i] + y[i];
            for (int k = 0; k < K; ++k) {
                r = a * r + b;
            }
            z[i] = r;
        }
    };
#else
    auto run_once = [&]() {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            float r = x[i] + y[i];
            for (int k = 0; k < K; ++k) {
                r = a * r + b;
            }
            z[i] = r;
        }
    };
#endif

    if (warmup) {
        run_once();
    }

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        run_once();
    }
    auto stop = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> elapsed = stop - start;

    return static_cast<float>(elapsed.count() / static_cast<double>(iters));
}

}  // namespace

int main(int argc, char** argv) {
    const int N = 1 << 24;
    int gpu_iters = 100;
    int cpu_iters = 10;
    const float a = 1.0001f;
    const float b = 0.9997f;

    bool run_once = false;
    bool bench_gpu = true;
    bool bench_cpu = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--once") == 0 || std::strcmp(argv[i], "--ncu") == 0) {
            run_once = true;
            std::cout << "Running once" << std::endl;
        } else if (std::strcmp(argv[i], "--cpu-only") == 0) {
            bench_gpu = false;
            bench_cpu = true;
        } else if (std::strcmp(argv[i], "--gpu-only") == 0) {
            bench_cpu = false;
            bench_gpu = true;
        } else if (std::strcmp(argv[i], "--cpu-iters") == 0 && i + 1 < argc) {
            cpu_iters = std::max(1, std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--gpu-iters") == 0 && i + 1 < argc) {
            gpu_iters = std::max(1, std::atoi(argv[++i]));
        }
    }
    if (run_once) {
        gpu_iters = 1;
        cpu_iters = 1;
    }

    // Allocate aligned memory for optimal SIMD and streaming store performance
    // 64-byte alignment ensures cache line alignment for all modern CPUs
    float* h_x = static_cast<float*>(std::aligned_alloc(64, N * sizeof(float)));
    float* h_y = static_cast<float*>(std::aligned_alloc(64, N * sizeof(float)));
    float* h_z = static_cast<float*>(std::aligned_alloc(64, N * sizeof(float)));
    if (!h_x || !h_y || !h_z) {
        std::fprintf(stderr, "Failed to allocate aligned memory\n");
        return 1;
    }
    std::fill(h_x, h_x + N, 1.0f);
    std::fill(h_y, h_y + N, 2.0f);
    std::fill(h_z, h_z + N, 0.0f);

    // K choices tuned for RTX 4070 to span memory -> mixed -> compute bound.
    constexpr int K_mem = 4;
    constexpr int K_mid = 512;
    constexpr int K_comp = 2048;

    const bool warmup = !run_once;

    // Store timing results for final report
    float gpu_ms_mem = 0, gpu_ms_mid = 0, gpu_ms_comp = 0;
    float cpu_ms_mem = 0, cpu_ms_mid = 0, cpu_ms_comp = 0;
    double gpu_peak_bw = 0, gpu_peak_flops = 0;

    if (bench_gpu) {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, device);
        gpu_peak_bw = 2.0 * prop.memoryClockRate * 1000.0 * prop.memoryBusWidth / 8.0 / 1e9;
        gpu_peak_flops = prop.multiProcessorCount * sm_to_cores(prop.major, prop.minor) * 2.0 * prop.clockRate * 1000.0 / 1e12;

        print_peak_metrics();

        float* d_x = nullptr;
        float* d_y = nullptr;
        float* d_z = nullptr;
        check_cuda(cudaMalloc(&d_x, N * sizeof(float)), "cudaMalloc d_x");
        check_cuda(cudaMalloc(&d_y, N * sizeof(float)), "cudaMalloc d_y");
        check_cuda(cudaMalloc(&d_z, N * sizeof(float)), "cudaMalloc d_z");

        check_cuda(cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice),
                   "cudaMemcpy x");
        check_cuda(cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice),
                   "cudaMemcpy y");

        gpu_ms_mem = run_kernel<K_mem>(d_x, d_y, d_z, a, b, N, gpu_iters, warmup);
        gpu_ms_mid = run_kernel<K_mid>(d_x, d_y, d_z, a, b, N, gpu_iters, warmup);
        gpu_ms_comp = run_kernel<K_comp>(d_x, d_y, d_z, a, b, N, gpu_iters, warmup);

        std::printf("\n");
        print_header("GPU");
        print_metrics("Memory-bound", K_mem, gpu_ms_mem, N);
        print_metrics("Middle", K_mid, gpu_ms_mid, N);
        print_metrics("Compute-bound", K_comp, gpu_ms_comp, N);

        check_cuda(cudaFree(d_x), "cudaFree d_x");
        check_cuda(cudaFree(d_y), "cudaFree d_y");
        check_cuda(cudaFree(d_z), "cudaFree d_z");
    }

    if (bench_cpu) {
        print_cpu_info();
        print_cpu_peak_estimates();
        cpu_ms_mem = run_cpu<K_mem>(h_x, h_y, h_z, a, b, N, cpu_iters, warmup);
        cpu_ms_mid = run_cpu<K_mid>(h_x, h_y, h_z, a, b, N, cpu_iters, warmup);
        cpu_ms_comp = run_cpu<K_comp>(h_x, h_y, h_z, a, b, N, cpu_iters, warmup);

        std::printf("\n");
        print_header("CPU");
        print_metrics("Memory-bound", K_mem, cpu_ms_mem, N);
        print_metrics("Middle", K_mid, cpu_ms_mid, N);
        print_metrics("Compute-bound", K_comp, cpu_ms_comp, N);
    }

    // Print final comparison report
    if (bench_gpu && bench_cpu) {
        std::printf("\n");
        std::printf("================================================================================\n");
        std::printf("GPU vs CPU Speedup Report\n");
        std::printf("================================================================================\n");

        // Expected speedup from peak ratios
        double expected_bw_speedup = gpu_peak_bw / kCpuPeakBandwidthGBs;
        double expected_compute_speedup = gpu_peak_flops / kCpuPeakFP32TFlops;

        // Actual speedup from measured times
        double actual_mem_speedup = cpu_ms_mem / gpu_ms_mem;
        double actual_mid_speedup = cpu_ms_mid / gpu_ms_mid;
        double actual_comp_speedup = cpu_ms_comp / gpu_ms_comp;

        std::printf("\nTheoretical peak speedup (GPU_peak / CPU_peak):\n");
        std::printf("  Memory bandwidth: %.1fx (%.1f / %.1f GB/s)\n",
                    expected_bw_speedup, gpu_peak_bw, kCpuPeakBandwidthGBs);
        std::printf("  FP32 compute:     %.1fx (%.2f / %.2f TFLOP/s)\n",
                    expected_compute_speedup, gpu_peak_flops, kCpuPeakFP32TFlops);

        std::printf("\nMeasured speedup (CPU_time / GPU_time):\n");
        std::printf("  %-14s %6s %12s %12s\n", "Kernel", "K", "Theoretical", "Actual");
        std::printf("  %-14s %6s %12s %12s\n", "--------------", "------", "------------", "------------");

        // Memory-bound: expect bandwidth-limited speedup
        std::printf("  %-14s %6d %11.1fx %11.1fx\n",
                    "Memory-bound", K_mem, expected_bw_speedup, actual_mem_speedup);

        // Middle: mix of both
        double mid_expected = (expected_bw_speedup + expected_compute_speedup) / 2.0;
        std::printf("  %-14s %6d %11.1fx %11.1fx\n",
                    "Middle", K_mid, mid_expected, actual_mid_speedup);

        // Compute-bound: expect compute-limited speedup
        std::printf("  %-14s %6d %11.1fx %11.1fx\n",
                    "Compute-bound", K_comp, expected_compute_speedup, actual_comp_speedup);

        std::printf("\nNote: Actual > Theoretical when CPU doesn't reach its theoretical peak.\n");
        std::printf("      Actual < Theoretical when GPU doesn't reach its theoretical peak.\n");
        std::printf("\n");
    }

    std::free(h_x);
    std::free(h_y);
    std::free(h_z);

    return 0;
}