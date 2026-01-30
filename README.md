# Memory vs Compute Benchmark (CUDA)

## What the code does

`memory_vs_compute_benchmark.cu` benchmarks a simple SAXPY-like CUDA kernel with a
controllable amount of arithmetic work. It keeps memory traffic constant but
scales floating-point work by changing `K`, the number of fused multiply-add
iterations inside the kernel.

Kernel summary:
- Each thread loads `x[i]` and `y[i]`, computes `r = x[i] + y[i]`.
- It then runs `K` iterations of `r = a * r + b`.
- Finally, it stores `z[i] = r`.

The host code runs three kernel variants:
- `K = 4`     : low arithmetic work (memory-bound)
- `K = 512`   : medium work (near balance)
- `K = 2048`  : high work (compute-bound)

It measures average kernel time and prints throughput metrics:
bandwidth (GB/s), compute (TFLOP/s), and arithmetic intensity (F/B).

## Memory-bound vs compute-bound kernels

- **Memory-bound**: performance is limited by how fast data can be moved from
  DRAM. Adding more arithmetic does not reduce runtime because memory bandwidth
  is the bottleneck.
- **Compute-bound**: performance is limited by how many arithmetic operations
  the GPU can execute per second. Increasing memory bandwidth does not help if
  the arithmetic units are already saturated.

This benchmark keeps memory traffic fixed and increases arithmetic intensity,
so it crosses from memory-bound to compute-bound as `K` grows.

## Peak numbers and what they mean (example: mobile RTX 4070)

The code computes theoretical peaks using the device properties:

- **Peak memory bandwidth** (bytes/s):
  - `2 * memoryClockRate * (memoryBusWidth / 8)`
  - The factor `2` assumes double data rate (GDDR).
- **Peak FP32 throughput** (FLOP/s):
  - `SMs * cores_per_SM * 2 * coreClockRate`
  - The factor `2` assumes one FMA = 2 FLOPs per cycle per core.

**Example (typical mobile RTX 4070 values):**
- Memory: 16 Gbps GDDR6 on 128-bit bus
  - Peak bandwidth ≈ `16e9 * 128 / 8 = 256 GB/s`
- FP32: 4608 CUDA cores, ~2.17 GHz boost
  - Peak FP32 ≈ `4608 * 2 * 2.17e9 = 20.0 TFLOP/s`

These are *ideal* peaks. Real kernels are usually lower due to instruction mix,
occupancy limits, cache behavior, and kernel launch overhead.

## Memory traffic and arithmetic intensity per kernel

The kernel reads `x[i]`, `y[i]` and writes `z[i]`:
- **Memory traffic per element**: `3 * 4 B = 12 B`

The code counts FLOPs as:
- **FLOPs per element**: `2*K + 2`

For `N = 2^24 = 16,777,216` elements:
- **Total bytes**: `N * 12 B = 201,326,592 B` (~192 MiB)

Arithmetic intensity (F/B):
- `K = 4`   : `(2*4 + 2) / 12 = 0.83 F/B`
- `K = 512` : `(2*512 + 2) / 12 = 85.5 F/B`
- `K = 2048`: `(2*2048 + 2) / 12 = 341.5 F/B`

## Expected time from roofline limits (mobile RTX 4070 example)

Using peak bandwidth 256 GB/s and peak FP32 20 TFLOP/s:

- **Memory time lower bound**:
  - `bytes / bw = 201,326,592 / 256e9 = 0.000786 s = 0.786 ms`
- **Compute time lower bound**:
  - `flops / peak`

FLOPs and expected lower-bound times:
- `K = 4`:
  - FLOPs = `N * 10 = 0.168 GF`
  - Compute time = `0.168 / 20,000 = 0.0000084 ms`
  - **Expected bound**: **memory-bound**, ~0.786 ms
- `K = 512`:
  - FLOPs = `N * 1026 = 17.213 GF`
  - Compute time = `17.213 / 20,000 = 0.861 ms`
  - **Expected bound**: **near balance**, ~0.86 ms
- `K = 2048`:
  - FLOPs = `N * 4098 = 68.753 GF`
  - Compute time = `68.753 / 20,000 = 3.44 ms`
  - **Expected bound**: **compute-bound**, ~3.44 ms

The threshold intensity for this GPU is:
- `Peak FLOPs / Peak BW = 20 TF / 256 GB/s ≈ 78 F/B`

So:
- `K = 4` (0.83 F/B) is strongly memory-bound.
- `K = 512` (85.5 F/B) is near the boundary.
- `K = 2048` (341.5 F/B) is compute-bound.

## CPU comparison

The program also runs a CPU version of the same kernel so you can compare
CPU vs GPU behavior. It reports the same metrics (GB/s, TFLOP/s, F/B).

The CPU code uses AVX2 SIMD with multiple accumulators to hide FMA latency.

### How to compute CPU peak throughput (general)

**Peak memory bandwidth:**

```
bandwidth (GB/s) = channels × speed (MT/s) × bus_width (bits) / 8 / 1000
```

- **channels**: number of memory channels (typically 2 for desktop/laptop, 4-8 for servers)
- **speed**: RAM speed in MT/s (megatransfers/sec), e.g. DDR4-3200 = 3200 MT/s, DDR5-5600 = 5600 MT/s
- **bus_width**: bits per channel (64 bits for standard DDR)

**Peak FP32 compute (with AVX2+FMA):**

```
FP32 (TFLOP/s) = cores × FLOPs_per_cycle × frequency (GHz) / 1000
```

- **cores**: number of physical cores
- **FLOPs_per_cycle**: depends on SIMD width
  - AVX2 + FMA: 8 floats × 2 (multiply + add) = 16 FLOPs/cycle
  - AVX-512 + FMA: 16 floats × 2 = 32 FLOPs/cycle
  - Scalar: 2 FLOPs/cycle (1 FMA)
- **frequency**: all-core turbo frequency in GHz

For hybrid CPUs (Intel 12th gen+), compute P-cores and E-cores separately and sum.

### Reference system: Intel Core i9-13900HX + DDR5-5600

**Configuration:**
- CPU: Intel Core i9-13900HX (8 P-cores + 16 E-cores)
- RAM: DDR5-5600 dual-channel

**Theoretical peaks:**
- Memory: `2 × 5600 × 64 / 8 / 1000 = 89.6 GB/s`
- FP32: `(8 × 16 × 4.0) + (16 × 16 × 3.0) = 1.28 TFLOP/s`

**Sustained throughput (measured):**
- Memory bandwidth ≈ `44 GB/s` (from `K = 4`)
- FP32 throughput ≈ `1.0 TFLOP/s` (from `K = 2048`)

**CPU roofline threshold:**
- `1.0 TF / 44 GB/s ≈ 23 F/B`

So for this CPU:
- `K = 4` (0.83 F/B) is memory-bound.
- `K = 512` (85.5 F/B) is compute-bound.
- `K = 2048` (341.5 F/B) is strongly compute-bound.

**Observed timings (N = 2^24):**
- `K = 4`: ~4.6 ms (memory-bound)
- `K = 512`: ~17 ms (compute-bound)
- `K = 2048`: ~67 ms (compute-bound)