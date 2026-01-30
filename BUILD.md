# Build and Run

## Compile

Use `nvcc` with a recent CUDA toolkit:

```bash
nvcc -lineinfo -arch=native -Xcompiler "-fopenmp -march=native -ffast-math" -O3 \
  -o memory_vs_compute_benchmark memory_vs_compute_benchmark.cu
```

## Run

```bash
./memory_vs_compute_benchmark
```

Run once (useful for profilers):

```bash
./memory_vs_compute_benchmark --once
```

Run only one side:

```bash
./memory_vs_compute_benchmark --gpu-only
./memory_vs_compute_benchmark --cpu-only
```

Control iterations (useful for CPU runtime):

```bash
./memory_vs_compute_benchmark --cpu-iters 5 --gpu-iters 100
```

## Nsight Compute (ncu)

Profile the single-iteration run:

```bash
ncu --set full -o bench_memory_vs_compute_benchmark ./memory_vs_compute_benchmark --once --gpu-only
```

### Metrics to focus on

**Memory-bound kernel (`K=4`)**
- DRAM Throughput
- DRAM: Cycles Active
- Memory Throughput

**Compute-bound kernel (`K=2048`)**
- Compute Throughput
- Single precision roofline achieved performance
- FMA pipe utilization

### Helpful derived checks

- **Arithmetic intensity** (F/B): compare `flops / dram_bytes` to the roofline
  threshold `peak_flops / peak_bw`.
- **Kernel time expectation**: the observed time should be near the max of:
  - `bytes / peak_bw`
  - `flops / peak_flops`