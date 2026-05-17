# GEMM Microbenchmark - 基于 GEMM 与微基准测试的 CPU/GPU 并行计算性能分析

## 实验简介

本工程实现了基于 GEMM（通用矩阵乘法）与微基准测试的 CPU/GPU 并行计算性能分析实验。包含以下模块：

1. **CPU Serial GEMM** - 串行基准实现
2. **OpenMP GEMM** - CPU 多核并行实现
3. **CUDA Naive GEMM** - GPU 基础数据并行实现
4. **CUDA Tiled GEMM** - GPU shared memory 优化实现
5. **cuBLAS SGEMM** - 高性能库基准
6. **Vector Add** - 连续 global memory 带宽测试
7. **Stride Access** - 非连续访存带宽测试

## 环境依赖

### 必需
- g++ 7.0+（支持 C++14 和 OpenMP）
- Make 或 mingw32-make

### 可选
- CUDA Toolkit 11.0+（用于 CUDA/cuBLAS 实验）
- Python 3.6+ with matplotlib（用于生成图表）

## 编译方法

### CPU + OpenMP（无需 CUDA）
```bash
make
```

或在 Windows MinGW 环境下：
```bash
mingw32-make
```

### 全功能编译（需要 CUDA Toolkit）
确保 `nvcc` 在 PATH 中，然后：
```bash
make
```

## 运行方法

### 一键运行全部实验
```bash
./scripts/run_all.sh | tee proof/run_all_output.txt
```

### 单独运行 benchmark
```bash
./bin/gemm_benchmark
```

### 生成图表
```bash
python scripts/plot_results.py
```

## 输出文件说明

| 文件 | 说明 |
|------|------|
| `results/gemm_results.csv` | GEMM 实验结果（时间、GFLOPS、加速比、误差等） |
| `results/memory_results.csv` | 访存微基准结果（带宽等） |
| `results/figures/*.png` | 自动生成的实验图表 |
| `proof/environment.txt` | 实验环境信息 |
| `proof/build_log.txt` | 编译日志 |
| `proof/run_all_output.txt` | 运行输出日志 |
| `docs/final_report.md` | 最终实验报告 |

## 常见问题

### 没有 NVIDIA GPU
CPU Serial 和 OpenMP GEMM 仍可正常运行。CUDA/cuBLAS 实验会被跳过，CSV 和报告中会标注 `skipped:CUDA_not_available`。

### 没有 cuBLAS
cuBLAS 实验会被跳过，不影响 CUDA naive/tiled GEMM 和访存微基准。

### CPU Serial 大矩阵运行过慢
`N=2048` 的 CPU Serial 运行可能需要数秒到数十秒。如果运行过慢，可在代码中减小测试规模或在 CSV 中标注 `NA`。

### TILE_SIZE=32 不被硬件支持
GTX 1650 及更早 GPU 的 `maxThreadsPerBlock` 为 1024，刚好支持 `32×32=1024`。更早的 GPU 可能只支持 512，此时 `TILE_SIZE=32` 会被自动跳过。

### Windows 下运行
本工程在 Windows + MSYS2/MinGW 环境下开发测试。运行脚本 `run_all.sh` 需要在 bash 环境下执行。如果 bash 不可用，可手动执行编译和运行命令。
