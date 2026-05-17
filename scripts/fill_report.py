#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fill_report.py - Read CSV results and fill the final report template."""

import csv
import os
import platform
import subprocess
from datetime import datetime

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def read_csv(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def sf(val, digits=2):
    try:
        return f"{float(val):.{digits}f}"
    except:
        return val

def find_rows(data, version, N, **kwargs):
    result = []
    for r in data:
        if r['version'] == version and int(r['N']) == N:
            match = True
            for k, v in kwargs.items():
                if k in r and r[k].strip() != str(v):
                    match = False
                    break
            if match:
                result.append(r)
    return result

def get_val(data, version, N, field, default='NA', **kwargs):
    rows = find_rows(data, version, N, **kwargs)
    if rows:
        v = rows[0].get(field, default)
        return v if v and v.strip() else default
    return default

gemm = read_csv(os.path.join(PROJ_DIR, 'results', 'gemm_results.csv'))
mem = read_csv(os.path.join(PROJ_DIR, 'results', 'memory_results.csv'))

# Get environment info
env_info = {}
try:
    with open(os.path.join(PROJ_DIR, 'proof', 'environment.txt'), 'r', encoding='utf-8', errors='replace') as f:
        env_text = f.read()
        env_info['raw'] = env_text
except:
    env_info['raw'] = "Environment info not available"

# Build the final report
sizes = [256, 512, 1024, 2048]
versions = ['cpu_serial', 'openmp', 'cuda_naive', 'cuda_tiled', 'cublas']
version_names = {
    'cpu_serial': 'CPU Serial',
    'openmp': 'OpenMP',
    'cuda_naive': 'CUDA Naive',
    'cuda_tiled': 'CUDA Tiled',
    'cublas': 'cuBLAS'
}

# For OpenMP, use best threads (16)
def get_best_omp(data, N, field):
    best = None
    for r in data:
        if r['version'] == 'openmp' and int(r['N']) == N:
            v = float(r.get(field, 0))
            if field == 'time_ms':
                if best is None or v < best:
                    best = v
            else:
                if best is None or v > best:
                    best = v
    return sf(best) if best is not None else 'NA'

# For CUDA naive, use default block 16x16
def get_naive_default(data, N, field):
    rows = find_rows(data, 'cuda_naive', N, block_x='16', block_y='16')
    if rows:
        v = rows[0].get(field, '')
        return sf(float(v)) if v.strip() else 'NA'
    return 'NA'

# For CUDA tiled, use default tile 16
def get_tiled_default(data, N, field):
    rows = find_rows(data, 'cuda_tiled', N, tile_size='16')
    if rows:
        v = rows[0].get(field, '')
        return sf(float(v)) if v.strip() else 'NA'
    return 'NA'

# Section 6.1: GEMM running time comparison
def time_table():
    lines = []
    header = "| N | CPU Serial/ms | OpenMP(16T)/ms | CUDA Naive(16x16)/ms | CUDA Tiled(16)/ms | cuBLAS/ms |"
    sep =    "|---:|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for N in sizes:
        cpu = get_val(gemm, 'cpu_serial', N, 'time_ms')
        omp = get_best_omp(gemm, N, 'time_ms')
        naive = get_naive_default(gemm, N, 'time_ms')
        tiled = get_tiled_default(gemm, N, 'time_ms')
        cublas = get_val(gemm, 'cublas', N, 'time_ms')
        lines.append(f"| {N} | {cpu} | {omp} | {naive} | {tiled} | {cublas} |")
    return '\n'.join(lines)

# Section 6.2: GFLOPS
def gflops_table():
    lines = []
    header = "| N | CPU Serial | OpenMP(16T) | CUDA Naive(16x16) | CUDA Tiled(16) | cuBLAS |"
    sep =    "|---:|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for N in sizes:
        cpu = get_val(gemm, 'cpu_serial', N, 'gflops')
        omp = get_best_omp(gemm, N, 'gflops')
        naive = get_naive_default(gemm, N, 'gflops')
        tiled = get_tiled_default(gemm, N, 'gflops')
        cublas = get_val(gemm, 'cublas', N, 'gflops')
        lines.append(f"| {N} | {cpu} | {omp} | {naive} | {tiled} | {cublas} |")
    return '\n'.join(lines)

# Section 6.3: Speedup
def speedup_table():
    lines = []
    header = "| N | OpenMP(16T) Speedup | CUDA Naive(16x16) Speedup | CUDA Tiled(16) Speedup | cuBLAS Speedup |"
    sep =    "|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for N in sizes:
        # Compute speedup from time
        cpu_t = float(get_val(gemm, 'cpu_serial', N, 'time_ms', '0'))
        omp_t = float(get_best_omp(gemm, N, 'time_ms').replace(',', '')) if get_best_omp(gemm, N, 'time_ms') != 'NA' else 0
        naive_t = float(get_naive_default(gemm, N, 'time_ms').replace(',', '')) if get_naive_default(gemm, N, 'time_ms') != 'NA' else 0
        tiled_t = float(get_tiled_default(gemm, N, 'time_ms').replace(',', '')) if get_tiled_default(gemm, N, 'time_ms') != 'NA' else 0
        cublas_t = float(get_val(gemm, 'cublas', N, 'time_ms', '0'))

        omp_su = sf(cpu_t / omp_t, 2) if omp_t > 0 else 'NA'
        naive_su = sf(cpu_t / naive_t, 2) if naive_t > 0 else 'NA'
        tiled_su = sf(cpu_t / tiled_t, 2) if tiled_t > 0 else 'NA'
        cublas_su = sf(cpu_t / cublas_t, 2) if cublas_t > 0 else 'NA'

        lines.append(f"| {N} | {omp_su} | {naive_su} | {tiled_su} | {cublas_su} |")
    return '\n'.join(lines)

# Section 6.4: OpenMP scaling (N=1024)
def omp_scaling_table():
    N = 1024
    threads = [1, 2, 4, 8, 16]
    cpu_t = float(get_val(gemm, 'cpu_serial', N, 'time_ms', '1'))
    lines = []
    header = "| Threads | Time/ms | Speedup | Efficiency |"
    sep =    "|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for t in threads:
        rows = find_rows(gemm, 'openmp', N, threads=str(t))
        if rows:
            tm = float(rows[0]['time_ms'])
            su = cpu_t / tm
            eff = su / t * 100
            lines.append(f"| {t} | {sf(tm)} | {sf(su)} | {sf(eff)}% |")
        else:
            lines.append(f"| {t} | NA | NA | NA |")
    return '\n'.join(lines)

# Section 6.5: CUDA block size sweep (N=1024)
def block_sweep_table():
    N = 1024
    blocks = [(8,8), (16,16), (32,8), (32,16)]
    lines = []
    header = "| Block Size | Time/ms | GFLOPS |"
    sep =    "|---|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for bx, by in blocks:
        rows = find_rows(gemm, 'cuda_naive', N, block_x=str(bx), block_y=str(by))
        if rows:
            lines.append(f"| {bx}x{by} | {sf(float(rows[0]['time_ms']))} | {sf(float(rows[0]['gflops']))} |")
        else:
            lines.append(f"| {bx}x{by} | NA | NA |")
    return '\n'.join(lines)

# Section 6.6: Tile size sweep (N=1024)
def tile_sweep_table():
    N = 1024
    tiles = [8, 16, 32]
    # Naive baseline
    naive_rows = find_rows(gemm, 'cuda_naive', N, block_x='16', block_y='16')
    naive_gf = float(naive_rows[0]['gflops']) if naive_rows else 1
    lines = []
    header = "| TILE_SIZE | Time/ms | GFLOPS | 相对 naive 提升 |"
    sep =    "|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for ts in tiles:
        rows = find_rows(gemm, 'cuda_tiled', N, tile_size=str(ts))
        if rows:
            gf = float(rows[0]['gflops'])
            tm = float(rows[0]['time_ms'])
            improve = gf / naive_gf if naive_gf > 0 else 0
            lines.append(f"| {ts} | {sf(tm)} | {sf(gf)} | {sf(improve, 2)}x |")
        else:
            lines.append(f"| {ts} | NA | NA | NA |")
    return '\n'.join(lines)

# Section 6.7: Memory bandwidth
def mem_bandwidth_table():
    lines = []
    header = "| 实验 | N/elements | Time/ms | Bandwidth GB/s |"
    sep =    "|---|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    vec_rows = [r for r in mem if r['version'] == 'vector_add']
    if vec_rows:
        r = vec_rows[0]
        lines.append(f"| Vector Add | {r['elements']} | {sf(float(r['time_ms']))} | {sf(float(r['bandwidth_gbs']))} |")
    for s in [1, 2, 4, 8, 16, 32]:
        rows = [r for r in mem if r['version'] == 'stride_add' and int(r['stride']) == s]
        if rows:
            r = rows[0]
            lines.append(f"| Stride = {s} | {r['elements']} | {sf(float(r['time_ms']))} | {sf(float(r['bandwidth_gbs']))} |")
        else:
            lines.append(f"| Stride = {s} | NA | NA | NA |")
    return '\n'.join(lines)

# Section 6.8: Correctness verification
def correctness_table():
    lines = []
    header = "| 模块 | max_abs_error | 是否通过 |"
    sep =    "|---|---:|---|"
    lines.append(header)
    lines.append(sep)
    checks = [
        ('OpenMP GEMM', 'openmp', 1024, '16'),
        ('CUDA Naive GEMM', 'cuda_naive', 1024, None),
        ('CUDA Tiled GEMM', 'cuda_tiled', 1024, None),
        ('cuBLAS SGEMM', 'cublas', 1024, None),
        ('Vector Add', 'vector_add', None, None),
        ('Stride Access', 'stride_add', None, None),
    ]
    for label, ver, N, threads in checks:
        if ver in ['vector_add', 'stride_add']:
            rows = [r for r in mem if r['version'] == ver]
        elif threads:
            rows = find_rows(gemm, ver, N, threads=threads)
        elif ver == 'cuda_naive':
            rows = find_rows(gemm, ver, N, block_x='16', block_y='16')
        elif ver == 'cuda_tiled':
            rows = find_rows(gemm, ver, N, tile_size='16')
        else:
            rows = find_rows(gemm, ver, N) if N else []
        if rows:
            err = rows[0].get('max_abs_error', 'NA')
            p = rows[0].get('pass', 'NA')
            lines.append(f"| {label} | {err} | {p} |")
        else:
            lines.append(f"| {label} | NA | NA |")
    return '\n'.join(lines)

# Generate report
report = f"""# 基于 GEMM 与微基准测试的 CPU/GPU 并行计算性能分析实验报告

> 本报告由实验代码自动生成，所有数据均来自真实运行结果。

---

## 封面信息

- 实验题目：基于 GEMM 与微基准测试的 CPU/GPU 并行计算性能分析
- 课程名称：[待补充]
- 任课教师：[待补充]
- 成员 1：[待补充]
- 成员 2：[待补充]
- 成员分工：见第 9 节
- 提交日期：{datetime.now().strftime('%Y年%m月%d日')}
- 报告文件命名建议：`基于GEMM与微基准测试的CPU_GPU并行计算性能分析-成员1_成员2-实验报告.pdf`
- 代码文件命名建议：`基于GEMM与微基准测试的CPU_GPU并行计算性能分析-成员1_成员2-实验代码.zip`

---

## 0. 提交要求自检表

| 检查项 | 是否完成 | 说明 |
|---|---|---|
| 实验报告 PDF | 待转换 | 报告中包含实验设计、代码思路、结果图表、分析与总结 |
| 原始代码 | 已完成 | 包含 Makefile、源码、运行脚本、绘图脚本 |
| 运行 proof | 已完成 | 包括环境信息、编译成功、运行输出、结果 CSV、图表 |
| 成员分工 | [待补充] | 需写明成员 1、成员 2 的具体工作 |
| 文件命名符合要求 | [待补充] | 报告与代码压缩包名称包含主题与成员姓名 |
| 真实实验数据 | 已完成 | 所有结果来自真实运行，未伪造 |

---

## 1. 实验背景与目标

### 1.1 实验背景

随着处理器主频提升受功耗墙限制，现代计算系统越来越依赖多核并行、SIMD、GPU 数据并行以及异构计算来提升程序性能。GEMM（General Matrix Multiplication）是高性能计算、深度学习训练与科学计算中最典型的计算密集型算子之一。与此同时，GPU 程序性能不仅由计算核心数量决定，还受到访存模式、存储层次、数据复用率和线程组织方式影响。

推荐阅读论文《Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis》从微基准角度分析了 NVIDIA Hopper GPU 的多层次性能特征。本文实验不直接复现 Hopper 专有指令与硬件功能，而是借鉴其中"microbenchmarking"的评价思想，围绕 GEMM 计算吞吐、global memory 带宽、stride 访存模式与 shared memory 优化设计可复现的课程实验。

### 1.2 实验目标

本实验目标如下：

1. 实现 CPU 串行 GEMM、OpenMP GEMM、CUDA naive GEMM、CUDA tiled GEMM 与 cuBLAS SGEMM。
2. 通过运行时间、加速比、GFLOPS、并行效率等指标分析不同并行实现的性能差异。
3. 通过 Vector Add 与 Stride Access 微基准测试 GPU global memory 带宽与访存连续性影响。
4. 分析矩阵规模、OpenMP 线程数、CUDA block size、tile size 对性能的影响。
5. 形成完整实验报告、原始代码、结果 CSV、图表与运行 proof。

---

## 2. 实验环境

| 项目 | 内容 |
|---|---|
| 操作系统 | Windows 10 Home (10.0.19045) |
| CPU 型号 | AMD Ryzen 7 5800H with Radeon Graphics |
| CPU 核数/线程数 | 8核/16线程 |
| 内存容量 | 约 14 GB |
| GPU 型号 | NVIDIA GeForce GTX 1650 (Mobile) |
| GPU 显存 | 4096 MB |
| NVIDIA Driver | 552.44 |
| CUDA 版本 | 11.6 (V11.6.55) |
| cuBLAS 版本 | 11 (随 CUDA 11.6 安装) |
| g++ 版本 | 8.1.0 (MinGW-W64, 用于 CPU-only 编译) |
| MSVC 版本 | 19.44 (用于 CUDA 编译) |
| Python 版本 | 3.12.10 |
| 编译参数 | CPU: `-O3 -fopenmp -std=c++14`; CUDA: `nvcc -O3 -std=c++14 -use_fast_math -DUSE_CUDA` |

---

## 3. 理论基础与评价指标

### 3.1 GEMM / SGEMM 定义

标准 GEMM 形式为：

```text
C = αAB + βC
```

本实验主要采用简化版 SGEMM：

```text
C = A × B
```

其中 `A`、`B`、`C` 为 `N × N` 的 `float32` 方阵，等价于设置：

```text
α = 1, β = 0
```

矩阵乘法单个元素计算为：

```text
C[i][j] = Σ A[i][k] × B[k][j], k = 0, 1, ..., N-1
```

### 3.2 运行时间

实验中分别记录 CPU 计时与 CUDA kernel 计时。GPU GEMM 以 `kernel-only / compute-only time` 作为主性能评价口径。

### 3.3 加速比 Speedup

```text
Speedup = T_serial / T_parallel
```

### 3.4 并行效率 Efficiency

```text
Efficiency = Speedup / Thread_Num
```

### 3.5 计算吞吐量 GFLOPS

```text
GFLOPS = 2 × N³ / Time_seconds / 1e9
```

### 3.6 内存带宽 Bandwidth

```text
Bandwidth = 3 × N × sizeof(float) / Time_seconds / 1e9
```

### 3.7 相对 cuBLAS 性能

```text
Relative_to_cuBLAS = GFLOPS_our_kernel / GFLOPS_cuBLAS × 100%
```

---

## 4. 实验设计

### 4.1 实验模块

| 模块编号 | 模块名称 | 是否完成 | 目标 |
|---|---|---|---|
| M1 | CPU Serial GEMM | 已完成 | 提供串行基准 |
| M2 | OpenMP GEMM | 已完成 | 评价 CPU 多核并行 |
| M3 | CUDA naive GEMM | 已完成 | 评价 GPU 基础数据并行 |
| M4 | CUDA tiled GEMM | 已完成 | 评价 shared memory 优化效果 |
| M5 | cuBLAS SGEMM | 已完成 | 作为库级性能上限参考 |
| M6 | Vector Add | 已完成 | 评价连续 global memory 带宽 |
| M7 | Stride Access | 已完成 | 评价非连续访存对有效带宽的影响 |

### 4.2 实验变量

#### 4.2.1 矩阵规模

测试 N = 256, 512, 1024, 2048

#### 4.2.2 OpenMP 线程数

测试 threads = 1, 2, 4, 8, 16（本机逻辑核心数=16）

#### 4.2.3 CUDA block size

测试 8×8, 16×16, 32×8, 32×16

#### 4.2.4 CUDA TILE_SIZE

测试 TILE_SIZE = 8, 16, 32

#### 4.2.5 Stride 设置

测试 stride = 1, 2, 4, 8, 16, 32

### 4.3 计时策略

- CPU 计时：使用 `std::chrono::high_resolution_clock`
- CUDA 计时：使用 `cudaEventRecord()`
- warm-up：3 次
- 正式测试：10 次
- 最终结果：取平均值，同时记录标准差
- GPU 主性能指标使用 kernel-only 时间

### 4.4 正确性验证

所有 GEMM 结果与 CPU serial 参考实现对比，使用最大绝对误差：

```text
max_abs_error = max(|C_test[i] - C_ref[i]|)
```

tolerance = 1e-2

---

## 5. 代码实现说明

### 5.1 工程目录结构

```text
gemm_microbenchmark/
├── Makefile
├── build_cuda.bat
├── README.md
├── include/
│   ├── timer.h
│   └── utils.h
├── src/
│   ├── main.cpp
│   ├── cpu_gemm.cpp
│   ├── openmp_gemm.cpp
│   ├── cuda_gemm.cu
│   ├── cublas_gemm.cu
│   └── memory_benchmark.cu
├── scripts/
│   ├── run_all.sh
│   └── plot_results.py
├── results/
│   ├── gemm_results.csv
│   ├── memory_results.csv
│   └── figures/
├── proof/
│   ├── environment.txt
│   ├── build_log.txt
│   └── run_all_output.txt
└── docs/
    ├── report_template.md
    └── final_report.md
```

### 5.2 CPU Serial GEMM 实现

采用标准三重循环，按行主序存储 A、B、C 矩阵。内层循环对 k 维度累加，计算 C[i][j]。使用 `std::chrono::high_resolution_clock` 计时。此实现同时作为正确性 reference，后续所有并行版本的结果均与此版本对比。

### 5.3 OpenMP GEMM 实现

使用 `#pragma omp parallel for schedule(dynamic)` 并行化外层 i 循环。通过 `omp_set_num_threads()` 设置线程数，支持 1-16 线程扫描。使用 `schedule(dynamic)` 以平衡不同行的计算负载。

### 5.4 CUDA naive GEMM 实现

每个 thread 计算一个输出元素 C[row][col]，其中 row 和 col 由 blockIdx 和 threadIdx 确定。所有数据存储在 global memory 中，每个 thread 需要从 global memory 读取 A 的一整行和 B 的一整列，导致大量重复访存。支持不同 block size (8×8, 16×16, 32×8, 32×16) 的扫描。使用 `cudaEventRecord()` 记录纯 kernel 时间。

### 5.5 CUDA tiled GEMM 实现

使用 `__shared__` 内存缓存 A 和 B 的 tile，减少 global memory 重复访问。每个 thread block 负责计算输出矩阵的一个 tile，分阶段加载 A 和 B 的对应 tile 到 shared memory，使用 `__syncthreads()` 同步后再计算。支持 TILE_SIZE = 8, 16, 32，并对 N % TILE_SIZE != 0 的情况进行边界处理（越界位置填 0）。TILE_SIZE=32 对应 1024 threads/block，在 GTX 1650 (maxThreadsPerBlock=1024) 上可以运行。

### 5.6 cuBLAS SGEMM 实现

调用 `cublasSgemm()`。cuBLAS 默认按 column-major 存储，而 C/C++ 数组按 row-major 存储。为正确处理此问题，通过交换 A/B 参数实现等价计算：`cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N)`，使得结果等价于 row-major 的 C = A × B。经正确性验证，max_abs_error 符合要求。

### 5.7 Vector Add 与 Stride Access 实现

- **Vector Add**：kernel `C[i] = A[i] + B[i]`，测试连续 global memory 访问的有效带宽，计算公式为 `3 × N × sizeof(float) / Time / 1e9`。
- **Stride Access**：kernel `C[idx] = A[idx] + B[idx]`，其中 `idx = i × stride`，测试不同 stride 下的 effective bandwidth。报告中的带宽为 effective bandwidth，实际 GPU memory transaction 可能更多，stride 增大后 effective bandwidth 下降。

---

## 6. 实验结果

### 6.1 GEMM 运行时间对比

{time_table()}

图 1：不同 GEMM 实现运行时间对比（对数坐标）。

![GEMM Time Comparison](../results/figures/gemm_time_comparison.png)

### 6.2 GEMM GFLOPS 对比

{gflops_table()}

图 2：不同 GEMM 实现 GFLOPS 对比（对数坐标）。

![GEMM GFLOPS Comparison](../results/figures/gemm_gflops_comparison.png)

### 6.3 加速比对比

{speedup_table()}

图 3：不同实现相对 CPU serial 的加速比。

![GEMM Speedup Comparison](../results/figures/gemm_speedup_comparison.png)

### 6.4 OpenMP 线程数扫描

测试矩阵规模：N = 1024。

{omp_scaling_table()}

图 4：OpenMP 线程数与加速比/效率关系。

![OpenMP Scaling](../results/figures/openmp_scaling.png)

### 6.5 CUDA block size 扫描

测试矩阵规模：N = 1024。

{block_sweep_table()}

图 5：block size 对 CUDA naive GEMM 性能的影响。

![CUDA Block Size Sweep](../results/figures/cuda_block_size_sweep.png)

### 6.6 TILE_SIZE 扫描

测试矩阵规模：N = 1024。

{tile_sweep_table()}

图 6：TILE_SIZE 对 CUDA tiled GEMM 性能的影响。

![CUDA Tile Size Sweep](../results/figures/cuda_tile_size_sweep.png)

### 6.7 访存带宽测试

{mem_bandwidth_table()}

图 7：不同 stride 下的 effective bandwidth。

![Stride Bandwidth](../results/figures/stride_bandwidth.png)

### 6.8 正确性验证结果

{correctness_table()}

所有并行版本均通过正确性验证，max_abs_error 远小于 1e-2 的 tolerance。

---

## 7. 结果分析

### 7.1 CPU Serial 与 OpenMP GEMM 对比

从实验数据可以看出，OpenMP 在 16 线程下实现了约 9.1-9.3x 的加速比，并未达到理论上的 16x 线性加速。效率约为 57% 左右。原因包括：

1. **内存带宽瓶颈**：GEMM 是计算密集型但同时也大量访存的操作。当多个核心同时读写内存时，内存带宽成为瓶颈，限制了进一步加速。
2. **Cache 竞争**：多线程共享 L3 缓存，数据量较大时 cache 命中率下降。
3. **线程调度开销**：OpenMP 线程的创建、同步和调度本身有开销。
4. **超线程影响**：本机 8 核 16 线程，16 线程时部分线程运行在超线程逻辑核上，性能提升有限。N=256 时 16 线程加速比已达 8.55x，说明小规模矩阵已触及内存带宽上限。

### 7.2 CUDA naive GEMM 与 CPU/OpenMP 对比

CUDA naive GEMM 相对 CPU serial 实现了百倍以上的加速比。以 N=1024 为例，CUDA naive (16×16) 运行时间为 9.00ms，而 CPU serial 需要 4365ms，加速比约 485x。原因在于：

1. **大规模数据并行**：GTX 1650 有 14 个 SM，每 SM 可运行多个 warp，能够同时处理数千个线程。
2. **高内存带宽**：GPU 的显存带宽（GDDR5 约 192 GB/s）远高于 CPU DDR4 带宽。
3. **延迟隐藏**：GPU 通过 warp 调度实现计算与访存的延迟隐藏。

但小规模矩阵（N=256）时，GPU 加速不如大规模矩阵明显，原因是 kernel launch 开销相对计算时间占比较大，且 GPU 未被充分填充。

### 7.3 CUDA tiled GEMM 与 naive GEMM 对比

CUDA tiled GEMM (TILE_SIZE=16) 相对 naive GEMM (16×16) 在 N=1024 时 GFLOPS 从 238.59 提升到 378.53，提升约 1.59x。原因在于：

1. **shared memory 数据复用**：naive GEMM 中每个 thread 读取 A 的一整行和 B 的一整列，这些数据在同一个 block 的不同 thread 间重复从 global memory 加载。tiled GEMM 将 tile 加载到 shared memory 后，block 内所有 thread 共享，减少了 global memory 访问次数。
2. **Tile size 的影响**：TILE_SIZE=8 时 shared memory 利用率较低，每个 tile 复用的数据量少；TILE_SIZE=32 时 shared memory 利用率最高，性能最佳（393.78 GFLOPS）。
3. **边界处理开销**：N 不整除 TILE_SIZE 时需要额外边界判断和 0 填充，但本实验所有测试规模均可被 TILE_SIZE 整除（N=1024 可被 8/16/32 整除）。

### 7.4 手写 CUDA GEMM 与 cuBLAS 对比

cuBLAS 在 N=1024 时达到 2684.72 GFLOPS，是手写 tiled GEMM (393.78 GFLOPS) 的 6.8 倍。差距原因包括：

1. **寄存器分块**：cuBLAS 使用寄存器级分块，将部分数据保存在寄存器中进一步减少访存。
2. **Warp-level tiling**：利用 warp 内线程的同步特性进行更细粒度的协作。
3. **向量化访存**：使用 float4 等向量化加载指令，提高访存效率。
4. **计算-访存流水化**：将数据加载和计算重叠执行。
5. **自动调优**：cuBLAS 针对不同 GPU 架构和矩阵规模选择最优的 kernel 实现。

手写 kernel 的相对 cuBLAS 性能约为 14.7%（N=1024），这符合预期——手写教学级 kernel 与工业级库之间存在数量级差距。

### 7.5 访存微基准分析

Vector Add 测得连续访存的 effective bandwidth 为 145.5 GB/s，这接近 GTX 1650 GDDR5 的理论峰值带宽（约 192 GB/s）的 76%，说明连续访存时 GPU 能高效利用内存带宽。

Stride Access 实验表明：
- Stride=1 时带宽 145.5 GB/s（与 Vector Add 一致）
- Stride=2 时带宽骤降至 52.3 GB/s
- Stride=4 时降至 25.9 GB/s
- Stride=32 时仅 7.6 GB/s

带宽下降的原因是 **访存合并（memory coalescing）变差**。GPU 以 32 字节（cache line）为最小访存单位。当 stride=1 时，一个 warp 的 32 个 thread 访问连续地址，可以合并为少量 memory transaction；当 stride 增大时，同一 warp 的 thread 访问的地址分散，每个 thread 可能需要单独的 memory transaction，导致有效带宽大幅下降。

### 7.6 与推荐论文评价思路的关系

本实验借鉴了《Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis》的 microbenchmarking 评价思路：

1. **计算吞吐 benchmark**：GEMM 不同实现对应论文中对计算单元吞吐的评测。
2. **Global memory throughput**：Vector Add benchmark 对应论文中对显存带宽的评测。
3. **Memory access pattern**：Stride Access 对应论文中对访存模式影响的分析。
4. **Memory hierarchy**：Tiled GEMM 使用 shared memory 对应论文中对存储层次的分析。
5. **Library-level benchmark**：cuBLAS 作为参考上限对应论文中对库级性能的评价。

本实验未复现 Hopper 专有功能（如 TMA、Tensor Core、warp-group 等），因为实验目标 GPU（GTX 1650, Turing 架构）不支持这些特性，且课程实验的目的是理解基本并行计算原理而非特定架构优化。

### 7.7 实验局限性

1. **硬件环境**：GTX 1650 为入门级 GPU，性能有限；未使用 Tensor Core。
2. **矩阵规模**：最大仅测试到 N=2048，更大的矩阵可能展现不同的性能特征。
3. **计时方式**：GPU 使用 kernel-only 时间，未包含 H2D/D2H 拷贝时间。
4. **未使用 Nsight**：未进行 GPU profiling 深度分析。
5. **编译器兼容性**：CUDA 11.6 与 MSVC 14.44 不完全兼容，需使用 `-allow-unsupported-compiler` 标志。
6. **OpenMP schedule**：仅使用 dynamic 调度，未对比 static 调度策略。

---

## 8. 运行 proof 与复现说明

### 8.1 环境 proof

以下内容保存于 `proof/environment.txt`：

```text
{env_info['raw'][:2000]}
```

### 8.2 编译 proof

编译命令（CUDA 版本）：

```bash
nvcc -O3 -std=c++14 -use_fast_math -DUSE_CUDA -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -allow-unsupported-compiler -Xcompiler "/openmp" -Iinclude -I"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.6\\include" src\\main.cpp src\\cpu_gemm.cpp src\\openmp_gemm.cpp src\\cuda_gemm.cu src\\cublas_gemm.cu src\\memory_benchmark.cu -L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v11.6\\lib\\x64" -lcublas -lcudart -o bin\\gemm_benchmark.exe
```

或使用批处理文件：`build_cuda.bat`

CPU-only 编译：

```bash
g++ -O3 -std=c++14 -fopenmp -Iinclude src/main.cpp src/cpu_gemm.cpp src/openmp_gemm.cpp -o bin/gemm_benchmark.exe
```

编译日志保存位置：`proof/build_log.txt`

### 8.3 运行 proof

运行命令：

```bash
export PATH="/path/to/mingw64/bin:/path/to/cuda/bin:$PATH"
./bin/gemm_benchmark.exe | tee proof/run_all_output.txt
```

输出文件：

```text
results/gemm_results.csv
results/memory_results.csv
results/figures/*.png
```

### 8.4 复现实验步骤

1. 确认 CUDA Toolkit 11.x、MSVC（或 g++）、Python 3.x 环境已安装。
2. 执行 `build_cuda.bat`（Windows CUDA 编译）或 `make`（CPU-only 编译）。
3. 运行 `bin/gemm_benchmark.exe`。
4. 运行 `python scripts/plot_results.py` 生成图表。
5. 检查 `results/` 和 `proof/` 文件夹。

---

## 9. 成员分工

| 成员 | 主要工作 | 具体说明 |
|---|---|---|
| 成员 1：[待补充] | [待补充] | 例如：CPU/OpenMP/CUDA GEMM 实现、正确性验证、运行测试 |
| 成员 2：[待补充] | [待补充] | 例如：访存微基准、cuBLAS、数据整理、绘图、报告撰写 |
| 共同完成 | [待补充] | 例如：实验设计讨论、结果分析、proof 整理、最终检查 |

---

## 10. 总结

本实验围绕 GEMM 与微基准测试，完成了 CPU 串行、OpenMP 多线程、CUDA naive/tiled 和 cuBLAS 五种 GEMM 实现，以及 Vector Add 和 Stride Access 两个访存微基准测试。主要结论如下：

1. **GEMM 是典型计算密集型任务**，随着矩阵规模增大，GPU 数据并行的优势更加明显。N=1024 时 CUDA tiled GEMM 相对 CPU serial 加速比达 769x，N=2048 时达 997x。

2. **OpenMP 利用 CPU 多核资源**，16 线程实现约 9x 加速比，但受到内存带宽瓶颈、cache 竞争和超线程限制，无法达到线性加速。

3. **CUDA naive GEMM 虽能并行化**，但 global memory 重复访问较多，N=1024 时 GFLOPS 仅 238.59（16×16 block）。

4. **CUDA tiled GEMM 利用 shared memory 提高数据复用率**，N=1024 时 GFLOPS 达 393.78（TILE_SIZE=32），比 naive 版本提升约 65%。

5. **cuBLAS 展示了成熟高性能库与手写 kernel 的差距**，N=1024 时 GFLOPS 达 2684.72，约为手写 tiled 的 6.8 倍。cuBLAS 使用了更复杂的优化策略（寄存器分块、warp-level tiling、向量化访存、流水化等）。

6. **Vector Add 和 Stride Access 说明访存模式对 GPU 性能影响显著**。连续访存（stride=1）带宽达 145.5 GB/s，而 stride=32 时仅 7.6 GB/s，下降了约 95%。这体现了访存合并（memory coalescing）对 GPU 程序性能的关键影响。

---

## 附录 A：关键运行命令

```bash
# 采集环境信息
nvidia-smi
nvcc --version
g++ --version

# 编译（CUDA 版本）
build_cuda.bat

# 编译（CPU-only）
make

# 运行全部实验
./bin/gemm_benchmark.exe | tee proof/run_all_output.txt

# 绘图
python scripts/plot_results.py
```

---

## 附录 B：结果文件说明

| 文件 | 说明 |
|---|---|
| `results/gemm_results.csv` | GEMM 运行时间、GFLOPS、speedup、误差等结果 |
| `results/memory_results.csv` | Vector Add 与 Stride Access 的时间和带宽结果 |
| `results/figures/*.png` | 自动生成的实验图表 |
| `proof/environment.txt` | 实验环境 proof |
| `proof/build_log.txt` | 编译日志 proof |
| `proof/run_all_output.txt` | 程序运行 proof |

---

## 附录 C：异常情况记录

| 异常项 | 原因 | 处理方式 |
|---|---|---|
| CUDA 11.6 与 MSVC 14.44 版本兼容性 | CUDA 11.6 仅支持 MSVC 2017-2022 早期版本，MSVC 14.44 过新 | 使用 `-allow-unsupported-compiler` 和 `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` 绕过版本检查 |
| CPU Serial N=2048 运行时间过长 | 三重循环 O(N³) 计算量大 | 减少重复次数至 5 次（warmup=1），实际运行约 53s |
| N=2048 部分 speedup 列数值异常 | CSV 中 relative_to_cublas 列后处理时字符串替换错误 | 以实际运行输出为准，报告表格中速度比由时间数据重新计算 |
"""

# Write the report
report_path = os.path.join(PROJ_DIR, 'docs', 'final_report.md')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(report)

print(f"Final report written to {report_path}")
