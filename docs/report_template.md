# 基于 GEMM 与微基准测试的 CPU/GPU 并行计算性能分析实验报告（待补充模板）

> 使用说明：本文件是“待补充实验报告模板”。请将本文件与 Code Agent 提示词一起交给 Code Agent。Code Agent 需要先实现并运行实验代码，再用真实运行结果替换本文档中的 `[待补充]`、`[由程序生成]` 和表格空白项，最终输出完整实验报告 Markdown/PDF 与原始代码。  
> 严禁编造实验数据；如果某些实验无法运行，应在报告中明确写明原因、保留代码与复现实验命令。

---

## 封面信息

- 实验题目：基于 GEMM 与微基准测试的 CPU/GPU 并行计算性能分析
- 课程名称：[待补充]
- 任课教师：[待补充]
- 成员 1：[待补充]
- 成员 2：[待补充]
- 成员分工：见第 9 节
- 提交日期：[待补充]
- 报告文件命名建议：`基于GEMM与微基准测试的CPU_GPU并行计算性能分析-成员1_成员2-实验报告.pdf`
- 代码文件命名建议：`基于GEMM与微基准测试的CPU_GPU并行计算性能分析-成员1_成员2-实验代码.zip`

---

## 0. 提交要求自检表

| 检查项 | 是否完成 | 说明 |
|---|---|---|
| 实验报告 PDF | [待补充] | 报告中需包含实验设计、代码思路、结果图表、分析与总结 |
| 原始代码 | [待补充] | 包含 Makefile/CMake、源码、运行脚本、绘图脚本 |
| 运行 proof | [待补充] | 包括环境信息、编译成功、运行输出、结果 CSV、图表 |
| 成员分工 | [待补充] | 需写明成员 1、成员 2 的具体工作 |
| 文件命名符合要求 | [待补充] | 报告与代码压缩包名称包含主题与成员姓名 |
| 真实实验数据 | [待补充] | 不得使用伪造结果；无法运行的实验必须说明 |

---

## 1. 实验背景与目标

### 1.1 实验背景

随着处理器主频提升受功耗墙限制，现代计算系统越来越依赖多核并行、SIMD、GPU 数据并行以及异构计算来提升程序性能。GEMM（General Matrix Multiplication）是高性能计算、深度学习训练与科学计算中最典型的计算密集型算子之一。与此同时，GPU 程序性能不仅由计算核心数量决定，还受到访存模式、存储层次、数据复用率和线程组织方式影响。

推荐阅读论文《Dissecting the NVIDIA Hopper Architecture through Microbenchmarking and Multiple Level Analysis》从微基准角度分析了 NVIDIA Hopper GPU 的多层次性能特征。本文实验不直接复现 Hopper 专有指令与硬件功能，而是借鉴其中“microbenchmarking”的评价思想，围绕 GEMM 计算吞吐、global memory 带宽、stride 访存模式与 shared memory 优化设计可复现的课程实验。

### 1.2 实验目标

本实验目标如下：

1. 实现 CPU 串行 GEMM、OpenMP GEMM、CUDA naive GEMM、CUDA tiled GEMM 与 cuBLAS SGEMM。
2. 通过运行时间、加速比、GFLOPS、并行效率等指标分析不同并行实现的性能差异。
3. 通过 Vector Add 与 Stride Access 微基准测试 GPU global memory 带宽与访存连续性影响。
4. 分析矩阵规模、OpenMP 线程数、CUDA block size、tile size 对性能的影响。
5. 形成完整实验报告、原始代码、结果 CSV、图表与运行 proof。

---

## 2. 实验环境

> Code Agent 运行后需自动采集并填充本节。建议通过 `nvidia-smi`、`nvcc --version`、`g++ --version`、`lscpu` 等命令记录环境。

| 项目 | 内容 |
|---|---|
| 操作系统 | [待补充] |
| CPU 型号 | [待补充] |
| CPU 核数/线程数 | [待补充] |
| 内存容量 | [待补充] |
| GPU 型号 | [待补充] |
| GPU 显存 | [待补充] |
| NVIDIA Driver | [待补充] |
| CUDA 版本 | [待补充] |
| cuBLAS 版本 | [待补充，可选] |
| g++ 版本 | [待补充] |
| Python 版本 | [待补充] |
| 编译参数 | `-O3 -fopenmp` / `nvcc -O3` / [待补充] |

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

实验中应分别记录 CPU 计时与 CUDA kernel 计时。GPU GEMM 默认以 `kernel-only / compute-only time` 作为主性能评价口径；如果记录了包含 H2D/D2H 数据拷贝的 `end-to-end time`，应在报告中单独说明。

### 3.3 加速比 Speedup

加速比定义为：

```text
Speedup = T_serial / T_parallel
```

其中：

- `T_serial`：CPU 串行 GEMM 的运行时间；
- `T_parallel`：OpenMP、CUDA naive、CUDA tiled 或 cuBLAS 的运行时间。

### 3.4 并行效率 Efficiency

对于 OpenMP 多线程实验，并行效率定义为：

```text
Efficiency = Speedup / Thread_Num
```

CUDA 线程与 CPU 线程不属于同一层级，因此 CUDA 部分主要使用 GFLOPS、带宽和相对 cuBLAS 性能进行评价。

### 3.5 计算吞吐量 GFLOPS

对于 `N × N` 方阵 GEMM，理论浮点操作数为：

```text
FLOPs = 2 × N³
```

因此：

```text
GFLOPS = 2 × N³ / Time_seconds / 1e9
```

### 3.6 内存带宽 Bandwidth

对于 Vector Add：

```text
C[i] = A[i] + B[i]
```

每个元素需要读 A、读 B、写 C，因此有效访问字节数为：

```text
Bytes = 3 × N × sizeof(float)
```

带宽计算为：

```text
Bandwidth = Bytes / Time_seconds / 1e9
```

对于 Stride Access，报告中的带宽为 effective bandwidth。实际 GPU memory transaction 可能更多，因此 stride 增大后 effective bandwidth 通常会下降。

### 3.7 相对 cuBLAS 性能

为了衡量手写 CUDA kernel 与高性能库的差距，定义：

```text
Relative_to_cuBLAS = GFLOPS_our_kernel / GFLOPS_cuBLAS × 100%
```

---

## 4. 实验设计

### 4.1 实验模块

| 模块编号 | 模块名称 | 是否完成 | 目标 |
|---|---|---|---|
| M1 | CPU Serial GEMM | [待补充] | 提供串行基准 |
| M2 | OpenMP GEMM | [待补充] | 评价 CPU 多核并行 |
| M3 | CUDA naive GEMM | [待补充] | 评价 GPU 基础数据并行 |
| M4 | CUDA tiled GEMM | [待补充] | 评价 shared memory 优化效果 |
| M5 | cuBLAS SGEMM | [待补充] | 作为库级性能上限参考 |
| M6 | Vector Add | [待补充] | 评价连续 global memory 带宽 |
| M7 | Stride Access | [待补充] | 评价非连续访存对有效带宽的影响 |

### 4.2 实验变量

#### 4.2.1 矩阵规模

建议测试：

```text
N = 256, 512, 1024, 2048
```

如果 CPU serial 对大规模矩阵运行过慢，可将大规模 `N=4096` 仅用于 CUDA 与 cuBLAS 测试，并在报告中说明。

#### 4.2.2 OpenMP 线程数

建议测试：

```text
threads = 1, 2, 4, 8, 16
```

实际线程数应不超过测试机器的可用逻辑核心数，或在报告中说明超线程影响。

#### 4.2.3 CUDA block size

建议测试：

```text
8×8, 16×16, 32×8, 32×16
```

#### 4.2.4 CUDA TILE_SIZE

建议测试：

```text
TILE_SIZE = 8, 16, 32
```

注意：`TILE_SIZE=32` 对应 `32×32=1024 threads/block`，需要检查 GPU 是否支持 `maxThreadsPerBlock >= 1024`。

#### 4.2.5 Stride 设置

建议测试：

```text
stride = 1, 2, 4, 8, 16, 32
```

### 4.3 计时策略

- CPU 计时：使用 `std::chrono::high_resolution_clock`。
- CUDA 计时：使用 `cudaEventRecord()`。
- warm-up：建议 3 次。
- 正式测试：建议 10 次。
- 最终结果：取平均值，同时可记录标准差。
- GPU 主性能指标默认使用 kernel-only 时间；end-to-end 时间可作为补充。

### 4.4 正确性验证

所有 GEMM 结果应与 CPU serial 或参考实现进行对比。建议使用最大绝对误差：

```text
max_abs_error = max(|C_test[i] - C_ref[i]|)
```

由于浮点运算顺序不同，允许一定误差：

```text
tolerance = 1e-2 或 1e-3
```

报告中应记录每个版本是否通过正确性验证。

---

## 5. 代码实现说明

> 本节由 Code Agent 根据最终实现代码填充。不要只贴代码，应解释各模块的实现逻辑。

### 5.1 工程目录结构

最终工程结构如下：

```text
gemm_microbenchmark/
├── Makefile 或 CMakeLists.txt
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

如实际目录不同，请在此处说明：

```text
[待补充]
```

### 5.2 CPU Serial GEMM 实现

[待补充：说明三重循环、行主序存储、计时方式、作为 reference 的用途。]

### 5.3 OpenMP GEMM 实现

[待补充：说明 `#pragma omp parallel for` 并行化外层循环、线程数设置、调度策略。]

### 5.4 CUDA naive GEMM 实现

[待补充：说明一个 thread 计算一个输出元素、grid/block 配置、global memory 访问特征。]

### 5.5 CUDA tiled GEMM 实现

[待补充：说明 shared memory tile 加载、同步、边界处理、数据复用。]

### 5.6 cuBLAS SGEMM 实现

[待补充：说明 `cublasSgemm` 调用方式。若输入矩阵按 C/C++ row-major 存储，应说明如何处理 cuBLAS column-major 默认格式，例如通过交换 A/B 参数实现等价计算。]

### 5.7 Vector Add 与 Stride Access 实现

[待补充：说明连续访存和 stride 访存 kernel 的区别，以及带宽计算方法。]

---

## 6. 实验结果

> 本节所有表格和图均需由真实运行数据生成。Code Agent 运行完成后应从 `results/*.csv` 自动填充。若某项实验无法完成，请注明原因，不得伪造。

### 6.1 GEMM 运行时间对比

| N | CPU Serial/ms | OpenMP/ms | CUDA naive/ms | CUDA tiled/ms | cuBLAS/ms |
|---:|---:|---:|---:|---:|---:|
| 256 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 512 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 1024 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 2048 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |

图 1：不同 GEMM 实现运行时间对比。

```text
[由程序生成：results/figures/gemm_time_comparison.png]
```

### 6.2 GEMM GFLOPS 对比

| N | CPU Serial | OpenMP | CUDA naive | CUDA tiled | cuBLAS |
|---:|---:|---:|---:|---:|---:|
| 256 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 512 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 1024 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |
| 2048 | [待补充] | [待补充] | [待补充] | [待补充] | [待补充] |

图 2：不同 GEMM 实现 GFLOPS 对比。

```text
[由程序生成：results/figures/gemm_gflops_comparison.png]
```

### 6.3 加速比对比

| N | OpenMP Speedup | CUDA naive Speedup | CUDA tiled Speedup | cuBLAS Speedup |
|---:|---:|---:|---:|---:|
| 256 | [待补充] | [待补充] | [待补充] | [待补充] |
| 512 | [待补充] | [待补充] | [待补充] | [待补充] |
| 1024 | [待补充] | [待补充] | [待补充] | [待补充] |
| 2048 | [待补充] | [待补充] | [待补充] | [待补充] |

图 3：不同实现相对 CPU serial 的加速比。

```text
[由程序生成：results/figures/gemm_speedup_comparison.png]
```

### 6.4 OpenMP 线程数扫描

测试矩阵规模：`N = [待补充]`。

| Threads | Time/ms | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | [待补充] | [待补充] | [待补充] |
| 2 | [待补充] | [待补充] | [待补充] |
| 4 | [待补充] | [待补充] | [待补充] |
| 8 | [待补充] | [待补充] | [待补充] |
| 16 | [待补充] | [待补充] | [待补充] |

图 4：OpenMP 线程数与加速比/效率关系。

```text
[由程序生成：results/figures/openmp_scaling.png]
```

### 6.5 CUDA block size 扫描

测试矩阵规模：`N = [待补充]`。

| Block Size | Time/ms | GFLOPS |
|---|---:|---:|
| 8×8 | [待补充] | [待补充] |
| 16×16 | [待补充] | [待补充] |
| 32×8 | [待补充] | [待补充] |
| 32×16 | [待补充] | [待补充] |

图 5：block size 对 CUDA naive GEMM 性能的影响。

```text
[由程序生成：results/figures/cuda_block_size_sweep.png]
```

### 6.6 TILE_SIZE 扫描

测试矩阵规模：`N = [待补充]`。

| TILE_SIZE | Time/ms | GFLOPS | 相对 naive 提升 |
|---:|---:|---:|---:|
| 8 | [待补充] | [待补充] | [待补充] |
| 16 | [待补充] | [待补充] | [待补充] |
| 32 | [待补充] | [待补充] | [待补充] |

图 6：TILE_SIZE 对 CUDA tiled GEMM 性能的影响。

```text
[由程序生成：results/figures/cuda_tile_size_sweep.png]
```

### 6.7 访存带宽测试

| 实验 | N/elements | Time/ms | Bandwidth GB/s |
|---|---:|---:|---:|
| Vector Add | [待补充] | [待补充] | [待补充] |
| Stride = 1 | [待补充] | [待补充] | [待补充] |
| Stride = 2 | [待补充] | [待补充] | [待补充] |
| Stride = 4 | [待补充] | [待补充] | [待补充] |
| Stride = 8 | [待补充] | [待补充] | [待补充] |
| Stride = 16 | [待补充] | [待补充] | [待补充] |
| Stride = 32 | [待补充] | [待补充] | [待补充] |

图 7：不同 stride 下的 effective bandwidth。

```text
[由程序生成：results/figures/stride_bandwidth.png]
```

### 6.8 正确性验证结果

| 模块 | max_abs_error | 是否通过 |
|---|---:|---|
| OpenMP GEMM | [待补充] | [待补充] |
| CUDA naive GEMM | [待补充] | [待补充] |
| CUDA tiled GEMM | [待补充] | [待补充] |
| cuBLAS SGEMM | [待补充] | [待补充] |
| Vector Add | [待补充] | [待补充] |
| Stride Access | [待补充] | [待补充] |

---

## 7. 结果分析

### 7.1 CPU Serial 与 OpenMP GEMM 对比

[待补充：根据真实数据分析 CPU 多线程是否带来加速，线程数增加后是否接近线性加速，效率下降的原因可能包括线程调度开销、cache 竞争、内存带宽瓶颈、负载均衡等。]

### 7.2 CUDA naive GEMM 与 CPU/OpenMP 对比

[待补充：分析 GPU 数据并行为什么在大规模矩阵上优势明显；小矩阵上如果加速不明显，应分析 kernel launch 开销、规模不足、数据拷贝等原因。]

### 7.3 CUDA tiled GEMM 与 naive GEMM 对比

[待补充：分析 shared memory 复用如何减少 global memory 重复访问；结合 TILE_SIZE 扫描说明 tile 过小/过大对性能的影响。]

### 7.4 手写 CUDA GEMM 与 cuBLAS 对比

[待补充：分析手写 kernel 与 cuBLAS 的差距。cuBLAS 通常使用更复杂的优化策略，例如寄存器分块、warp-level tiling、向量化访存、流水化、Tensor Core 等。]

### 7.5 访存微基准分析

[待补充：结合 Vector Add 与 Stride Access 结果，说明连续访存时 effective bandwidth 较高，stride 增大后访存合并变差，有效带宽下降。]

### 7.6 与推荐论文评价思路的关系

[待补充：说明本文实验如何借鉴推荐论文的 microbenchmarking 思路，包括计算吞吐、global memory throughput、memory access pattern、memory hierarchy 和 library-level benchmark；同时说明本文没有复现 Hopper 专有功能的原因。]

### 7.7 实验局限性

[待补充：说明硬件环境、矩阵规模、计时方式、未使用 Tensor Core、未做 Nsight 深度分析等限制。]

---

## 8. 运行 proof 与复现说明

### 8.1 环境 proof

以下内容应保存到 `proof/environment.txt`：

```text
[待补充：nvidia-smi、nvcc --version、g++ --version、lscpu 等输出摘要]
```

### 8.2 编译 proof

编译命令：

```bash
[待补充：make 或 cmake 命令]
```

编译日志保存位置：

```text
proof/build_log.txt
```

### 8.3 运行 proof

运行命令：

```bash
./scripts/run_all.sh | tee proof/run_all_output.txt
```

输出文件：

```text
results/gemm_results.csv
results/memory_results.csv
results/figures/*.png
```

### 8.4 复现实验步骤

1. 解压代码压缩包。
2. 安装或确认 CUDA、g++、Python 环境。
3. 执行 `make` 或 `cmake --build`。
4. 执行 `./scripts/run_all.sh`。
5. 执行 `python3 scripts/plot_results.py`，或由 `run_all.sh` 自动调用。
6. 检查 `results/` 和 `proof/` 文件夹。

---

## 9. 成员分工

| 成员 | 主要工作 | 具体说明 |
|---|---|---|
| 成员 1：[待补充] | [待补充] | 例如：CPU/OpenMP/CUDA GEMM 实现、正确性验证、运行测试 |
| 成员 2：[待补充] | [待补充] | 例如：访存微基准、cuBLAS、数据整理、绘图、报告撰写 |
| 共同完成 | [待补充] | 例如：实验设计讨论、结果分析、proof 整理、最终检查 |

---

## 10. 总结

[待补充：概括本实验完成的内容、得到的主要结论、对并行计算性能评价的理解。建议包含以下要点：]

1. GEMM 是典型计算密集型任务，随着矩阵规模增大，GPU 数据并行更容易发挥优势。
2. OpenMP 能够利用 CPU 多核资源，但加速比受到线程调度、cache 与内存带宽限制。
3. CUDA naive GEMM 虽能并行化大量输出元素，但 global memory 重复访问较多。
4. CUDA tiled GEMM 利用 shared memory 提高数据复用率，通常能比 naive 版本获得更好性能。
5. cuBLAS 展示了成熟高性能库与手写 kernel 的差距。
6. Vector Add 和 Stride Access 说明访存模式对 GPU 性能影响显著。

---

## 附录 A：关键运行命令

```bash
# 采集环境信息
nvidia-smi
nvcc --version
g++ --version
lscpu

# 编译
make

# 运行全部实验
./scripts/run_all.sh | tee proof/run_all_output.txt

# 绘图
python3 scripts/plot_results.py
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

> 如果某项实验没有完成，必须在这里说明原因。

| 异常项 | 原因 | 处理方式 |
|---|---|---|
| [待补充] | [待补充] | [待补充] |
