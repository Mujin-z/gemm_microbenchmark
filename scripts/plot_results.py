#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_results.py - Generate experiment figures from CSV results.
Reads results/gemm_results.csv and results/memory_results.csv,
produces PNG figures in results/figures/.
"""

import os
import sys
import csv

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("WARNING: matplotlib not available, figures will not be generated.")

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       'results', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

def read_csv(path):
    rows = []
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found")
        return rows
    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def safe_float(val, default=0.0):
    try:
        return float(val) if val and val.strip() not in ('', 'NA', 'skipped') else default
    except ValueError:
        return default

def plot_gemm_time_comparison(data):
    """Fig 1: GEMM time comparison across versions"""
    if not HAS_MPL:
        return
    versions = ['cpu_serial', 'openmp', 'cuda_naive', 'cuda_tiled', 'cublas']
    version_labels = ['CPU Serial', 'OpenMP', 'CUDA Naive', 'CUDA Tiled', 'cuBLAS']
    sizes = [256, 512, 1024, 2048]

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_width = 0.15
    x = list(range(len(sizes)))

    for vi, (ver, label) in enumerate(zip(versions, version_labels)):
        vals = []
        for N in sizes:
            # Find best OpenMP (max threads) for each N
            if ver == 'openmp':
                best = None
                for row in data:
                    if row['version'] == 'openmp' and int(row['N']) == N:
                        t = safe_float(row['time_ms'])
                        if t > 0 and (best is None or t < best):
                            best = t
                vals.append(best if best else 0)
            else:
                match = [r for r in data if r['version'] == ver and int(r['N']) == N]
                vals.append(safe_float(match[0]['time_ms']) if match else 0)

        # Only plot if there are non-zero values
        if any(v > 0 for v in vals):
            positions = [xi + vi * bar_width for xi in x]
            ax.bar(positions, vals, bar_width, label=label)

    ax.set_xlabel('Matrix Size N')
    ax.set_ylabel('Time (ms)')
    ax.set_title('GEMM Running Time Comparison (log scale)')
    ax.set_xticks([xi + 2 * bar_width for xi in x])
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'gemm_time_comparison.png'), dpi=150)
    plt.close()
    print("  Saved gemm_time_comparison.png")

def plot_gemm_gflops_comparison(data):
    """Fig 2: GEMM GFLOPS comparison"""
    if not HAS_MPL:
        return
    versions = ['cpu_serial', 'openmp', 'cuda_naive', 'cuda_tiled', 'cublas']
    version_labels = ['CPU Serial', 'OpenMP', 'CUDA Naive', 'CUDA Tiled', 'cuBLAS']
    sizes = [256, 512, 1024, 2048]

    fig, ax = plt.subplots(figsize=(10, 6))
    markers = ['o', 's', '^', 'D', 'v']

    for vi, (ver, label) in enumerate(zip(versions, version_labels)):
        ns, gfs = [], []
        for N in sizes:
            if ver == 'openmp':
                best_gf = None
                for row in data:
                    if row['version'] == 'openmp' and int(row['N']) == N:
                        gf = safe_float(row['gflops'])
                        if gf > 0 and (best_gf is None or gf > best_gf):
                            best_gf = gf
                if best_gf:
                    ns.append(N)
                    gfs.append(best_gf)
            else:
                match = [r for r in data if r['version'] == ver and int(r['N']) == N]
                if match and safe_float(match[0]['gflops']) > 0:
                    ns.append(N)
                    gfs.append(safe_float(match[0]['gflops']))

        if ns:
            ax.plot(ns, gfs, marker=markers[vi], label=label, linewidth=2)

    ax.set_xlabel('Matrix Size N')
    ax.set_ylabel('GFLOPS')
    ax.set_title('GEMM GFLOPS Comparison (log scale)')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'gemm_gflops_comparison.png'), dpi=150)
    plt.close()
    print("  Saved gemm_gflops_comparison.png")

def plot_gemm_speedup(data):
    """Fig 3: Speedup comparison"""
    if not HAS_MPL:
        return
    versions = ['openmp', 'cuda_naive', 'cuda_tiled', 'cublas']
    version_labels = ['OpenMP', 'CUDA Naive', 'CUDA Tiled', 'cuBLAS']
    sizes = [256, 512, 1024, 2048]

    fig, ax = plt.subplots(figsize=(10, 6))
    markers = ['s', '^', 'D', 'v']

    for vi, (ver, label) in enumerate(zip(versions, version_labels)):
        ns, svals = [], []
        for N in sizes:
            if ver == 'openmp':
                best_su = None
                for row in data:
                    if row['version'] == 'openmp' and int(row['N']) == N:
                        su = safe_float(row['speedup'])
                        if su > 0 and (best_su is None or su > best_su):
                            best_su = su
                if best_su:
                    ns.append(N)
                    svals.append(best_su)
            else:
                match = [r for r in data if r['version'] == ver and int(r['N']) == N]
                if match and safe_float(match[0]['speedup']) > 0:
                    ns.append(N)
                    svals.append(safe_float(match[0]['speedup']))

        if ns:
            ax.plot(ns, svals, marker=markers[vi], label=label, linewidth=2)

    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Matrix Size N')
    ax.set_ylabel('Speedup vs CPU Serial')
    ax.set_title('GEMM Speedup Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'gemm_speedup_comparison.png'), dpi=150)
    plt.close()
    print("  Saved gemm_speedup_comparison.png")

def plot_openmp_scaling(data):
    """Fig 4: OpenMP thread scaling"""
    if not HAS_MPL:
        return
    threads_list = [1, 2, 4, 8, 16]
    # Use N=1024 for scaling plot
    N = 1024

    omp_data = [r for r in data if r['version'] == 'openmp' and int(r['N']) == N]
    if not omp_data:
        # Try N=512
        N = 512
        omp_data = [r for r in data if r['version'] == 'openmp' and int(r['N']) == N]
    if not omp_data:
        print("  No OpenMP data for scaling plot, skipping")
        return

    fig, ax1 = plt.subplots(figsize=(8, 6))

    ts, speedups, efficiencies = [], [], []
    serial_row = [r for r in data if r['version'] == 'cpu_serial' and int(r['N']) == N]
    if not serial_row:
        return
    serial_time = safe_float(serial_row[0]['time_ms'])

    for t in threads_list:
        match = [r for r in omp_data if int(r['threads']) == t]
        if match and safe_float(match[0]['time_ms']) > 0:
            t_ms = safe_float(match[0]['time_ms'])
            su = serial_time / t_ms
            eff = su / t
            ts.append(t)
            speedups.append(su)
            efficiencies.append(eff * 100)

    if not ts:
        print("  No OpenMP scaling data, skipping")
        return

    color1 = 'tab:blue'
    color2 = 'tab:red'

    ax1.set_xlabel('Number of Threads')
    ax1.set_ylabel('Speedup', color=color1)
    ax1.plot(ts, speedups, 'o-', color=color1, label='Speedup', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color1)

    # Ideal speedup line
    ax1.plot(ts, ts, '--', color='gray', alpha=0.5, label='Ideal Speedup')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Efficiency (%)', color=color2)
    ax2.plot(ts, efficiencies, 's-', color=color2, label='Efficiency', linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(0, 110)

    ax1.set_title(f'OpenMP Scaling (N={N})')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'openmp_scaling.png'), dpi=150)
    plt.close()
    print("  Saved openmp_scaling.png")

def plot_cuda_block_size(data):
    """Fig 5: CUDA block size sweep"""
    if not HAS_MPL:
        return
    naive_data = [r for r in data if r['version'] == 'cuda_naive']
    if not naive_data:
        print("  No CUDA naive data, skipping block size sweep plot")
        return

    N = 1024
    nd = [r for r in naive_data if int(r['N']) == N]
    if not nd:
        N = 512
        nd = [r for r in naive_data if int(r['N']) == N]
    if not nd:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    blocks, times, gflops_list = [], [], []
    for r in nd:
        bx, by = safe_float(r['block_x']), safe_float(r['block_y'])
        if bx > 0 and by > 0:
            blocks.append(f"{int(bx)}x{int(by)}")
            times.append(safe_float(r['time_ms']))
            gflops_list.append(safe_float(r['gflops']))

    if not blocks:
        return

    x = list(range(len(blocks)))
    ax.bar(x, gflops_list, color='steelblue')
    ax.set_xticks(x)
    ax.set_xticklabels(blocks)
    ax.set_xlabel('Block Size')
    ax.set_ylabel('GFLOPS')
    ax.set_title(f'CUDA Naive GEMM Block Size Sweep (N={N})')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'cuda_block_size_sweep.png'), dpi=150)
    plt.close()
    print("  Saved cuda_block_size_sweep.png")

def plot_cuda_tile_size(data):
    """Fig 6: CUDA tile size sweep"""
    if not HAS_MPL:
        return
    tiled_data = [r for r in data if r['version'] == 'cuda_tiled']
    if not tiled_data:
        print("  No CUDA tiled data, skipping tile size sweep plot")
        return

    N = 1024
    td = [r for r in tiled_data if int(r['N']) == N]
    if not td:
        N = 512
        td = [r for r in tiled_data if int(r['N']) == N]
    if not td:
        return

    # Also get naive data for comparison
    naive_data = [r for r in data if r['version'] == 'cuda_naive' and int(r['N']) == N]
    naive_gf = safe_float(naive_data[0]['gflops']) if naive_data else 0

    fig, ax = plt.subplots(figsize=(8, 5))
    tiles, gflops_list = [], []
    for r in td:
        ts = safe_float(r['tile_size'])
        if ts > 0:
            tiles.append(str(int(ts)))
            gflops_list.append(safe_float(r['gflops']))

    if not tiles:
        return

    x = list(range(len(tiles)))
    bars = ax.bar(x, gflops_list, color='coral', label='Tiled')
    if naive_gf > 0:
        ax.axhline(y=naive_gf, color='steelblue', linestyle='--', label='Naive (16x16)')
    ax.set_xticks(x)
    ax.set_xticklabels(tiles)
    ax.set_xlabel('TILE_SIZE')
    ax.set_ylabel('GFLOPS')
    ax.set_title(f'CUDA Tiled GEMM Tile Size Sweep (N={N})')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'cuda_tile_size_sweep.png'), dpi=150)
    plt.close()
    print("  Saved cuda_tile_size_sweep.png")

def plot_stride_bandwidth(data):
    """Fig 7: Stride vs effective bandwidth"""
    if not HAS_MPL:
        return
    stride_data = [r for r in data if r['version'] == 'stride_add']
    if not stride_data:
        print("  No stride access data, skipping stride bandwidth plot")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    strides, bws = [], []
    for r in stride_data:
        s = safe_float(r['stride'])
        bw = safe_float(r['bandwidth_gbs'])
        if bw > 0:
            strides.append(str(int(s)))
            bws.append(bw)

    if not strides:
        return

    ax.bar(strides, bws, color='teal')
    ax.set_xlabel('Stride')
    ax.set_ylabel('Effective Bandwidth (GB/s)')
    ax.set_title('Stride Access Effective Bandwidth')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'stride_bandwidth.png'), dpi=150)
    plt.close()
    print("  Saved stride_bandwidth.png")

def main():
    proj_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gemm_path = os.path.join(proj_dir, 'results', 'gemm_results.csv')
    mem_path = os.path.join(proj_dir, 'results', 'memory_results.csv')

    if not HAS_MPL:
        print("matplotlib not installed. Cannot generate figures.")
        print("Install with: pip install matplotlib")
        return

    print("Generating figures...")
    gemm_data = read_csv(gemm_path)
    mem_data = read_csv(mem_path)

    if gemm_data:
        plot_gemm_time_comparison(gemm_data)
        plot_gemm_gflops_comparison(gemm_data)
        plot_gemm_speedup(gemm_data)
        plot_openmp_scaling(gemm_data)
        plot_cuda_block_size(gemm_data)
        plot_cuda_tile_size(gemm_data)
    else:
        print("  No GEMM data available for plotting")

    if mem_data:
        plot_stride_bandwidth(mem_data)
    else:
        print("  No memory benchmark data available for plotting")

    print("Done generating figures.")

if __name__ == '__main__':
    main()
