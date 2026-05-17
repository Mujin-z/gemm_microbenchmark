#!/bin/bash
# run_all.sh - Build, run, and generate all results
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJ_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJ_DIR"

echo "============================================"
echo " GEMM Microbenchmark - Full Pipeline"
echo "============================================"

mkdir -p results/figures proof bin

# --------------------------------------------------
# 1. Collect environment info
# --------------------------------------------------
echo ""
echo "[1/6] Collecting environment info..."

{
    echo "=== GEMM Microbenchmark Environment ==="
    echo "Date: $(date)"
    echo ""
    echo "--- OS ---"
    uname -a 2>/dev/null || echo "uname not available"
    echo ""
    echo "--- CPU ---"
    wmic cpu get Name,NumberOfCores,NumberOfLogicalProcessors /format:list 2>/dev/null || lscpu 2>/dev/null || echo "CPU info not available"
    echo ""
    echo "--- Memory ---"
    wmic computersystem get TotalPhysicalMemory /format:list 2>/dev/null || free -h 2>/dev/null || echo "Memory info not available"
    echo ""
    echo "--- GPU ---"
    nvidia-smi 2>/dev/null || echo "nvidia-smi not available / no NVIDIA GPU"
    echo ""
    echo "--- CUDA ---"
    nvcc --version 2>/dev/null || echo "nvcc not available / no CUDA toolkit"
    echo ""
    echo "--- Compiler ---"
    g++ --version 2>/dev/null || echo "g++ not available"
    echo ""
    echo "--- Python ---"
    python --version 2>/dev/null || python3 --version 2>/dev/null || echo "Python not available"
    echo ""
    echo "--- OpenMP ---"
    echo "OpenMP support tested at compile time"
} > proof/environment.txt

echo "  Environment info saved to proof/environment.txt"

# --------------------------------------------------
# 2. Build
# --------------------------------------------------
echo ""
echo "[2/6] Building project..."

# Determine g++ path
GXX=g++
which g++ 2>/dev/null || {
    for p in /d/VSCode/mingw64/bin/g++.exe; do
        if [ -x "$p" ]; then GXX="$p"; break; fi
    done
}

# Determine make command
MAKE_CMD=make
which make 2>/dev/null || MAKE_CMD=mingw32-make

# Determine nvcc path
NVCC=nvcc
which nvcc 2>/dev/null || {
    for p in "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4/bin/nvcc.exe" \
             "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe" \
             "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2/bin/nvcc.exe"; do
        if [ -x "$p" ]; then NVCC="$p"; break; fi
    done
}

echo "  Using CXX=$GXX  NVCC=$NVCC  MAKE=$MAKE_CMD"

if $MAKE_CMD CXX="$GXX" NVCC="$NVCC" clean 2>&1 | tee proof/build_log.txt; then
    echo "  Clean successful"
fi

if $MAKE_CMD CXX="$GXX" NVCC="$NVCC" 2>&1 | tee -a proof/build_log.txt; then
    echo "  Build successful"
else
    echo "  Build FAILED! Trying CPU-only fallback..."
    $GXX -O3 -std=c++14 -fopenmp -Iinclude \
        src/main.cpp src/cpu_gemm.cpp src/openmp_gemm.cpp \
        -o bin/gemm_benchmark 2>&1 | tee -a proof/build_log.txt
    if [ $? -ne 0 ]; then
        echo "  FATAL: CPU-only build also failed!"
        exit 1
    fi
    echo "  CPU-only build successful"
fi

# --------------------------------------------------
# 3. Run benchmarks
# --------------------------------------------------
echo ""
echo "[3/6] Running benchmarks..."

./bin/gemm_benchmark 2>&1 | tee proof/run_all_output.txt

echo "  Benchmarks complete"

# --------------------------------------------------
# 4. Generate figures
# --------------------------------------------------
echo ""
echo "[4/6] Generating figures..."

PY="/c/Users/l/AppData/Local/Programs/Python/Python312/python.exe"
if [ ! -x "$PY" ]; then
    PY=python
    which python3 2>/dev/null && PY=python3
fi

if $PY scripts/plot_results.py 2>&1 | tee -a proof/run_all_output.txt; then
    echo "  Figures generated successfully"
else
    echo "  WARNING: Figure generation failed"
fi

# --------------------------------------------------
# 5. Copy report template
# --------------------------------------------------
echo ""
echo "[5/6] Preparing report..."

if [ -f "docs/report_template.md" ]; then
    echo "  Report template exists"
else
    touch docs/report_template.md
fi

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------
echo ""
echo "[6/6] Summary"
echo "============================================"
echo " Results:"
echo "   results/gemm_results.csv"
echo "   results/memory_results.csv"
echo "   results/figures/*.png"
echo ""
echo " Proof:"
echo "   proof/environment.txt"
echo "   proof/build_log.txt"
echo "   proof/run_all_output.txt"
echo "============================================"
