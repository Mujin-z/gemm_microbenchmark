@echo off
setlocal

set PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\bin;%PATH%
set INCLUDE=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\include;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\ucrt;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\shared;C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\um
set LIB=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\lib\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\ucrt\x64;C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0\um\x64

cd /d D:\Projects\claude\gemm_homework\gemm_microbenchmark

if exist bin\gemm_benchmark.exe del bin\gemm_benchmark.exe

echo Building with nvcc + MSVC cl.exe...
nvcc -O3 -std=c++14 -use_fast_math -DUSE_CUDA -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -allow-unsupported-compiler -Xcompiler "/openmp" -Iinclude -I"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\include" src\main.cpp src\cpu_gemm.cpp src\openmp_gemm.cpp src\cuda_gemm.cu src\cublas_gemm.cu src\memory_benchmark.cu -L"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.6\lib\x64" -lcublas -lcudart -o bin\gemm_benchmark.exe

if %ERRORLEVEL% EQU 0 (
    echo BUILD SUCCESS
    dir bin\gemm_benchmark.exe
) else (
    echo BUILD FAILED with error %ERRORLEVEL%
)
