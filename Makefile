# GEMM Microbenchmark Makefile
# Supports CPU-only and full CUDA builds on Windows (MinGW) and Linux

CXX ?= g++
NVCC ?= nvcc

CXXFLAGS = -O3 -std=c++14 -Wall
LDFLAGS =

# Detect CUDA
HAS_CUDA := $(shell $(NVCC) --version >/dev/null 2>&1 && echo yes)

ifeq ($(HAS_CUDA),yes)
DEFINES = -DUSE_CUDA
# Try common CUDA paths
CUDA_PATH ?= $(shell ls -d "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v"* 2>/dev/null | head -1)
CUDA_INC  = -I"$(CUDA_PATH)/include"
CUDA_LIB  = -L"$(CUDA_PATH)/lib/x64" -lcublas -lcudart
endif

SRC_DIR = src
INC_DIR = include
BIN_DIR = bin
RES_DIR = results

CPU_SRCS = $(SRC_DIR)/main.cpp $(SRC_DIR)/cpu_gemm.cpp $(SRC_DIR)/openmp_gemm.cpp
CUDA_SRCS = $(SRC_DIR)/cuda_gemm.cu $(SRC_DIR)/cublas_gemm.cu $(SRC_DIR)/memory_benchmark.cu

.PHONY: all clean run

all: dirs $(BIN_DIR)/gemm_benchmark

dirs:
	@mkdir -p $(BIN_DIR) $(RES_DIR) $(RES_DIR)/figures proof

# CPU-only build
ifeq ($(HAS_CUDA),yes)
$(BIN_DIR)/gemm_benchmark: $(CPU_SRCS) $(CUDA_SRCS) $(INC_DIR)/timer.h $(INC_DIR)/utils.h
	$(NVCC) -O3 -std=c++14 -use_fast_math $(DEFINES) -Xcompiler -fopenmp -I$(INC_DIR) $(CUDA_INC) -o $@ $(CPU_SRCS) $(CUDA_SRCS) $(CUDA_LIB) -lomp
else
$(BIN_DIR)/gemm_benchmark: $(CPU_SRCS) $(INC_DIR)/timer.h $(INC_DIR)/utils.h
	$(CXX) $(CXXFLAGS) -fopenmp -I$(INC_DIR) -o $@ $(CPU_SRCS) -lomp
endif

run: $(BIN_DIR)/gemm_benchmark
	./$(BIN_DIR)/gemm_benchmark

clean:
	rm -rf $(BIN_DIR) $(RES_DIR)/*.csv $(RES_DIR)/*.bin $(RES_DIR)/figures/*.png proof/*.txt
