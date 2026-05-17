#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

extern "C" void cublas_sgemm(const float* d_A, const float* d_B, float* d_C, int N,
                             float* time_ms, float* time_std, int warmup, int repeat,
                             bool* available) {
    cublasHandle_t handle;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        *available = false;
        return;
    }
    *available = true;

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // cuBLAS assumes column-major. For row-major C = A * B:
    // Row-major A is col-major A^T, row-major B is col-major B^T
    // We want C = A_row * B_row (row-major)
    // In col-major: C^T = B^T * A^T
    // So cublasSgemm with A=d_B, B=d_A computes B^T * A^T = C^T in col-major
    // which is C in row-major, stored in d_C.
    // cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta, d_C, N);

    // Warmup
    for (int i = 0; i < warmup; i++) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                    &alpha, d_B, N, d_A, N, &beta, d_C, N);
    }
    cudaDeviceSynchronize();

    // Timed runs
    std::vector<float> times(repeat);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < repeat; i++) {
        cudaEventRecord(start);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                    &alpha, d_B, N, d_A, N, &beta, d_C, N);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        times[i] = ms;
    }

    float mean = 0;
    for (auto& t : times) mean += t;
    mean /= repeat;
    float sq_sum = 0;
    for (auto& t : times) sq_sum += (t - mean) * (t - mean);
    *time_ms = mean;
    *time_std = sqrtf(sq_sum / repeat);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cublasDestroy(handle);
}
