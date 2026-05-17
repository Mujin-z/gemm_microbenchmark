#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// Vector Add kernel: C[i] = A[i] + B[i]
__global__ void vector_add_kernel(const float* A, const float* B, float* C, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

// Stride Add kernel: C[i*stride] = A[i*stride] + B[i*stride]
__global__ void stride_add_kernel(const float* A, const float* B, float* C, int N, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i * stride;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void cuda_vector_add(const float* d_A, const float* d_B, float* d_C, int N,
                                int block_size, float* time_ms, float* time_std,
                                int warmup, int repeat) {
    int num_blocks = (N + block_size - 1) / block_size;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < warmup; i++) {
        vector_add_kernel<<<num_blocks, block_size>>>(d_A, d_B, d_C, N);
    }
    cudaDeviceSynchronize();

    std::vector<float> times(repeat);
    for (int i = 0; i < repeat; i++) {
        cudaEventRecord(start);
        vector_add_kernel<<<num_blocks, block_size>>>(d_A, d_B, d_C, N);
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
}

extern "C" void cuda_stride_add(const float* d_A, const float* d_B, float* d_C, int N,
                                int stride, int block_size, float* time_ms, float* time_std,
                                int warmup, int repeat) {
    int num_accessed = (N + stride - 1) / stride;
    int num_blocks = (num_accessed + block_size - 1) / block_size;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < warmup; i++) {
        stride_add_kernel<<<num_blocks, block_size>>>(d_A, d_B, d_C, N, stride);
    }
    cudaDeviceSynchronize();

    std::vector<float> times(repeat);
    for (int i = 0; i < repeat; i++) {
        cudaEventRecord(start);
        stride_add_kernel<<<num_blocks, block_size>>>(d_A, d_B, d_C, N, stride);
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
}
