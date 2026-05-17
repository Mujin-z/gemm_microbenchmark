#include <cstdio>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// Naive GEMM kernel: each thread computes one element of C
__global__ void naive_gemm_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Tiled GEMM kernel using shared memory
template<int TILE_SIZE>
__global__ void tiled_gemm_kernel(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;

        // Load tile of A
        if (row < N && a_col < N)
            As[threadIdx.y][threadIdx.x] = A[row * N + a_col];
        else
            As[threadIdx.y][threadIdx.x] = 0.0f;

        // Load tile of B
        if (b_row < N && col < N)
            Bs[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        else
            Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

extern "C" void cuda_naive_gemm(const float* d_A, const float* d_B, float* d_C, int N,
                                int bx, int by, float* time_ms, float* time_std,
                                int warmup, int repeat) {
    dim3 block(bx, by);
    dim3 grid((N + bx - 1) / bx, (N + by - 1) / by);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Warmup
    for (int i = 0; i < warmup; i++) {
        naive_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
    }
    cudaDeviceSynchronize();

    // Timed runs
    std::vector<float> times(repeat);
    for (int i = 0; i < repeat; i++) {
        cudaEventRecord(start);
        naive_gemm_kernel<<<grid, block>>>(d_A, d_B, d_C, N);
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

// Helper for tiled GEMM dispatch
template<int TS>
void run_tiled(const float* d_A, const float* d_B, float* d_C, int N,
               float* time_ms, float* time_std, int warmup, int repeat) {
    dim3 block(TS, TS);
    dim3 grid((N + TS - 1) / TS, (N + TS - 1) / TS);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < warmup; i++) {
        tiled_gemm_kernel<TS><<<grid, block>>>(d_A, d_B, d_C, N);
    }
    cudaDeviceSynchronize();

    std::vector<float> times(repeat);
    for (int i = 0; i < repeat; i++) {
        cudaEventRecord(start);
        tiled_gemm_kernel<TS><<<grid, block>>>(d_A, d_B, d_C, N);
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

extern "C" void cuda_tiled_gemm(const float* d_A, const float* d_B, float* d_C, int N,
                                int tile_size, int bx, int by, float* time_ms, float* time_std,
                                int warmup, int repeat, bool* supported) {
    // Check maxThreadsPerBlock
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (tile_size * tile_size > prop.maxThreadsPerBlock) {
        *supported = false;
        return;
    }
    *supported = true;

    if (tile_size == 8) {
        run_tiled<8>(d_A, d_B, d_C, N, time_ms, time_std, warmup, repeat);
    } else if (tile_size == 16) {
        run_tiled<16>(d_A, d_B, d_C, N, time_ms, time_std, warmup, repeat);
    } else if (tile_size == 32) {
        run_tiled<32>(d_A, d_B, d_C, N, time_ms, time_std, warmup, repeat);
    }
}

extern "C" void cuda_alloc_copy(const float* h_A, const float* h_B, float* h_C,
                                float** d_A, float** d_B, float** d_C, int N) {
    size_t bytes = (size_t)N * N * sizeof(float);

    cudaMalloc(d_A, bytes);
    cudaMalloc(d_B, bytes);
    cudaMalloc(d_C, bytes);
    cudaMemcpy(*d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(*d_B, h_B, bytes, cudaMemcpyHostToDevice);
    cudaMemset(*d_C, 0, bytes);
}

extern "C" void cuda_free_all(float* d_A, float* d_B, float* d_C) {
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
}

extern "C" void cuda_copy_d2h(const float* d_C, float* h_C, int N) {
    size_t bytes = (size_t)N * N * sizeof(float);
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);
}
