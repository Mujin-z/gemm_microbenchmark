#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <numeric>

#include "timer.h"
#include "utils.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

// Forward declarations
void cpu_serial_gemm(const float* A, const float* B, float* C, int N);
void openmp_gemm(const float* A, const float* B, float* C, int N, int num_threads);

#ifdef USE_CUDA
extern "C" void cuda_naive_gemm(const float* d_A, const float* d_B, float* d_C, int N,
                                int bx, int by, float* time_ms, float* time_std,
                                int warmup, int repeat);
extern "C" void cuda_tiled_gemm(const float* d_A, const float* d_B, float* d_C, int N,
                                int tile_size, int bx, int by, float* time_ms, float* time_std,
                                int warmup, int repeat, bool* supported);
extern "C" void cublas_sgemm(const float* d_A, const float* d_B, float* d_C, int N,
                             float* time_ms, float* time_std, int warmup, int repeat,
                             bool* available);
extern "C" void cuda_alloc_copy(const float* h_A, const float* h_B, float* h_C,
                                float** d_A, float** d_B, float** d_C, int N);
extern "C" void cuda_free_all(float* d_A, float* d_B, float* d_C);
extern "C" void cuda_copy_d2h(const float* d_C, float* h_C, int N);
extern "C" void cuda_vector_add(const float* d_A, const float* d_B, float* d_C, int N,
                                int block_size, float* time_ms, float* time_std,
                                int warmup, int repeat);
extern "C" void cuda_stride_add(const float* d_A, const float* d_B, float* d_C, int N,
                                int stride, int block_size, float* time_ms, float* time_std,
                                int warmup, int repeat);
#endif

static const int WARMUP = 3;
static const int REPEAT = 10;
static const int SIZES[] = {256, 512, 1024, 2048};
static const int NUM_SIZES = 4;
static const int OMP_THREADS[] = {1, 2, 4, 8, 16};
static const int NUM_OMP = 5;
static const int BLOCK_X[] = {8, 16, 32, 32};
static const int BLOCK_Y[] = {8, 16, 8, 16};
static const int NUM_BLOCKS = 4;
static const int TILE_SIZES[] = {8, 16, 32};
static const int NUM_TILES = 3;
static const int STRIDES[] = {1, 2, 4, 8, 16, 32};
static const int NUM_STRIDES = 6;

static void write_gemm_csv(const std::string& path, const std::vector<std::string>& rows) {
    std::ofstream f(path);
    f << "benchmark,version,N,threads,block_x,block_y,tile_size,"
      << "time_ms,time_std_ms,gflops,speedup,relative_to_cublas,"
      << "max_abs_error,pass,note\n";
    for (auto& r : rows) f << r << "\n";
}

static void write_mem_csv(const std::string& path, const std::vector<std::string>& rows) {
    std::ofstream f(path);
    f << "benchmark,version,elements,stride,block_size,"
      << "time_ms,time_std_ms,bandwidth_gbs,max_abs_error,pass,note\n";
    for (auto& r : rows) f << r << "\n";
}

int main(int argc, char** argv) {
    printf("=== GEMM Microbenchmark ===\n"); fflush(stdout);

    std::vector<std::string> gemm_rows, mem_rows;
    double serial_time[NUM_SIZES] = {};

#ifdef USE_CUDA
    int cuda_device_count = 0;
    cudaGetDeviceCount(&cuda_device_count);
    bool has_cuda = (cuda_device_count > 0);
    if (has_cuda) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        printf("CUDA GPU: %s (%d SMs, %d threads/block, %.0f MB)\n",
               prop.name, prop.multiProcessorCount, prop.maxThreadsPerBlock,
               prop.totalGlobalMem / (1024.0*1024.0));
    } else {
        printf("No CUDA GPU available.\n");
    }
#else
    bool has_cuda = false;
    printf("Compiled without CUDA support.\n");
#endif
    fflush(stdout);

    // ==================================================================
    // 1. CPU Serial GEMM
    // ==================================================================
    printf("\n--- CPU Serial GEMM ---\n"); fflush(stdout);
    for (int si = 0; si < NUM_SIZES; si++) {
        int N = SIZES[si];
        int warmup = (N >= 2048) ? 1 : WARMUP;
        int repeat = (N >= 2048) ? 5 : REPEAT;

        printf("  N=%4d (warmup=%d, repeat=%d) ... ", N, warmup, repeat);
        fflush(stdout);

        std::vector<float> A(N*N), B(N*N), C(N*N);
        init_matrix(A.data(), N, 2026);
        init_matrix(B.data(), N, 2027);

        for (int w = 0; w < warmup; w++) {
            zero_matrix(C.data(), N);
            cpu_serial_gemm(A.data(), B.data(), C.data(), N);
        }

        std::vector<double> times(repeat);
        for (int r = 0; r < repeat; r++) {
            zero_matrix(C.data(), N);
            CpuTimer t; t.start();
            cpu_serial_gemm(A.data(), B.data(), C.data(), N);
            t.stop();
            times[r] = t.elapsed_ms();
        }

        double mean = compute_mean(times);
        double stddev = compute_stddev(times);
        double gflops = compute_gflops(N, mean / 1000.0);
        serial_time[si] = mean;

        std::ostringstream row;
        row << std::fixed << std::setprecision(2);
        row << "gemm,cpu_serial," << N << ",1,,,,"
            << mean << "," << stddev << ","
            << gflops << ",1.0,,0.00,true,";
        gemm_rows.push_back(row.str());

        printf("time=%8.2f ms  gflops=%7.2f\n", mean, gflops); fflush(stdout);

        // Save reference
        std::string ref_path = "results/ref_N" + std::to_string(N) + ".bin";
        std::ofstream rf(ref_path, std::ios::binary);
        rf.write(reinterpret_cast<char*>(C.data()), N*N*sizeof(float));
        rf.close();
    }

    // ==================================================================
    // 2. OpenMP GEMM
    // ==================================================================
    printf("\n--- OpenMP GEMM ---\n"); fflush(stdout);
    for (int si = 0; si < NUM_SIZES; si++) {
        int N = SIZES[si];
        int warmup = (N >= 2048) ? 1 : WARMUP;
        int repeat = (N >= 2048) ? 5 : REPEAT;

        std::vector<float> A(N*N), B(N*N), C(N*N), C_ref(N*N);
        init_matrix(A.data(), N, 2026);
        init_matrix(B.data(), N, 2027);

        std::string ref_path = "results/ref_N" + std::to_string(N) + ".bin";
        std::ifstream rf(ref_path, std::ios::binary);
        if (!rf) { fprintf(stderr, "  ERROR: no ref for N=%d\n", N); continue; }
        rf.read(reinterpret_cast<char*>(C_ref.data()), N*N*sizeof(float));
        rf.close();

        for (int ti = 0; ti < NUM_OMP; ti++) {
            int nt = OMP_THREADS[ti];
            printf("  N=%4d  threads=%2d ... ", N, nt); fflush(stdout);

            for (int w = 0; w < warmup; w++) {
                zero_matrix(C.data(), N);
                openmp_gemm(A.data(), B.data(), C.data(), N, nt);
            }

            std::vector<double> times(repeat);
            for (int r = 0; r < repeat; r++) {
                zero_matrix(C.data(), N);
                CpuTimer t; t.start();
                openmp_gemm(A.data(), B.data(), C.data(), N, nt);
                t.stop();
                times[r] = t.elapsed_ms();
            }

            double mean = compute_mean(times);
            double stddev = compute_stddev(times);
            float err = max_abs_error(C.data(), C_ref.data(), N);
            double gflops = compute_gflops(N, mean / 1000.0);
            double speedup = serial_time[si] / mean;

            std::ostringstream row;
            row << std::fixed << std::setprecision(2);
            row << "gemm,openmp," << N << "," << nt << ",,,,"
                << mean << "," << stddev << ","
                << gflops << "," << speedup << ",,"
                << std::setprecision(6) << (double)err << std::setprecision(2) << ","
                << (err <= 1e-2f ? "true" : "false") << ",";
            gemm_rows.push_back(row.str());

            printf("time=%8.2f ms  gflops=%7.2f  speedup=%5.2f  err=%.6f\n",
                   mean, gflops, speedup, err); fflush(stdout);
        }
    }

#ifdef USE_CUDA
    if (has_cuda) {
        // ==============================================================
        // 3. CUDA naive GEMM - block size sweep
        // ==============================================================
        printf("\n--- CUDA Naive GEMM ---\n"); fflush(stdout);
        for (int si = 0; si < NUM_SIZES; si++) {
            int N = SIZES[si];
            std::vector<float> A(N*N), B(N*N), C(N*N), C_ref(N*N);
            init_matrix(A.data(), N, 2026);
            init_matrix(B.data(), N, 2027);

            std::string ref_path = "results/ref_N" + std::to_string(N) + ".bin";
            std::ifstream rf(ref_path, std::ios::binary);
            if (!rf) { fprintf(stderr, "  ERROR: no ref for N=%d\n", N); continue; }
            rf.read(reinterpret_cast<char*>(C_ref.data()), N*N*sizeof(float));
            rf.close();

            float *d_A, *d_B, *d_C;
            cuda_alloc_copy(A.data(), B.data(), C.data(), &d_A, &d_B, &d_C, N);

            for (int bi = 0; bi < NUM_BLOCKS; bi++) {
                int bx = BLOCK_X[bi], by = BLOCK_Y[bi];
                printf("  N=%4d  block=%dx%d ... ", N, bx, by); fflush(stdout);

                float time_ms, time_std;
                cuda_naive_gemm(d_A, d_B, d_C, N, bx, by, &time_ms, &time_std, WARMUP, REPEAT);

                cuda_copy_d2h(d_C, C.data(), N);
                float err = max_abs_error(C.data(), C_ref.data(), N);
                double gflops = compute_gflops(N, time_ms / 1000.0);
                double speedup = serial_time[si] / time_ms;

                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "gemm,cuda_naive," << N << ",," << bx << "," << by << ",,"
                    << time_ms << "," << time_std << ","
                    << gflops << "," << speedup << ",,"
                    << std::setprecision(6) << (double)err << std::setprecision(2) << ","
                    << (err <= 1e-2f ? "true" : "false") << ",kernel_only";
                gemm_rows.push_back(row.str());

                printf("time=%8.2f ms  gflops=%7.2f  speedup=%6.1f  err=%.6f\n",
                       time_ms, gflops, speedup, err); fflush(stdout);
            }

            // ==============================================================
            // 4. CUDA tiled GEMM - tile size sweep
            // ==============================================================
            printf("\n--- CUDA Tiled GEMM (N=%d) ---\n", N); fflush(stdout);
            for (int tsi = 0; tsi < NUM_TILES; tsi++) {
                int ts = TILE_SIZES[tsi];
                printf("  N=%4d  tile=%d ... ", N, ts); fflush(stdout);

                bool supported;
                float time_ms = 0, time_std = 0;
                cuda_tiled_gemm(d_A, d_B, d_C, N, ts, ts, ts, &time_ms, &time_std,
                                WARMUP, REPEAT, &supported);

                if (!supported) {
                    std::ostringstream row;
                    row << std::fixed << std::setprecision(2);
                    row << "gemm,cuda_tiled," << N << ",," << ts << "," << ts << "," << ts << ","
                        << "0,0,0,0,,0,false,skipped:tile_" << ts << "x" << ts
                        << "_exceeds_maxThreadsPerBlock";
                    gemm_rows.push_back(row.str());
                    printf("SKIPPED (exceeds maxThreadsPerBlock)\n"); fflush(stdout);
                    continue;
                }

                cuda_copy_d2h(d_C, C.data(), N);
                float err = max_abs_error(C.data(), C_ref.data(), N);
                double gflops = compute_gflops(N, time_ms / 1000.0);
                double speedup = serial_time[si] / time_ms;

                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "gemm,cuda_tiled," << N << ",," << ts << "," << ts << "," << ts << ","
                    << time_ms << "," << time_std << ","
                    << gflops << "," << speedup << ",,"
                    << std::setprecision(6) << (double)err << std::setprecision(2) << ","
                    << (err <= 1e-2f ? "true" : "false") << ",kernel_only";
                gemm_rows.push_back(row.str());

                printf("time=%8.2f ms  gflops=%7.2f  speedup=%6.1f  err=%.6f\n",
                       time_ms, gflops, speedup, err); fflush(stdout);
            }

            // ==============================================================
            // 5. cuBLAS SGEMM
            // ==============================================================
            printf("\n--- cuBLAS SGEMM (N=%d) ---\n", N); fflush(stdout);
            {
                bool available;
                float time_ms, time_std;
                cublas_sgemm(d_A, d_B, d_C, N, &time_ms, &time_std, WARMUP, REPEAT, &available);

                if (!available) {
                    std::ostringstream row;
                    row << std::fixed << std::setprecision(2);
                    row << "gemm,cublas," << N << ",,,,,"
                        << "0,0,0,0,,0,false,skipped:cuBLAS_not_available";
                    gemm_rows.push_back(row.str());
                    printf("  cuBLAS not available\n"); fflush(stdout);
                } else {
                    cuda_copy_d2h(d_C, C.data(), N);
                    float err = max_abs_error(C.data(), C_ref.data(), N);
                    double gflops = compute_gflops(N, time_ms / 1000.0);
                    double speedup = serial_time[si] / time_ms;

                    std::ostringstream row;
                    row << std::fixed << std::setprecision(2);
                    row << "gemm,cublas," << N << ",,,,,"
                        << time_ms << "," << time_std << ","
                        << gflops << "," << speedup << ",100.00,"
                        << std::setprecision(6) << (double)err << std::setprecision(2) << ","
                        << (err <= 1e-2f ? "true" : "false") << ",kernel_only";
                    gemm_rows.push_back(row.str());

                    printf("  time=%8.2f ms  gflops=%7.2f  speedup=%6.1f  err=%.6f\n",
                           time_ms, gflops, speedup, err); fflush(stdout);
                }
            }

            cuda_free_all(d_A, d_B, d_C);
        }

        // ==============================================================
        // 6. Compute relative_to_cublas
        // ==============================================================
        // Post-process: fill relative_to_cublas for all CUDA rows
        // CSV header: benchmark(0),version(1),N(2),threads(3),block_x(4),block_y(5),tile_size(6),time_ms(7),time_std_ms(8),gflops(9),speedup(10),relative_to_cublas(11),max_abs_error(12),pass(13),note(14)
        for (auto& row : gemm_rows) {
            std::istringstream iss(row);
            std::string token;
            std::vector<std::string> fields;
            while (std::getline(iss, token, ',')) fields.push_back(token);
            if (fields.size() >= 15 && fields[1] != "cublas" && fields[1] != "cpu_serial" && fields[1] != "openmp") {
                int N_val = std::stoi(fields[2]);
                double gflops_val = std::stod(fields[9]);
                for (auto& row2 : gemm_rows) {
                    std::istringstream iss2(row2);
                    std::vector<std::string> f2;
                    while (std::getline(iss2, token, ',')) f2.push_back(token);
                    if (f2.size() >= 15 && f2[1] == "cublas" && std::stoi(f2[2]) == N_val) {
                        double cublas_gf = std::stod(f2[9]);
                        if (cublas_gf > 0) {
                            double rel = gflops_val / cublas_gf * 100.0;
                            // Replace field 11 (relative_to_cublas)
                            size_t pos = 0;
                            for (int i = 0; i < 11; i++) {
                                pos = row.find(',', pos) + 1;
                            }
                            size_t end = row.find(',', pos);
                            row = row.substr(0, pos) + std::to_string(rel) + row.substr(end);
                        }
                        break;
                    }
                }
            }
        }

        // ==============================================================
        // 7. Vector Add Benchmark
        // ==============================================================
        printf("\n--- Vector Add Benchmark ---\n"); fflush(stdout);
        {
            long long N_vec = 64LL * 1024 * 1024; // 64M elements
            std::vector<float> A_vec(N_vec), B_vec(N_vec), C_vec(N_vec);
            init_vector(A_vec.data(), N_vec, 2026);
            init_vector(B_vec.data(), N_vec, 2027);
            zero_vector(C_vec.data(), N_vec);

            float *d_A, *d_B, *d_C;
            cudaMalloc(&d_A, N_vec * sizeof(float));
            cudaMalloc(&d_B, N_vec * sizeof(float));
            cudaMalloc(&d_C, N_vec * sizeof(float));
            cudaMemcpy(d_A, A_vec.data(), N_vec * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_B, B_vec.data(), N_vec * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemset(d_C, 0, N_vec * sizeof(float));

            int block_sz = 256;
            float time_ms, time_std;
            cuda_vector_add(d_A, d_B, d_C, N_vec, block_sz, &time_ms, &time_std, WARMUP, REPEAT);

            cudaMemcpy(C_vec.data(), d_C, N_vec * sizeof(float), cudaMemcpyDeviceToHost);

            // Verify: C[i] should be A[i]+B[i]
            std::vector<float> C_ref_vec(N_vec);
            for (long long i = 0; i < N_vec; i++) C_ref_vec[i] = A_vec[i] + B_vec[i];
            float err = max_abs_error_vec(C_vec.data(), C_ref_vec.data(), N_vec);
            double bw = 3.0 * N_vec * sizeof(float) / (time_ms / 1000.0) / 1e9;

            std::ostringstream row;
            row << std::fixed << std::setprecision(2);
            row << "memory,vector_add," << N_vec << ",1," << block_sz << ","
                << time_ms << "," << time_std << ","
                << bw << "," << std::setprecision(6) << (double)err << std::setprecision(2) << ","
                << (err <= 1e-2f ? "true" : "false") << ",kernel_only";
            mem_rows.push_back(row.str());

            printf("  N=%lld  time=%.2f ms  BW=%.1f GB/s  err=%.6f\n",
                   N_vec, time_ms, bw, err); fflush(stdout);

            // ==============================================================
            // 8. Stride Access Benchmark
            // ==============================================================
            printf("\n--- Stride Access Benchmark ---\n"); fflush(stdout);
            for (int si = 0; si < NUM_STRIDES; si++) {
                int stride = STRIDES[si];
                printf("  stride=%2d ... ", stride); fflush(stdout);

                float s_time_ms, s_time_std;
                cuda_stride_add(d_A, d_B, d_C, N_vec, stride, block_sz,
                                &s_time_ms, &s_time_std, WARMUP, REPEAT);

                cudaMemcpy(C_vec.data(), d_C, N_vec * sizeof(float), cudaMemcpyDeviceToHost);

                // Verify
                float max_err = 0.0f;
                long long num_accessed = (N_vec + stride - 1) / stride;
                for (long long i = 0; i < num_accessed; i++) {
                    long long idx = i * stride;
                    if (idx < N_vec) {
                        float expected = A_vec[idx] + B_vec[idx];
                        float d = fabsf(C_vec[idx] - expected);
                        if (d > max_err) max_err = d;
                    }
                }
                double s_bw = 3.0 * num_accessed * sizeof(float) / (s_time_ms / 1000.0) / 1e9;

                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "memory,stride_add," << N_vec << "," << stride << "," << block_sz << ","
                    << s_time_ms << "," << s_time_std << ","
                    << s_bw << "," << (double)max_err << ","
                    << (max_err <= 1e-2f ? "true" : "false") << ",effective_bandwidth";
                mem_rows.push_back(row.str());

                printf("time=%.2f ms  BW=%.1f GB/s  err=%.6f\n", s_time_ms, s_bw, max_err);
                fflush(stdout);
            }

            cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        }
    } else // !has_cuda
#endif
    {
        // CUDA/cuBLAS not available - add placeholder rows
        printf("\n--- CUDA/cuBLAS: SKIPPED (no CUDA support) ---\n"); fflush(stdout);
        for (int si = 0; si < NUM_SIZES; si++) {
            int N = SIZES[si];
            for (int bi = 0; bi < NUM_BLOCKS; bi++) {
                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "gemm,cuda_naive," << N << ",," << BLOCK_X[bi] << "," << BLOCK_Y[bi] << ",,"
                    << "0,0,0,0,,0,false,skipped:CUDA_not_available";
                gemm_rows.push_back(row.str());
            }
            for (int tsi = 0; tsi < NUM_TILES; tsi++) {
                int ts = TILE_SIZES[tsi];
                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "gemm,cuda_tiled," << N << ",," << ts << "," << ts << "," << ts << ","
                    << "0,0,0,0,,0,false,skipped:CUDA_not_available";
                gemm_rows.push_back(row.str());
            }
            {
                std::ostringstream row;
                row << std::fixed << std::setprecision(2);
                row << "gemm,cublas," << N << ",,,,,"
                    << "0,0,0,0,,0,false,skipped:cuBLAS_not_available";
                gemm_rows.push_back(row.str());
            }
        }

        // Memory benchmark placeholders
        {
            long long N_vec = 64LL * 1024 * 1024;
            {
                std::ostringstream row;
                row << "memory,vector_add," << N_vec << ",1,256,"
                    << "0,0,0,0,false,skipped:CUDA_not_available";
                mem_rows.push_back(row.str());
            }
            for (int si = 0; si < NUM_STRIDES; si++) {
                std::ostringstream row;
                row << "memory,stride_add," << N_vec << "," << STRIDES[si] << ",256,"
                    << "0,0,0,0,false,skipped:CUDA_not_available";
                mem_rows.push_back(row.str());
            }
        }
    }

    // Write CSV
    write_gemm_csv("results/gemm_results.csv", gemm_rows);
    write_mem_csv("results/memory_results.csv", mem_rows);
    printf("\nResults written to results/gemm_results.csv and results/memory_results.csv\n");
    fflush(stdout);

    return 0;
}
