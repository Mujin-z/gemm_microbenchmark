#pragma once

#include <cstdint>
#include <cmath>
#include <random>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>

inline void init_matrix(float* m, int N, unsigned int seed = 2026) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < N * N; i++) {
        m[i] = dist(gen);
    }
}

inline void init_vector(float* v, int N, unsigned int seed = 2026) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < N; i++) {
        v[i] = dist(gen);
    }
}

inline void zero_matrix(float* m, int N) {
    for (int i = 0; i < N * N; i++) m[i] = 0.0f;
}

inline void zero_vector(float* v, int N) {
    for (int i = 0; i < N; i++) v[i] = 0.0f;
}

inline float max_abs_error(const float* a, const float* b, int N) {
    float err = 0.0f;
    for (int i = 0; i < N * N; i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > err) err = d;
    }
    return err;
}

inline float max_abs_error_vec(const float* a, const float* b, int N) {
    float err = 0.0f;
    for (int i = 0; i < N; i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > err) err = d;
    }
    return err;
}

inline double compute_gflops(int N, double time_sec) {
    double flops = 2.0 * (double)N * (double)N * (double)N;
    return flops / time_sec / 1e9;
}

inline double compute_mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

inline double compute_stddev(const std::vector<double>& v) {
    double mean = compute_mean(v);
    double sq_sum = 0;
    for (auto& x : v) sq_sum += (x - mean) * (x - mean);
    return std::sqrt(sq_sum / v.size());
}
