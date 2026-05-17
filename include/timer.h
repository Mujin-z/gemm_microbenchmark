#pragma once

#include <chrono>

class CpuTimer {
public:
    void start() { start_ = std::chrono::high_resolution_clock::now(); }
    void stop()  { stop_  = std::chrono::high_resolution_clock::now(); }

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(stop_ - start_).count();
    }
    double elapsed_sec() const { return elapsed_ms() / 1000.0; }

private:
    std::chrono::high_resolution_clock::time_point start_, stop_;
};
