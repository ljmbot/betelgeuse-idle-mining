#include "scramble.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "scramble: %s: %s\n", what, cudaGetErrorString(e));
    }
}

} // namespace

ScrambleWorker::~ScrambleWorker() {
    if (running_) {
        stop_and_free();
    }
}

bool ScrambleWorker::start(size_t bytes) {
    if (running_ || bytes == 0) return false;
    bytes_ = bytes;
    const size_t chunk = (bytes + 4) / 5; // 4 x 512 MiB + 1 x 256 MiB at 2304
    for (int i = 0; i < 5; ++i) {
        const size_t n = i < 4 ? chunk : bytes - 4 * chunk;
        if (n == 0) continue;
        if (cudaMalloc(&bufs_[i], n) != cudaSuccess) {
            for (int j = 0; j < i; ++j) cudaFree(bufs_[j]);
            return false;
        }
    }
    if (cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t *>(&stream_), cudaStreamNonBlocking) != cudaSuccess) {
        for (int j = 0; j < 5; ++j) if (bufs_[j]) cudaFree(bufs_[j]);
        return false;
    }
    stop_.store(false);
    running_ = true;
    thread_ = std::thread([this]() { run(); });
    return true;
}

void ScrambleWorker::run() {
    auto * stream = reinterpret_cast<cudaStream_t>(stream_);
    unsigned pattern = 0xA5A5A5A5u;
    while (!stop_.load()) {
        for (int i = 0; i < 5; ++i) {
            if (!bufs_[i]) continue;
            const size_t n = i < 4 ? (bytes_ + 4) / 5 : bytes_ - 4 * ((bytes_ + 4) / 5);
            for (size_t off = 0; off < n; off += 4 * 1024 * 1024) {
                const size_t take = std::min<size_t>(n - off, 4 * 1024 * 1024);
                check(cudaMemsetAsync(static_cast<char *>(bufs_[i]) + off, pattern, take, stream), "memset");
            }
        }
        ++pattern;
    }
}

double ScrambleWorker::stop_and_free() {
    if (!running_) return 0.0;
    const double t0 = now_ms();
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
    check(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_)), "stream sync");
    cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_));
    stream_ = nullptr;
    for (int i = 0; i < 5; ++i) {
        if (bufs_[i]) {
            cudaFree(bufs_[i]);
            bufs_[i] = nullptr;
        }
    }
    running_ = false;
    return now_ms() - t0;
}
