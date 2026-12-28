#pragma once

// Scramble stand-in for the idle loan (Phase 2): allocates `bytes` of
// fresh device memory (4 x 512 MiB + 256 MiB scratch, matching the
// Pearl loan geometry) and overwrites it on a stream until stopped.
// Stands in for the miner so loan mechanics, pause latency, and wake
// re-upload can be measured without a pool or a wallet.

#include <atomic>
#include <cstddef>
#include <thread>

class ScrambleWorker {
public:
    ScrambleWorker() = default;
    ~ScrambleWorker();

    ScrambleWorker(const ScrambleWorker &) = delete;
    ScrambleWorker & operator=(const ScrambleWorker &) = delete;

    // Allocate `bytes` and start overwriting. Returns false on OOM.
    bool start(size_t bytes = size_t(2304) * 1024 * 1024);

    // Stop overwriting, synchronise, free. Returns milliseconds from
    // the stop request to the point the GPU is quiescent and memory
    // is freed (the Phase 2 "pause latency" for the stand-in).
    double stop_and_free();

    bool running() const { return running_; }
    size_t bytes() const { return bytes_; }

private:
    void run();

    std::thread thread_;
    std::atomic<bool> stop_ = false;
    bool running_ = false;
    size_t bytes_ = 0;
    void * bufs_[5] = {};
    void * stream_ = nullptr; // cudaStream_t
};
