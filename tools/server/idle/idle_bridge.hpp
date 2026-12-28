#pragma once

// Idle-miner bridge for the Pearl idle library (libpearl_idle.so, C ABI in
// ~/pearl_clean-wt-idle/host/pm_api.h). Phase 1: dlopen + start/pause +
// guard thread + marker file only. No loan is supplied by the server yet,
// so start() without a loan is refused; the idle hook lands in Phase 3.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>

namespace bel_idle {

// pm_pause() return values, exactly as defined in pm_api.h.
enum class PauseResult : int {
    DRAINED        = 0,  // GPU work finished; safe to run compute
    DRAINED_FAILED = 1,  // drained, but the miner reported an error
    NOT_DRAINED    = -1, // GPU work may still be running: FATAL for the caller
};

// start()/pause() return this when the bridge itself refuses (not loaded,
// disabled by a stale marker, or no loan supplied). Distinct from every
// pm_start_ex/pm_pause return value.
constexpr int BRIDGE_REFUSED = -2;

inline bool pause_drained(int rc) {
    return rc == static_cast<int>(PauseResult::DRAINED) ||
           rc == static_cast<int>(PauseResult::DRAINED_FAILED);
}

struct GuardReading {
    double   power_limit_w = 0.0; // GPU power limit (nvidia-smi power.limit)
    double   temp_c        = 0.0; // GPU temperature
    uint64_t mem_available = 0;   // host MemAvailable bytes (/proc/meminfo)
};

// Safety check mirroring freetoken/scheduler/idle_miner_guard.py:
// refuse to start at >= 80 C, stop at >= 83 C while running, refuse when
// the power limit exceeds the cap (+0.5 W slack), and refuse when host
// free RAM is at or below the floor. Any reader failure counts as unsafe.
class IdleGuard {
public:
    using Reader = std::function<GuardReading()>; // throws on failure

    IdleGuard(double max_watts, uint64_t min_free_ram, Reader reader);

    bool operator()(bool is_running) const;

    static GuardReading read_default(); // nvidia-smi + /proc/meminfo

private:
    double      max_watts_;
    uint64_t    min_free_ram_;
    Reader      read_;
};

// Polls the guard off the scheduler thread and fails closed: ok() is
// false until a check succeeds, and goes false again `stale` after the
// last good poll. housekeeping() runs on the guard thread only (it may
// do disk I/O, e.g. marker sync).
class IdleGuardThread {
public:
    IdleGuardThread(IdleGuard guard,
                    std::chrono::milliseconds period = std::chrono::seconds(2),
                    std::chrono::milliseconds stale = std::chrono::seconds(10),
                    std::function<void()> housekeeping = {},
                    std::function<bool()> is_running = {});

    ~IdleGuardThread();

    IdleGuardThread(const IdleGuardThread &) = delete;
    IdleGuardThread & operator=(const IdleGuardThread &) = delete;

    void start();
    void stop();
    bool ok() const;

private:
    void run();

    IdleGuard guard_;
    std::chrono::milliseconds period_;
    std::chrono::milliseconds stale_;
    std::function<void()> housekeeping_;
    std::function<bool()> is_running_;
    std::thread thread_;
    std::atomic<bool> stop_ = false;
    std::atomic<int64_t> last_good_ms_ = 0; // steady_clock ms; 0 = never good
};

// dlopen wrapper over pm_start_ex / pm_pause.
//
// start() takes the lent VA ranges the miner allocates from:
//   big[4]   - four 512 MiB buffers (pm_alloc returns these verbatim)
//   small    - base of a 256 MiB scratch range (pm_alloc carves from it)
//   small_bytes - size of the scratch range
// The args string is passed through verbatim and never logged.
// The marker file exists only while mining (see sync_marker()); a marker
// whose boot id differs from the current boot disables the bridge until
// the file is removed, mirroring FreeToken's stale-marker rule.
class IdleBridge {
public:
    IdleBridge(std::string lib_path, std::string args, std::string marker_path);
    ~IdleBridge();

    IdleBridge(const IdleBridge &) = delete;
    IdleBridge & operator=(const IdleBridge &) = delete;

    // False when disabled by a stale marker, when dlopen fails, or when
    // pm_start_ex / pm_pause cannot be resolved.
    bool load();
    // No-op while running, and once a start has ever succeeded: the
    // library spawns a detached worker thread that persists for the
    // process lifetime, so dlclosing would crash it. The handle is
    // then left open until process exit (same as FreeToken).
    void unload();

    bool loaded() const { return loaded_; }
    bool disabled() const { return disabled_; }
    bool running() const { return running_; }

    // pm_start_ex return code, or BRIDGE_REFUSED when the bridge is not
    // loaded, is disabled, or no loan (big/small) was supplied.
    int start(const uint64_t big[4], uint64_t small, uint64_t small_bytes);

    // pm_pause return code (PauseResult), or BRIDGE_REFUSED when not loaded.
    // NOT_DRAINED is fatal: running() stays true and the caller must not
    // run compute on the GPU.
    int pause(int timeout_ms);

    // Make the marker file match running(). Safe to call from any thread.
    void sync_marker();

    const std::string & lib_path() const { return lib_path_; }
    const std::string & marker_path() const { return marker_path_; }

private:
    using PmStartExFn = int (*)(const uint64_t big[4], uint64_t small, uint64_t small_bytes, const char * args);
    using PmPauseFn   = int (*)(int timeout_ms);

    void * handle_ = nullptr;
    PmStartExFn pm_start_ex_ = nullptr;
    PmPauseFn   pm_pause_    = nullptr;
    std::string lib_path_;
    std::string args_; // never logged
    std::string marker_path_;
    bool loaded_   = false;
    bool disabled_ = false;
    bool running_  = false;
    bool ever_started_ = false; // worker thread exists; never dlclose
};

// Current boot id from /proc/sys/kernel/random/boot_id ("" on failure).
std::string read_boot_id();

// Args string for log lines: fee/outdir/wallet values are never emitted.
std::string redact_args(const std::string & args);

} // namespace bel_idle
