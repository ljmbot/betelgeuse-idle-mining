// Phase 1 bridge tests against the Pearl fake CUDA driver.
//
// Usage: test-idle-bridge <fake_libcuda.so.1> <libpearl_idle.so> <workdir>
//   [pool_port]
// The fake driver is dlopen'ed first with RTLD_GLOBAL so libpearl_idle.so
// binds to it; fake_lo/fake_hi bound the mmap'ed loan range. A fake
// stratum pool (test/fake_pool.py) is spawned by run_idle_bridge_tests.sh
// when pool_port is given. No real GPU, no outside contact.

#include "idle_bridge.hpp"

#include <dlfcn.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace bel_idle;

int failures = 0;

void check(bool cond, const char * what) {
    std::printf("  %s: %s\n", cond ? "ok" : "FAIL", what);
    if (!cond) {
        ++failures;
    }
}

struct Ctx {
    std::string lib_path;
    std::string workdir;
    std::string marker;
    int pool_port = 0;
    void * mem = nullptr;          // 4*BIG + SMALL mmap
    uint64_t big[4] = {};
    uint64_t small = 0;
    constexpr static uint64_t BIG = 512ULL << 20;
    constexpr static uint64_t SMALL = 256ULL << 20;
    unsigned long * fake_lo = nullptr;
    unsigned long * fake_hi = nullptr;
    double (*fake_inflight_ms_fn)() = nullptr; // function in fake_cuda.c
    long * fake_launches = nullptr;
    long * fake_scans = nullptr;
    long * fake_bad = nullptr;
};

void run_test(const char * name, void (*fn)(Ctx * ctx), Ctx * ctx) {
    std::printf("== %s ==\n", name);
    const int before = failures;
    try {
        fn(ctx);
    } catch (const std::exception & e) {
        std::printf("  FAIL: exception: %s\n", e.what());
        ++failures;
    }
    std::printf("%s %s\n", failures == before ? "PASS" : "FAIL", name);
}

bool wait_for(const std::function<bool()> & cond, int timeout_ms = 20000) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!cond()) {
        if (std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count() > timeout_ms) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

std::string args_for(const Ctx & c) {
    const char * lv = std::getenv("BEL_TEST_LOG_LEVEL");
    const std::string level = lv && *lv ? lv : "silent";
    if (c.pool_port > 0) {
        return "port=" + std::to_string(c.pool_port) + " log_level=" + level + " worker=bridge-test";
    }
    return "port=1 log_level=" + level + " worker=bridge-test";
}

void t_missing_lib(Ctx * c) {
    IdleBridge b(c->workdir + "/no-such-lib.so", "log_level=silent", c->marker + ".missing");
    check(!b.load(), "load() fails for missing library");
    check(!b.loaded(), "not loaded");
    check(b.start(c->big, c->small, Ctx::SMALL) == BRIDGE_REFUSED, "start() refused");
    check(b.pause(100) == BRIDGE_REFUSED, "pause() refused");
}

void t_stale_marker(Ctx * c) {
    const std::string m = c->marker + ".stale";
    std::ofstream(m) << "deadbeef-not-this-boot\n";
    IdleBridge b(c->lib_path, "log_level=silent", m);
    check(b.disabled(), "stale marker disables bridge");
    check(!b.load(), "load() refused under stale marker");
    check(b.start(c->big, c->small, Ctx::SMALL) == BRIDGE_REFUSED, "start() refused");
    check(std::filesystem::exists(m), "stale marker left in place");
}

void t_same_boot_marker(Ctx * c) {
    const std::string m = c->marker + ".sameboot";
    std::ofstream(m) << read_boot_id() << "\n";
    IdleBridge b(c->lib_path, "log_level=silent", m);
    check(!b.disabled(), "same-boot marker does not disable");
    check(!std::filesystem::exists(m), "same-boot marker cleaned up");
}

void t_no_loan_refused(Ctx * c) {
    IdleBridge b(c->lib_path, "log_level=silent", c->marker + ".noloan");
    check(b.load(), "loads");
    check(b.start(nullptr, 0, 0) == BRIDGE_REFUSED, "start(nullptr, 0, 0) refused");
    check(!b.running(), "not running after refused start");
}

void t_bad_args(Ctx * c) {
    IdleBridge b(c->lib_path, "log_level=bogus", c->marker + ".badargs");
    check(b.load(), "loads");
    const int rc = b.start(c->big, c->small, Ctx::SMALL);
    check(rc == -1, "pm_start_ex returns -1 for bad args");
    check(!b.running(), "not running after bad-args start");
    check(!std::filesystem::exists(c->marker + ".badargs"), "no marker after failed start");
}

void t_cycles(Ctx * c) {
    IdleBridge b(c->lib_path, args_for(*c), c->marker + ".cycles");
    check(b.load(), "loads");
    for (int i = 0; i < 5; ++i) {
        check(b.start(c->big, c->small, Ctx::SMALL) == 0, "start() == 0");
        check(b.running(), "running after start");
        check(std::filesystem::exists(c->marker + ".cycles"), "marker exists while mining");
        if (c->pool_port > 0 && i == 0) {
            check(wait_for([&]() { return *c->fake_scans > 2; }),
                  "miner scanned against fake pool");
        }
        check(b.pause(10000) == static_cast<int>(PauseResult::DRAINED), "pause() drains");
        check(!b.running(), "not running after pause");
        check(!std::filesystem::exists(c->marker + ".cycles"), "marker removed after pause");
        if (c->fake_inflight_ms_fn) {
            check(c->fake_inflight_ms_fn() == 0.0, "no GPU work in flight after pause");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    check(*c->fake_bad == 0, "no launches outside the loan");
    std::printf("  counters: launches=%ld scans=%ld bad=%ld\n",
                *c->fake_launches, *c->fake_scans, *c->fake_bad);
}

void t_changed_init(Ctx * c) {
    IdleBridge b(c->lib_path, args_for(*c), c->marker + ".changed");
    check(b.load(), "loads");
    check(b.start(c->big, c->small, Ctx::SMALL) == 0, "first start ok");
    check(b.pause(10000) == static_cast<int>(PauseResult::DRAINED), "pause ok");
    uint64_t other[4] = { 4096, 4096, 4096, 4096 };
    check(b.start(other, 4096, Ctx::SMALL) == -1, "moved memory refused (-1)");
    check(!b.running(), "not running after moved-memory refusal");
    check(b.start(c->big, c->small, Ctx::SMALL) == 0, "original init still accepted");
    check(b.pause(10000) == static_cast<int>(PauseResult::DRAINED), "final pause ok");
}

void t_undrained_fatal(Ctx * c) {
    if (c->pool_port <= 0) {
        std::printf("  skip: no fake pool (pass pool_port)\n");
        return;
    }
    IdleBridge b(c->lib_path, args_for(*c), c->marker + ".undrained");
    check(b.load(), "loads");
    check(b.start(c->big, c->small, Ctx::SMALL) == 0, "start ok");
    check(wait_for([&]() { return *c->fake_scans > 2; }), "miner scanning");
    const int rc = b.pause(0);
    check(rc == static_cast<int>(PauseResult::NOT_DRAINED),
          "pause(0) while busy returns NOT_DRAINED");
    check(b.running(), "bridge still reports running after NOT_DRAINED");
    check(b.pause(10000) == static_cast<int>(PauseResult::DRAINED),
          "retry with generous timeout drains");
    check(!b.running(), "not running after drain");
}

void t_guard_thresholds(Ctx * /*c*/) {
    auto mk = [](double watts, double temp, uint64_t mem) {
        return IdleGuard(180.0, 1ULL << 30, [watts, temp, mem]() {
            return GuardReading{ watts, temp, mem };
        });
    };
    check(mk(170, 79, 4ULL << 30)(false), "79 C / under cap / RAM ok starts");
    check(!mk(170, 80, 4ULL << 30)(false), "80 C refuses start");
    check(mk(170, 82, 4ULL << 30)(true), "82 C allowed while running");
    check(!mk(170, 83, 4ULL << 30)(true), "83 C stops while running");
    check(!mk(180.6, 70, 4ULL << 30)(false), "power limit above cap + 0.5 refuses");
    check(mk(180.5, 70, 4ULL << 30)(false), "power limit at cap + 0.5 allowed");
    check(!mk(170, 70, 1ULL << 30)(false), "free RAM at floor refuses");
    check(mk(170, 70, (1ULL << 30) + 1)(false), "free RAM above floor starts");
    IdleGuard throwing(180.0, 1ULL << 30, []() -> GuardReading { throw std::runtime_error("nvidia-smi gone"); });
    check(!throwing(false), "reader exception fails closed");
}

void t_guard_thread(Ctx * /*c*/) {
    bool good = false;
    IdleGuard guard(180.0, 1ULL << 30, [&]() {
        return GuardReading{ 100.0, good ? 70.0 : 90.0, 4ULL << 30 };
    });
    IdleGuardThread th(guard, std::chrono::milliseconds(20), std::chrono::milliseconds(150));
    check(!th.ok(), "fails closed before first poll");
    good = true;
    th.start();
    check(wait_for([&]() { return th.ok(); }, 5000), "ok() once a poll succeeds");
    good = false;
    check(wait_for([&]() { return !th.ok(); }, 5000), "ok() goes false after stale window");
    th.stop();
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <fake_libcuda.so.1> <libpearl_idle.so> <workdir> [pool_port]\n", argv[0]);
        return 2;
    }
    Ctx c;
    c.lib_path = argv[2];
    c.workdir = argv[3];
    c.pool_port = argc > 4 ? std::atoi(argv[4]) : 0;
    c.marker = c.workdir + "/idle_miner.running";

    // Fake CUDA driver first, globally, so libpearl_idle.so binds to it.
    void * fake = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!fake) {
        std::fprintf(stderr, "cannot dlopen fake driver %s: %s\n", argv[1], dlerror());
        return 2;
    }
    auto sym = [&](const char * name) -> void * {
        void * p = dlsym(fake, name);
        if (!p) {
            std::fprintf(stderr, "fake driver missing %s\n", name);
            std::exit(2);
        }
        return p;
    };
    c.fake_lo = static_cast<unsigned long *>(sym("fake_lo"));
    c.fake_hi = static_cast<unsigned long *>(sym("fake_hi"));
    c.fake_launches = static_cast<long *>(sym("fake_launches"));
    c.fake_scans = static_cast<long *>(sym("fake_scans"));
    c.fake_bad = static_cast<long *>(sym("fake_bad"));
    c.fake_inflight_ms_fn = reinterpret_cast<double (*)()>(sym("fake_inflight_ms"));

    std::filesystem::create_directories(c.workdir);
    c.mem = mmap(nullptr, 4 * Ctx::BIG + Ctx::SMALL, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (c.mem == MAP_FAILED) {
        std::perror("mmap");
        return 2;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(c.mem);
    for (int i = 0; i < 4; ++i) {
        c.big[i] = base + static_cast<uint64_t>(i) * Ctx::BIG;
    }
    c.small = base + 4 * Ctx::BIG;
    *c.fake_lo = base;
    *c.fake_hi = base + 4 * Ctx::BIG + Ctx::SMALL;

    // Mirror test/test_pm_lib.py setup(): env the worker reads, dummy
    // cubins for the non-embedded path (harmless when embedded).
    ::setenv("PM_HOST", "127.0.0.1", 1);
    ::setenv("PM_PORT", std::to_string(c.pool_port > 0 ? c.pool_port : 1).c_str(), 1);
    ::setenv("PM_OUTDIR", (c.workdir + "/pm_out").c_str(), 1);
    ::setenv("PM_FEE", "0.0", 1);
    ::setenv("PEARL_WALLET", "tester", 1);
    ::setenv("PEARL_CFG", "srb", 1);
    ::setenv("PEARL_SCAN", "tk_dir2", 1);
    ::setenv("PEARL_LEAN", "1", 1);
    ::setenv("PEARL_SCAN_RB", "2048", 1);
    const std::string cub = c.workdir + "/fake_cubins";
    std::filesystem::create_directories(cub);
    ::setenv("PEARL_CUBIN_DIR", cub.c_str(), 1);
    for (const char * n : { "job_setup", "noise_gen", "noise_apply", "pow_scan", "tk_dir2", "tk_permute_tf" }) {
        std::ofstream(cub + "/" + std::string(n) + ".cubin") << "x";
    }

    run_test("missing_lib", t_missing_lib, &c);
    run_test("stale_marker", t_stale_marker, &c);
    run_test("same_boot_marker", t_same_boot_marker, &c);
    run_test("no_loan_refused", t_no_loan_refused, &c);
    run_test("bad_args", t_bad_args, &c);
    run_test("cycles", t_cycles, &c);
    run_test("changed_init", t_changed_init, &c);
    run_test("undrained_fatal", t_undrained_fatal, &c);
    run_test("guard_thresholds", t_guard_thresholds, &c);
    run_test("guard_thread", t_guard_thread, &c);

    std::printf("%s (%d failures)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}