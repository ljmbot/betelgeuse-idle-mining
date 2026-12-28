#include "idle_bridge.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace bel_idle {
namespace {

void log_line(const char * fmt, ...) {
    // Bridge is standalone (tests + server); keep the FreeToken-style
    // "[idle-bridge]" prefix on stderr rather than depending on log.h.
    std::fprintf(stderr, "[idle-bridge] ");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

// ---------------------------------------------------------------- guard

IdleGuard::IdleGuard(double max_watts, uint64_t min_free_ram, Reader reader)
    : max_watts_(max_watts), min_free_ram_(min_free_ram), read_(std::move(reader)) {}

bool IdleGuard::operator()(bool is_running) const {
    try {
        const GuardReading r = read_();
        const double limit = is_running ? 83.0 : 80.0;
        return r.power_limit_w <= max_watts_ + 0.5 &&
               r.temp_c < limit &&
               r.mem_available > min_free_ram_;
    } catch (...) {
        return false; // fail closed
    }
}

GuardReading IdleGuard::read_default() {
    GuardReading r;
    FILE * pipe = popen("nvidia-smi --query-gpu=power.limit,temperature.gpu "
                        "--format=csv,noheader,nounits 2>/dev/null", "r");
    if (!pipe) {
        throw std::runtime_error("nvidia-smi failed to start");
    }
    char buf[256] = {};
    if (!std::fgets(buf, sizeof(buf), pipe) || pclose(pipe) != 0) {
        throw std::runtime_error("nvidia-smi produced no output");
    }
    if (std::sscanf(buf, "%lf,%lf", &r.power_limit_w, &r.temp_c) != 2) {
        throw std::runtime_error("nvidia-smi output unparsable");
    }
    std::ifstream mem("/proc/meminfo");
    if (!mem) {
        throw std::runtime_error("/proc/meminfo unreadable");
    }
    std::string line;
    while (std::getline(mem, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream iss(line.substr(13));
            unsigned long long kb = 0;
            if (!(iss >> kb)) {
                throw std::runtime_error("MemAvailable unparsable");
            }
            r.mem_available = kb * 1024ULL;
            return r;
        }
    }
    throw std::runtime_error("MemAvailable not found");
}

// ----------------------------------------------------------- guard thread

IdleGuardThread::IdleGuardThread(IdleGuard guard, std::chrono::milliseconds period,
                                 std::chrono::milliseconds stale,
                                 std::function<void()> housekeeping,
                                 std::function<bool()> is_running)
    : guard_(std::move(guard)), period_(period), stale_(stale),
      housekeeping_(std::move(housekeeping)), is_running_(std::move(is_running)) {}

IdleGuardThread::~IdleGuardThread() { stop(); }

void IdleGuardThread::start() {
    if (thread_.joinable()) {
        return;
    }
    stop_.store(false);
    thread_ = std::thread([this]() { run(); });
}

void IdleGuardThread::stop() {
    if (!thread_.joinable()) {
        return;
    }
    stop_.store(true);
    thread_.join();
}

bool IdleGuardThread::ok() const {
    const int64_t good = last_good_ms_.load();
    return good != 0 && (steady_ms() - good) < stale_.count();
}

void IdleGuardThread::run() {
    while (!stop_.load()) {
        bool good = false;
        try {
            if (housekeeping_) {
                housekeeping_();
            }
            good = guard_(is_running_ ? is_running_() : false);
        } catch (...) {
            good = false;
        }
        last_good_ms_.store(good ? steady_ms() : 0);
        for (std::chrono::milliseconds waited{0}; waited < period_ && !stop_.load(); waited += std::chrono::milliseconds(10)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
}

// --------------------------------------------------------------- helpers

std::string read_boot_id() {
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    std::string id;
    std::getline(f, id);
    return id;
}

std::string redact_args(const std::string & args) {
    std::istringstream iss(args);
    std::string tok, out;
    while (iss >> tok) {
        const size_t eq = tok.find('=');
        const std::string key = eq == std::string::npos ? tok : tok.substr(0, eq);
        if (eq != std::string::npos && (key == "fee" || key == "outdir" || key == "wallet")) {
            if (!out.empty()) out += ' ';
            out += key + "=[redacted]";
        } else {
            if (!out.empty()) out += ' ';
            out += tok;
        }
    }
    return out;
}

// ---------------------------------------------------------------- bridge

IdleBridge::IdleBridge(std::string lib_path, std::string args, std::string marker_path)
    : lib_path_(std::move(lib_path)), args_(std::move(args)),
      marker_path_(std::move(marker_path)) {
    if (marker_path_.empty()) {
        const char * home = std::getenv("HOME");
        marker_path_ = std::string(home ? home : "/tmp") +
                       "/.cache/betelgeuse_idle_miner.running";
    }
    // Stale-marker rule (FreeToken): a marker from a previous boot means
    // the machine went down while mining — disable until it is removed.
    // A same-boot marker means the previous server stopped without
    // cleaning up; remove it and proceed.
    std::error_code ec;
    if (std::filesystem::exists(marker_path_, ec)) {
        std::ifstream f(marker_path_);
        std::string content;
        std::getline(f, content);
        if (content != read_boot_id()) {
            disabled_ = true;
            log_line("off: stale marker %s (previous boot went down while mining); "
                     "remove it to allow mining again", marker_path_.c_str());
        } else {
            std::filesystem::remove(marker_path_, ec);
        }
    }
}

IdleBridge::~IdleBridge() {
    if (running_) {
        log_line("destroyed while running; marker left for the stale-marker rule");
    }
    unload();
}

bool IdleBridge::load() {
    if (disabled_) {
        return false;
    }
    if (loaded_) {
        return true;
    }
    handle_ = dlopen(lib_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) {
        log_line("failed to load %s: %s", lib_path_.c_str(), dlerror());
        return false;
    }
    dlerror(); // clear
    pm_start_ex_ = reinterpret_cast<PmStartExFn>(dlsym(handle_, "pm_start_ex"));
    pm_pause_    = reinterpret_cast<PmPauseFn>(dlsym(handle_, "pm_pause"));
    if (!pm_start_ex_ || !pm_pause_) {
        log_line("failed to resolve pm_start_ex/pm_pause in %s: %s",
                 lib_path_.c_str(), dlerror() ? dlerror() : "symbol missing");
        dlclose(handle_);
        handle_ = nullptr;
        return false;
    }
    loaded_ = true;
    log_line("loaded %s (args redacted: %s)", lib_path_.c_str(), redact_args(args_).c_str());
    return true;
}

void IdleBridge::unload() {
    if (running_ || ever_started_ || !handle_) {
        return;
    }
    dlclose(handle_);
    handle_ = nullptr;
    pm_start_ex_ = nullptr;
    pm_pause_    = nullptr;
    loaded_ = false;
}

int IdleBridge::start(const uint64_t big[4], uint64_t small, uint64_t small_bytes) {
    if (disabled_ || !loaded_) {
        log_line("start refused: bridge %s", disabled_ ? "disabled by stale marker" : "not loaded");
        return BRIDGE_REFUSED;
    }
    if (!big || small_bytes == 0) {
        // Phase 1: the server supplies no loan. A loan-less start is a
        // programming error, not a miner failure — refuse loudly.
        log_line("start refused: no loan supplied (big=%p small_bytes=%llu); "
                 "loan implementation is Phase 2", static_cast<const void *>(big),
                 static_cast<unsigned long long>(small_bytes));
        return BRIDGE_REFUSED;
    }
    const int rc = pm_start_ex_(big, small, small_bytes, args_.c_str());
    if (rc == 0) {
        ever_started_ = true;
        running_ = true;
        sync_marker();
    }
    return rc;
}

int IdleBridge::pause(int timeout_ms) {
    if (!loaded_) {
        log_line("pause refused: bridge not loaded");
        return BRIDGE_REFUSED;
    }
    const int rc = pm_pause_(timeout_ms);
    if (pause_drained(rc)) {
        running_ = false;
        sync_marker();
    } else {
        // NOT_DRAINED: the GPU may still be busy. Keep running_ set and
        // do not touch the marker — the caller must not run compute.
        log_line("pause NOT_DRAINED after %d ms; GPU may still be busy", timeout_ms);
    }
    return rc;
}

void IdleBridge::sync_marker() {
    std::error_code ec;
    if (running_) {
        if (std::filesystem::exists(marker_path_, ec)) {
            return;
        }
        const auto parent = std::filesystem::path(marker_path_).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent, ec);
        }
        std::FILE * f = std::fopen(marker_path_.c_str(), "w");
        if (f) {
            const std::string id = read_boot_id();
            std::fwrite(id.data(), 1, id.size(), f);
            std::fputc('\n', f);
            std::fflush(f);
            ::fsync(::fileno(f));
            std::fclose(f);
        }
    } else if (std::filesystem::exists(marker_path_, ec)) {
        std::filesystem::remove(marker_path_, ec);
    }
}

} // namespace bel_idle
