#pragma once

// VA ranges for idle-miner sessions: four 512 MiB buffers plus a
// 256 MiB scratch range, matching pm_alloc's contract (host/pm_api.h).
//
// The VAs are reserved once (cuMemAddressReserve, no physical pages)
// and mapped/unmapped per session. pm_start_ex pins the first init's
// VAs and refuses a later start with different addresses, so the VAs
// must be identical across sessions while physical pages come and go.

#include <cstddef>
#include <cstdint>

class IdleLoanVas {
public:
    static constexpr uint64_t BIG_BYTES = size_t(512) * 1024 * 1024;
    static constexpr uint64_t SMALL_BYTES = size_t(256) * 1024 * 1024;

    IdleLoanVas() = default;
    ~IdleLoanVas();

    IdleLoanVas(const IdleLoanVas &) = delete;
    IdleLoanVas & operator=(const IdleLoanVas &) = delete;

    // Reserve the five VA ranges (no physical pages yet).
    bool reserve();
    // Map physical pages for all five ranges.
    bool map_physical();
    // Unmap all physical pages (VAs stay reserved).
    void unmap_physical();
    void free(); // unmap + release the VA reservations

    const uint64_t * big() const { return big_; }
    uint64_t small() const { return small_; }
    uint64_t small_bytes() const { return SMALL_BYTES; }
    bool reserved() const { return reserved_; }
    bool mapped() const { return mapped_; }

private:
    size_t page_ = 0;
    uint64_t big_[4] = {};
    uint64_t small_ = 0;
    bool reserved_ = false;
    bool mapped_ = false;
};
