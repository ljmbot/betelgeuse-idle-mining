#include "idle_loan_vas.hpp"

#include <cstdio>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

bool drv_ok(CUresult r, const char * what) {
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "idle-loan: %s: CUDA driver error %d\n", what, (int) r);
        return false;
    }
    return true;
}

// Driver calls below need a current context. The server thread
// does not own one when the Inkling engine (a separate thread)
// holds the device. cudaSetDevice() attaches this thread to the
// device's existing (primary) context via the runtime, which
// tolerates the flags the engine retained it with.
bool ensure_primary_context(int dev) {
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "idle-loan: cudaSetDevice(%d) failed\n", dev);
        return false;
    }
    return true;
}

} // namespace

IdleLoanVas::~IdleLoanVas() { free(); }

bool IdleLoanVas::reserve() {
    if (reserved_) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !ensure_primary_context(dev)) return false;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    if (!drv_ok(cuMemGetAllocationGranularity(&page_, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED), "granularity")) {
        return false;
    }
    CUdeviceptr addrs[5];
    const size_t sizes[5] = { BIG_BYTES, BIG_BYTES, BIG_BYTES, BIG_BYTES, SMALL_BYTES };
    for (int i = 0; i < 5; ++i) {
        if (!drv_ok(cuMemAddressReserve(&addrs[i], sizes[i], 0, 0, 0), "reserve")) {
            for (int j = 0; j < i; ++j) cuMemAddressFree(addrs[j], sizes[j]);
            return false;
        }
    }
    for (int i = 0; i < 4; ++i) big_[i] = static_cast<uint64_t>(addrs[i]);
    small_ = static_cast<uint64_t>(addrs[4]);
    reserved_ = true;
    return true;
}

bool IdleLoanVas::map_physical() {
    if (!reserved_ || mapped_) return mapped_;
    if (!ensure_primary_context(0)) return false;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0; // single device
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const uint64_t addrs[5] = { big_[0], big_[1], big_[2], big_[3], small_ };
    const size_t sizes[5] = { BIG_BYTES, BIG_BYTES, BIG_BYTES, BIG_BYTES, SMALL_BYTES };
    for (int b = 0; b < 5; ++b) {
        for (size_t pos = 0; pos < sizes[b]; pos += page_) {
            CUmemGenericAllocationHandle handle;
            CUresult rc = cuMemCreate(&handle, page_, &prop, 0);
            if (rc != CUDA_SUCCESS) {
                std::fprintf(stderr, "idle-loan: create failed buf=%d pos=%zu page=%zu err=%d\n", b, pos, page_, (int) rc);
                return false;
            }
            if (!drv_ok(cuMemMap(addrs[b] + pos, page_, 0, handle, 0), "map")) return false;
            drv_ok(cuMemRelease(handle), "release");
        }
        if (!drv_ok(cuMemSetAccess(addrs[b], sizes[b], &access, 1), "set access")) return false;
    }
    mapped_ = true;
    return true;
}

void IdleLoanVas::unmap_physical() {
    if (!mapped_) return;
    ensure_primary_context(0);
    const uint64_t addrs[5] = { big_[0], big_[1], big_[2], big_[3], small_ };
    const size_t sizes[5] = { BIG_BYTES, BIG_BYTES, BIG_BYTES, BIG_BYTES, SMALL_BYTES };
    for (int b = 0; b < 5; ++b) {
        drv_ok(cuMemUnmap(addrs[b], sizes[b]), "unmap");
    }
    mapped_ = false;
}

void IdleLoanVas::free() {
    unmap_physical();
    if (!reserved_) return;
    const uint64_t addrs[5] = { big_[0], big_[1], big_[2], big_[3], small_ };
    const size_t sizes[5] = { BIG_BYTES, BIG_BYTES, BIG_BYTES, BIG_BYTES, SMALL_BYTES };
    for (int b = 0; b < 5; ++b) {
        drv_ok(cuMemAddressFree(addrs[b], sizes[b]), "address free");
    }
    reserved_ = false;
    small_ = 0;
}
