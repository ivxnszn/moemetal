#include "bridge.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <map>
#include <vector>
#include <cstring>
#include <cassert>
#include <cstdio>
#include <unistd.h>
// As in ggml-metal-device.m: older SDKs do not know residency sets.
#if !TARGET_CPU_X86_64 && TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000 || \
    TARGET_OS_IOS && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_TV && __TV_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_VISION && __VISION_OS_VERSION_MAX_ALLOWED >= 200000
#define LES_LEND 1
#endif
struct ticket {
    id<MTLSharedEvent> event = nil;
    uint64_t value = 0;
    std::mutex mutex;
};
static std::mutex registry_mutex;
static std::unordered_map<void *, ticket *> registry;

void * les_io_create(void) {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    auto * t = new ticket;
    t->event = [device newSharedEvent];
    if (!t->event) abort();
    return t;
}
void les_io_destroy(void * handle) {
    auto * t = static_cast<ticket *>(handle);
    if (!t) return;
    std::lock_guard<std::mutex> lock(registry_mutex);
    for (auto i = registry.begin(); i != registry.end();) {
        if (i->second == t) i = registry.erase(i); else ++i;
    }
    [t->event release];
    delete t;
}
void les_io_register(void * handle, void * data) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto result = registry.emplace(data, static_cast<ticket *>(handle));
    assert(result.second || result.first->second == handle);
}
uint64_t les_io_begin(void * handle) {
    auto * t = static_cast<ticket *>(handle);
    std::lock_guard<std::mutex> lock(t->mutex);
    return ++t->value;
}
void les_io_signal(void * handle, uint64_t value) {
    auto * t = static_cast<ticket *>(handle);
    t->event.signaledValue = value;
}
void * les_io_lookup(void * data, uint64_t * value) {
    std::lock_guard<std::mutex> registry_lock(registry_mutex);
    const auto it = registry.find(data);
    if (it == registry.end()) return nullptr;
    ticket * t = it->second;
    std::lock_guard<std::mutex> lock(t->mutex);
    *value = t->value;
    return t;
}
void les_io_encode_wait(void * handle, uint64_t value, void * command_buffer) {
    ticket * t = static_cast<ticket *>(handle);
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) command_buffer;
    [cb encodeWaitForEvent:t->event value:value];
}

void les_io_wait(void * handle, uint64_t value) {
    ticket * t = static_cast<ticket *>(handle);
    // Most reads take less than 3 ms, and waking up a thread takes a good part of one.
    for (const int64_t start = ggml_time_us(); ggml_time_us() - start < 3000;) {
        if (t->event.signaledValue >= value) return;
        for (int i = 0; i < 16; ++i) __asm__ volatile("isb");
    }
    if (![t->event waitUntilSignaledValue:value timeoutMS:60000]) GGML_ABORT("an expert was not read from the SSD within a minute");
}

struct lender {
    id<MTLBuffer> table = nil; // One ggml_metal_lent_expert per slot, then the word that the GPU sets when an expert is missing.
    id set = nil; // MTLResidencySet
    size_t stride = 0;
    std::vector<id<MTLBuffer>> lent;
    std::unique_ptr<std::atomic<const void *>[]> held; // Read without the mutex, which is kept while an expert comes from the SSD.
    std::mutex mutex;
};
static std::mutex lenders_mutex;
static std::map<const char *, lender *> lenders;

static uint32_t * missing_word(const lender * l) {
    return (uint32_t *) ((ggml_metal_lent_expert *) l->table.contents + l->lent.size());
}

void * les_lend_create(void * base, size_t stride, int slots) {
#ifdef LES_LEND
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        ggml_metal_device_t dev = ggml_metal_device_get(0);
        id<MTLDevice> device = (id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (!device || slots <= 0) return nullptr;
        {
            std::lock_guard<std::mutex> lock(lenders_mutex);
            if (lenders.size() >= 32 || lenders.count((const char *) base)) return nullptr; // A queue takes 32 residency sets.
        }
        MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = slots;
        id<MTLResidencySet> set = [device newResidencySetWithDescriptor:desc error:nil];
        [desc release];
        id<MTLBuffer> table = [device newBufferWithLength:slots*sizeof(ggml_metal_lent_expert) + sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!set || !table) { [set release]; [table release]; return nullptr; }
        [(id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) addResidencySet:set];
        auto * l = new lender;
        l->table = table;
        l->set = set;
        l->stride = stride;
        l->lent.assign(slots, nil);
        l->held.reset(new std::atomic<const void *>[slots]());
        std::lock_guard<std::mutex> lock(lenders_mutex);
        lenders[(const char *) base] = l;
        return l;
    }
#endif
    return nullptr;
}

void les_lend_set(void * handle, const int * slots, void * const * experts, int n, void ** replaced) {
#ifdef LES_LEND
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        auto * l = static_cast<lender *>(handle);
        std::vector<id<MTLBuffer>> buffers(n);
        for (int i = 0; i < n; ++i) {
            buffers[i] = [l->table.device newBufferWithBytesNoCopy:experts[i] length:l->stride
                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
            if (!buffers[i]) {
                fprintf(stderr, "Metal refused a buffer of %zu bytes for an expert, with %zu bytes in use. LLAMA_MOE_LEND=0 copies experts instead.\n",
                        l->stride, (size_t) l->table.device.currentAllocatedSize);
                abort();
            }
        }
        std::lock_guard<std::mutex> lock(l->mutex);
        id<MTLResidencySet> set = l->set;
        for (auto buffer : buffers) [set addAllocation:buffer];
        [set commit];
        [set requestResidency];
        for (int i = 0; i < n; ++i) {
            auto & entry = ((ggml_metal_lent_expert *) l->table.contents)[slots[i]];
            entry.weights = buffers[i].gpuAddress;
            entry.missing = l->table.gpuAddress + ((const char *) missing_word(l) - (const char *) l->table.contents);
            // Some experts start with zeros, which is also what the GPU reads where there is no page.
            const auto * words = (const uint32_t *) experts[i];
            const size_t last = sysconf(_SC_PAGESIZE)/sizeof(uint32_t) - 3;
            size_t k = 0;
            while (k < last && !words[k]) ++k;
            memcpy(entry.sample, words + k, sizeof(entry.sample));
            entry.place = k*sizeof(uint32_t);
            replaced[i] = l->lent[slots[i]];
            l->lent[slots[i]] = buffers[i];
            l->held[slots[i]].store(experts[i], std::memory_order_release);
        }
    }
#endif
}

void les_lend_retire(void * handle, void * const * replaced, int n) {
#ifdef LES_LEND
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        auto * l = static_cast<lender *>(handle);
        std::lock_guard<std::mutex> lock(l->mutex);
        id<MTLResidencySet> set = l->set;
        for (int i = 0; i < n; ++i) if (replaced[i]) [set removeAllocation:(id<MTLBuffer>) replaced[i]];
        [set commit];
        for (int i = 0; i < n; ++i) [(id<MTLBuffer>) replaced[i] release];
    }
#endif
}

int les_lend_missing(void * handle) {
    return __atomic_load_n(missing_word(static_cast<lender *>(handle)), __ATOMIC_ACQUIRE) != 0;
}

int les_lend_holds(void * handle, int slot, const void * expert) {
    return static_cast<lender *>(handle)->held[slot].load(std::memory_order_acquire) == expert;
}

void les_lend_clear(void * handle) {
#ifdef LES_LEND
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        auto * l = static_cast<lender *>(handle);
        std::lock_guard<std::mutex> lock(l->mutex);
        [(id<MTLResidencySet>) l->set removeAllAllocations];
        [(id<MTLResidencySet>) l->set commit];
        for (auto & buffer : l->lent) { [buffer release]; buffer = nil; }
        for (size_t i = 0; i < l->lent.size(); ++i) l->held[i].store(nullptr, std::memory_order_release);
        memset(l->table.contents, 0, l->table.length);
    }
#endif
}

void les_lend_destroy(void * handle) {
    if (!handle) return;
#ifdef LES_LEND
    les_lend_clear(handle);
    auto * l = static_cast<lender *>(handle);
    {
        std::lock_guard<std::mutex> lock(lenders_mutex);
        for (auto i = lenders.begin(); i != lenders.end();) {
            if (i->second == l) i = lenders.erase(i); else ++i;
        }
    }
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        [(id<MTLCommandQueue>) ggml_metal_device_get_queue(ggml_metal_device_get(0)) removeResidencySet:l->set];
    }
    [l->set release];
    [l->table release];
    delete l;
#endif
}

void * les_lend_lookup(const void * data, int slots, size_t * offset) {
    std::lock_guard<std::mutex> lock(lenders_mutex);
    auto it = lenders.upper_bound((const char *) data);
    if (it == lenders.begin()) return nullptr;
    --it;
    // The tensors of a layer start inside its first slot.
    *offset = (const char *) data - it->first;
    return *offset < it->second->stride && slots == (int) it->second->lent.size() ? it->second->table : nullptr;
}
