// Flat C11 bridge over Dawn (webgpu.h) for Bleed's pure-Blood BDGP v1/v2 executor.
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "dawn_shim.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <webgpu/webgpu.h>

#if !defined(_WIN32)
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <CoreVideo/CVPixelBuffer.h>
#include <IOSurface/IOSurface.h>
extern uint64_t blood_mac_set_external_texture(
    uint64_t host, uint64_t slot, uint64_t kind, uint64_t object, uint64_t flags);
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef COBJMACROS
#define COBJMACROS
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
extern WGPUInstance bd_dawn_create_instance_win(const WGPUInstanceDescriptor *desc);
extern int bd_dawn_has_valid_local_dxc_win(void);
extern int bd_dawn_d3d12_luid_win(void *d3d12_dev, uint32_t *out_low, int32_t *out_high);
extern int bd_dawn_pick_default_luid_win(uint32_t *out_low, int32_t *out_high);
extern WGPUFuture bd_dawn_request_adapter_luid_win(
    WGPUInstance inst, const WGPURequestAdapterOptions *base_opts,
    uint32_t luid_low, int32_t luid_high, WGPURequestAdapterCallbackInfo cb);
extern uint64_t blood_win_d3d12_device(uint64_t host);
extern uint64_t blood_win_set_external_d3d12_handle_synced(
    uint64_t host, uint64_t slot, uint64_t shared_handle,
    uint64_t w, uint64_t h, uint64_t flags,
    uint64_t fence_handle, uint64_t fence_value);
#elif defined(__linux__)
extern uint64_t blood_linux_wgpu_instance(uint64_t host);
extern uint64_t blood_linux_wgpu_device(uint64_t host);
extern uint32_t blood_linux_wgpu_errors(uint64_t host);
extern uint64_t blood_linux_set_external_wgpu_texture(
    uint64_t host, uint64_t slot, uint64_t wgpu_tex_view,
    uint64_t w, uint64_t h, uint64_t flags);
#endif

#define BD_UI_EXT_PREMULTIPLIED 1u
#define BD_UI_EXT_SOURCE_SURFACE 2u
#define BD_PRESENT_RING 3u

#define H(p) ((uint64_t)(uintptr_t)(p))
#define P(T, h) ((T)(uintptr_t)(h))
#define SV(lit) ((WGPUStringView){ .data = (lit), .length = sizeof(lit) - 1u })

typedef struct PresentSlot {
    WGPUTexture             tex;
    WGPUTextureView         view;
    WGPUTextureView         srgb_view; // Linux shared-device sRGB view
    WGPUSharedTextureMemory shared;
    int                     initialized;
#if defined(__APPLE__)
    IOSurfaceRef            iosurface;
#elif defined(_WIN32)
    ID3D12Resource         *d3d_res;
    HANDLE                  shared_handle;
#endif
} PresentSlot;

typedef struct BdDawn {
    WGPUInstance    instance;
    WGPUAdapter     adapter;
    WGPUDevice      device;
    WGPUQueue       queue;
    int             owns_device;
    uint32_t        present_mode;
    uint32_t        features;
    int             is_fallback_adapter;
    uint32_t        max_tex_dim;
    uint32_t        max_tex_dim_3d;
    uint32_t        max_array_layers;
    uint64_t        max_buf_size;
    uint64_t        max_storage_size;
    uint32_t        max_wg_per_dim;
    uint32_t        max_wg_storage;
    uint32_t        max_wg_invoc;
    uint32_t        max_stor_bufs;
    uint32_t        max_stor_texs;
    uint32_t        min_ubo_align;
    uint32_t        min_stor_align;
    atomic_uint     lost;
    atomic_uint     err_count;
    char            adapter_name[128];

    uint64_t        ui_host;
    uint32_t        pres_w;
    uint32_t        pres_h;
    uint32_t        pres_cursor;
    int             pres_active; // index into ring, or -1
    PresentSlot     ring[BD_PRESENT_RING];
    WGPUBuffer      readback_buf;
    uint64_t        readback_cap;
    uint32_t        readback_bpr;
    int             thread_safe;
    struct BdPipePool *pipe_pool;
#if defined(_WIN32)
    int             has_luid;
    uint32_t        luid_low;
    int32_t         luid_high;
#endif
} BdDawn;

static void bd_pipe_pool_destroy(struct BdPipePool *pool);

static WGPUTextureFormat map_fmt(uint32_t fmt) {
    switch (fmt) {
        case BD_DAWN_FMT_RGBA8:       return WGPUTextureFormat_RGBA8Unorm;
        case BD_DAWN_FMT_R8:          return WGPUTextureFormat_R8Unorm;
        case BD_DAWN_FMT_BGRA8:       return WGPUTextureFormat_BGRA8Unorm;
        case BD_DAWN_FMT_RGBA16F:     return WGPUTextureFormat_RGBA16Float;
        case BD_DAWN_FMT_RGBA32F:     return WGPUTextureFormat_RGBA32Float;
        case BD_DAWN_FMT_R16F:        return WGPUTextureFormat_R16Float;
        case BD_DAWN_FMT_R16U:        return WGPUTextureFormat_R16Uint;
        case BD_DAWN_FMT_RGBA16U:     return WGPUTextureFormat_RGBA16Uint;
        case BD_DAWN_FMT_R32F:        return WGPUTextureFormat_R32Float;
        case BD_DAWN_FMT_RG11B10F:    return WGPUTextureFormat_RG11B10Ufloat;
        case BD_DAWN_FMT_R32U:        return WGPUTextureFormat_R32Uint;
        case BD_DAWN_FMT_RG16F:       return WGPUTextureFormat_RG16Float;
        case BD_DAWN_FMT_RG16S:       return WGPUTextureFormat_RG16Sint;
        case BD_DAWN_FMT_RG32F:       return WGPUTextureFormat_RG32Float;
        case BD_DAWN_FMT_RGBA16UNORM: return WGPUTextureFormat_RGBA16Unorm;
        case BD_DAWN_FMT_DEPTH24PLUS: return WGPUTextureFormat_Depth24Plus;
        default:                      return WGPUTextureFormat_Undefined;
    }
}

static WGPUTextureViewDimension map_view_dim(uint32_t dim) {
    switch (dim) {
        case BD_DAWN_DIM_2D:       return WGPUTextureViewDimension_2D;
        case BD_DAWN_DIM_3D:       return WGPUTextureViewDimension_3D;
        case BD_DAWN_DIM_2D_ARRAY: return WGPUTextureViewDimension_2DArray;
        default:                   return WGPUTextureViewDimension_Undefined;
    }
}

static WGPUTextureSampleType map_sample_type(uint32_t st) {
    switch (st) {
        case BD_DAWN_ST_FLOAT:  return WGPUTextureSampleType_Float;
        case BD_DAWN_ST_UNFILT: return WGPUTextureSampleType_UnfilterableFloat;
        case BD_DAWN_ST_UINT:   return WGPUTextureSampleType_Uint;
        case BD_DAWN_ST_SINT:   return WGPUTextureSampleType_Sint;
        case BD_DAWN_ST_DEPTH:  return WGPUTextureSampleType_Depth;
        default:                return WGPUTextureSampleType_Undefined;
    }
}

static int wait_future(WGPUInstance inst, WGPUFuture f) {
    if (!inst || f.id == 0) return 0;
    WGPUFutureWaitInfo info = { .future = f, .completed = 0 };
    while (!info.completed) {
        WGPUWaitStatus st = wgpuInstanceWaitAny(inst, 1, &info, 5000000000uLL);
        if (st == WGPUWaitStatus_Error) return 0;
    }
    return 1;
}

static void on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView msg,
                       void *u1, void *u2) {
    if (status != WGPURequestAdapterStatus_Success && !u2) {
        fprintf(stderr, "bleed-dawn: adapter request failed (%d): %.*s\n",
                (int)status, (int)msg.length, msg.data ? msg.data : "");
    }
    *(WGPUAdapter *)u1 = (status == WGPURequestAdapterStatus_Success) ? adapter : NULL;
}

static void on_device(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView msg,
                      void *u1, void *u2) {
    if (status != WGPURequestDeviceStatus_Success && !u2) {
        fprintf(stderr, "bleed-dawn: device request failed (%d): %.*s\n",
                (int)status, (int)msg.length, msg.data ? msg.data : "");
    }
    *(WGPUDevice *)u1 = (status == WGPURequestDeviceStatus_Success) ? device : NULL;
}

static void on_error(WGPUDevice const *d, WGPUErrorType type, WGPUStringView msg, void *u1, void *u2) {
    (void)d; (void)u2;
    BdDawn *g = (BdDawn *)u1;
    if (g) atomic_fetch_add_explicit(&g->err_count, 1u, memory_order_relaxed);
    fprintf(stderr, "bleed-dawn: uncaptured error (%d): %.*s\n",
            (int)type, (int)msg.length, msg.data ? msg.data : "");
}

static void on_lost(WGPUDevice const *d, WGPUDeviceLostReason reason, WGPUStringView msg, void *u1, void *u2) {
    (void)d; (void)u2;
    if (reason == WGPUDeviceLostReason_Destroyed || reason == WGPUDeviceLostReason_CallbackCancelled) return;
    BdDawn *g = (BdDawn *)u1;
    if (g) atomic_store_explicit(&g->lost, 1u, memory_order_release);
    fprintf(stderr, "bleed-dawn: device lost (%d): %.*s\n",
            (int)reason, (int)msg.length, msg.data ? msg.data : "");
}

static void on_work_done(WGPUQueueWorkDoneStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    *(uint32_t *)u1 = (status == WGPUQueueWorkDoneStatus_Success) ? 1u : 0u;
}

static void on_mapped(WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)u2;
    if (status != WGPUMapAsyncStatus_Success) {
        fprintf(stderr, "bleed-dawn: map failed (%d): %.*s\n",
                (int)status, (int)msg.length, msg.data ? msg.data : "");
    }
    *(uint32_t *)u1 = (status == WGPUMapAsyncStatus_Success) ? 1u : 0u;
}


static void free_present_slot(PresentSlot *s) {
    if (s->srgb_view) { wgpuTextureViewRelease(s->srgb_view); s->srgb_view = NULL; }
    if (s->view) { wgpuTextureViewRelease(s->view); s->view = NULL; }
    if (s->tex) { wgpuTextureRelease(s->tex); s->tex = NULL; }
    if (s->shared) { wgpuSharedTextureMemoryRelease(s->shared); s->shared = NULL; }
#if defined(__APPLE__)
    if (s->iosurface) { CFRelease(s->iosurface); s->iosurface = NULL; }
#elif defined(_WIN32)
    if (s->shared_handle) { CloseHandle(s->shared_handle); s->shared_handle = NULL; }
    if (s->d3d_res) { ID3D12Resource_Release(s->d3d_res); s->d3d_res = NULL; }
#endif
    s->initialized = 0;
}

static void free_present_ring(BdDawn *g) {
    for (uint32_t i = 0; i < BD_PRESENT_RING; i++) free_present_slot(&g->ring[i]);
    if (g->readback_buf) { wgpuBufferRelease(g->readback_buf); g->readback_buf = NULL; }
    g->readback_cap = 0;
    g->readback_bpr = 0;
    g->pres_active = -1;
    g->pres_w = 0;
    g->pres_h = 0;
}

static void fill_limits(BdDawn *g) {
    WGPULimits lim = WGPU_LIMITS_INIT;
    if (wgpuDeviceGetLimits(g->device, &lim) == WGPUStatus_Success) {
        g->max_tex_dim = lim.maxTextureDimension2D ? lim.maxTextureDimension2D : 8192u;
        g->max_tex_dim_3d = lim.maxTextureDimension3D ? lim.maxTextureDimension3D : 2048u;
        g->max_array_layers = lim.maxTextureArrayLayers ? lim.maxTextureArrayLayers : 256u;
        g->max_buf_size = lim.maxBufferSize ? lim.maxBufferSize : 268435456uLL;
        uint64_t ms = lim.maxStorageBufferBindingSize ? lim.maxStorageBufferBindingSize : 134217728uLL;
        g->max_storage_size = ms < g->max_buf_size ? ms : g->max_buf_size;
        g->max_wg_per_dim = lim.maxComputeWorkgroupsPerDimension ? lim.maxComputeWorkgroupsPerDimension : 65535u;
        g->max_wg_storage = lim.maxComputeWorkgroupStorageSize ? lim.maxComputeWorkgroupStorageSize : 16384u;
        g->max_wg_invoc = lim.maxComputeInvocationsPerWorkgroup ? lim.maxComputeInvocationsPerWorkgroup : 256u;
        g->max_stor_bufs = lim.maxStorageBuffersPerShaderStage ? lim.maxStorageBuffersPerShaderStage : 8u;
        g->max_stor_texs = lim.maxStorageTexturesPerShaderStage ? lim.maxStorageTexturesPerShaderStage : 4u;
        g->min_ubo_align = lim.minUniformBufferOffsetAlignment ? lim.minUniformBufferOffsetAlignment : 256u;
        g->min_stor_align = lim.minStorageBufferOffsetAlignment ? lim.minStorageBufferOffsetAlignment : 256u;
    } else {
        g->max_tex_dim = 8192u;
        g->max_tex_dim_3d = 2048u;
        g->max_array_layers = 256u;
        g->max_buf_size = 268435456uLL;
        g->max_storage_size = 134217728uLL;
        g->max_wg_per_dim = 65535u;
        g->max_wg_storage = 16384u;
        g->max_wg_invoc = 256u;
        g->max_stor_bufs = 8u;
        g->max_stor_texs = 4u;
        g->min_ubo_align = 256u;
        g->min_stor_align = 256u;
    }
    // Desktop pkg/ui is 8-bit SDR on Blood v0.0.25, so HDR_SWAPCHAIN and DESKTOP_EDR stay 0.
    uint32_t feats = BD_DAWN_CAP_HAS_COMPUTE;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_ShaderF16))
        feats |= BD_DAWN_CAP_SHADER_F16;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_Subgroups))
        feats |= BD_DAWN_CAP_SUBGROUPS;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_Float32Filterable))
        feats |= BD_DAWN_CAP_FLOAT32_FILTERABLE;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_Float32Blendable))
        feats |= BD_DAWN_CAP_FLOAT32_BLENDABLE;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_RG11B10UfloatRenderable))
        feats |= BD_DAWN_CAP_RG11B10UFLOAT_RENDERABLE;
    if (wgpuDeviceHasFeature(g->device, WGPUFeatureName_TextureFormatsTier1))
        feats |= BD_DAWN_CAP_TEXTURE_FORMATS_TIER1;
    if (g->is_fallback_adapter)
        feats |= BD_DAWN_CAP_IS_FALLBACK_ADAPTER;
    g->features = feats;
}

// ---- Persistent Dawn BlobCache ----------------------------------------------
// Stores compiled backend shader/pipeline blobs (MSL, SPIR-V, DXIL, and driver
// pipeline caches) so warm launches skip Tint/DXC recompilation. Keys are
// mapped to SHA-256 hex filenames and verified byte-for-byte against the stored
// header; Dawn's blob_cache_hash_validation toggle checks payload integrity.
// Set BLEED_NO_SHADER_CACHE=1 to disable.

#define BD_CACHE_MAGIC      0x43444442u /* "BDDC" little-endian */
#define BD_CACHE_VERSION    1u
#define BD_CACHE_HDR_SIZE   16u
#define BD_CACHE_MAX_KEY    (4u * 1024u * 1024u)
#define BD_CACHE_MAX_VAL    (16u * 1024u * 1024u)
#define BD_CACHE_MAX_FILES  512u
#define BD_CACHE_KEEP_FILES 384u
#define BD_CACHE_MAX_BYTES  (128uLL * 1024uLL * 1024uLL)
#define BD_CACHE_KEEP_BYTES (96uLL * 1024uLL * 1024uLL)
#define BD_CACHE_PRUNE_STEP 32u
#define BD_CACHE_PRUNE_KIB  32768u

static inline uint32_t bd_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void bd_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t tail[128];
    size_t full = len & ~(size_t)63u;
    size_t rem = len - full;
    size_t tail_len = (rem < 56u) ? 64u : 128u;
    memset(tail, 0, tail_len);
    if (rem > 0u) memcpy(tail, data + full, rem);
    tail[rem] = 0x80u;
    uint64_t bits = (uint64_t)len * 8uLL;
    for (int i = 0; i < 8; i++) tail[tail_len - 1u - (size_t)i] = (uint8_t)(bits >> (i * 8));

    size_t total = full + tail_len;
    for (size_t off = 0; off < total; off += 64u) {
        const uint8_t *blk = (off < full) ? (data + off) : (tail + (off - full));
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
                   ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = bd_rotr32(w[i - 15], 7u) ^ bd_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            uint32_t s1 = bd_rotr32(w[i - 2], 17u) ^ bd_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g0 = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = bd_rotr32(e, 6u) ^ bd_rotr32(e, 11u) ^ bd_rotr32(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g0);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = bd_rotr32(a, 2u) ^ bd_rotr32(a, 13u) ^ bd_rotr32(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g0; g0 = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g0; h[7] += hh;
    }
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            out_hex[i * 8 + j] = hex[(h[i] >> ((7 - j) * 4)) & 0xfu];
        }
    }
    out_hex[64] = '\0';
}

static void bd_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static uint32_t bd_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int bd_is_cache_bin_name(const char *name) {
    for (int i = 0; i < 64; i++) {
        char ch = name[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return 0;
    }
    return strcmp(name + 64, ".bin") == 0;
}

typedef struct BdCacheEnt {
    char     name[72];
    uint64_t size;
    int64_t  mtime;
} BdCacheEnt;

static int bd_cache_ent_cmp(const void *pa, const void *pb) {
    const BdCacheEnt *a = (const BdCacheEnt *)pa;
    const BdCacheEnt *b = (const BdCacheEnt *)pb;
    if (a->mtime < b->mtime) return -1;
    if (a->mtime > b->mtime) return 1;
    return 0;
}

static atomic_uint g_cache_seq = 0u;
static atomic_uint g_cache_stores = 0u;
static atomic_uint g_cache_store_kib = 0u;

static int bd_cache_should_prune(size_t key_size, size_t val_size) {
    unsigned n = atomic_fetch_add_explicit(&g_cache_stores, 1u, memory_order_relaxed) + 1u;
    unsigned kib = (unsigned)(((uint64_t)key_size + (uint64_t)val_size + 1023uLL) >> 10);
    unsigned prev_kib = atomic_fetch_add_explicit(&g_cache_store_kib, kib, memory_order_relaxed);
    if (n == 1u || (n % BD_CACHE_PRUNE_STEP) == 0u || prev_kib + kib >= BD_CACHE_PRUNE_KIB) {
        atomic_store_explicit(&g_cache_store_kib, 0u, memory_order_relaxed);
        return 1;
    }
    return 0;
}

#if defined(_WIN32)

static INIT_ONCE g_cache_once = INIT_ONCE_STATIC_INIT;
static SRWLOCK   g_cache_prune_lock = SRWLOCK_INIT;
static wchar_t  *g_cache_dir_w = NULL;
static size_t    g_cache_dir_wlen = 0;

static int bd_win_ensure_dir(const wchar_t *path) {
    if (!CreateDirectoryW(path, NULL)) {
        DWORD err = GetLastError();
        if (err != ERROR_ALREADY_EXISTS) return 0;
    }
    DWORD attrs = GetFileAttributesW(path);
    if (attrs == INVALID_FILE_ATTRIBUTES) return 0;
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) return 0;
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return 0;
    return 1;
}

static BOOL CALLBACK bd_cache_init_win(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    wchar_t dis[8];
    DWORD dn = GetEnvironmentVariableW(L"BLEED_NO_SHADER_CACHE", dis, 8u);
    if (dn == 1u && dis[0] == L'1') return TRUE;

    DWORD need = GetEnvironmentVariableW(L"LOCALAPPDATA", NULL, 0u);
    if (need <= 1u || need > 32000u) return TRUE;
    static const wchar_t *const subs[3] = { L"Bleed", L"cache", L"dawn" };
    size_t cap = (size_t)need + 32u;
    wchar_t *buf = (wchar_t *)malloc(cap * sizeof(wchar_t));
    if (!buf) return TRUE;
    DWORD got = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, need);
    if (got == 0u || got >= need) { free(buf); return TRUE; }
    int is_drive_abs = got >= 3u &&
        ((buf[0] >= L'A' && buf[0] <= L'Z') || (buf[0] >= L'a' && buf[0] <= L'z')) &&
        buf[1] == L':' && (buf[2] == L'\\' || buf[2] == L'/');
    if (!is_drive_abs) { free(buf); return TRUE; }
    size_t len = (size_t)got;
    while (len > 0u && (buf[len - 1u] == L'\\' || buf[len - 1u] == L'/')) len--;
    if (len == 0u) { free(buf); return TRUE; }
    buf[len] = L'\0';
    DWORD base_attrs = GetFileAttributesW(buf);
    if (base_attrs == INVALID_FILE_ATTRIBUTES || (base_attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        free(buf);
        return TRUE;
    }
    for (int i = 0; i < 3; i++) {
        size_t sl = wcslen(subs[i]);
        buf[len++] = L'\\';
        memcpy(buf + len, subs[i], (sl + 1u) * sizeof(wchar_t));
        len += sl;
        if (!bd_win_ensure_dir(buf)) { free(buf); return TRUE; }
    }
    g_cache_dir_w = buf;
    g_cache_dir_wlen = len;
    return TRUE;
}

static wchar_t *bd_win_join_ascii(const char *leaf) {
    size_t ll = strlen(leaf);
    wchar_t *p = (wchar_t *)malloc((g_cache_dir_wlen + 1u + ll + 1u) * sizeof(wchar_t));
    if (!p) return NULL;
    memcpy(p, g_cache_dir_w, g_cache_dir_wlen * sizeof(wchar_t));
    p[g_cache_dir_wlen] = L'\\';
    for (size_t i = 0; i <= ll; i++) p[g_cache_dir_wlen + 1u + i] = (wchar_t)(unsigned char)leaf[i];
    return p;
}

static int bd_win_read_exact(HANDLE h, uint8_t *dst, size_t n) {
    while (n > 0u) {
        DWORD chunk = n > 0x40000000u ? 0x40000000u : (DWORD)n;
        DWORD got = 0;
        if (!ReadFile(h, dst, chunk, &got, NULL) || got == 0u) return 0;
        dst += got;
        n -= (size_t)got;
    }
    return 1;
}

static int bd_win_write_exact(HANDLE h, const uint8_t *src, size_t n) {
    while (n > 0u) {
        DWORD chunk = n > 0x40000000u ? 0x40000000u : (DWORD)n;
        DWORD wrote = 0;
        if (!WriteFile(h, src, chunk, &wrote, NULL) || wrote == 0u) return 0;
        src += wrote;
        n -= (size_t)wrote;
    }
    return 1;
}

static void bd_cache_prune_win(void) {
    if (!TryAcquireSRWLockExclusive(&g_cache_prune_lock)) return;
    wchar_t *pat = bd_win_join_ascii("*.bin");
    if (!pat) { ReleaseSRWLockExclusive(&g_cache_prune_lock); return; }
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pat, &fd);
    free(pat);
    if (hf == INVALID_HANDLE_VALUE) { ReleaseSRWLockExclusive(&g_cache_prune_lock); return; }
    size_t cap = 128u, cnt = 0u;
    uint64_t total = 0u;
    BdCacheEnt *ents = (BdCacheEnt *)malloc(cap * sizeof(BdCacheEnt));
    if (ents) {
        do {
            if ((fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) continue;
            char name[72];
            size_t wl = wcslen(fd.cFileName);
            if (wl != 68u) continue;
            int ascii = 1;
            for (size_t i = 0; i < wl; i++) {
                if (fd.cFileName[i] > 127u) { ascii = 0; break; }
                name[i] = (char)fd.cFileName[i];
            }
            name[wl] = '\0';
            if (!ascii || !bd_is_cache_bin_name(name)) continue;
            if (cnt == cap) {
                if (cap >= 4096u) break;
                BdCacheEnt *ne = (BdCacheEnt *)realloc(ents, cap * 2u * sizeof(BdCacheEnt));
                if (!ne) break;
                ents = ne;
                cap *= 2u;
            }
            uint64_t sz = ((uint64_t)fd.nFileSizeHigh << 32) | (uint64_t)fd.nFileSizeLow;
            uint64_t mt = ((uint64_t)fd.ftLastWriteTime.dwHighDateTime << 32) | (uint64_t)fd.ftLastWriteTime.dwLowDateTime;
            memcpy(ents[cnt].name, name, sizeof(name));
            ents[cnt].size = sz;
            ents[cnt].mtime = (int64_t)(mt >> 1);
            total += sz;
            cnt++;
        } while (FindNextFileW(hf, &fd));
    }
    FindClose(hf);
    if (ents && (cnt > BD_CACHE_MAX_FILES || total > BD_CACHE_MAX_BYTES)) {
        qsort(ents, cnt, sizeof(BdCacheEnt), bd_cache_ent_cmp);
        size_t left = cnt;
        for (size_t i = 0; i < cnt && (left > BD_CACHE_KEEP_FILES || total > BD_CACHE_KEEP_BYTES); i++) {
            wchar_t *p = bd_win_join_ascii(ents[i].name);
            if (p) {
                if (DeleteFileW(p)) { left--; total -= ents[i].size; }
                free(p);
            }
        }
    }
    free(ents);
    ReleaseSRWLockExclusive(&g_cache_prune_lock);
}

static size_t bd_cache_load(size_t key_size, const uint8_t *key, size_t val_size, uint8_t *val,
                            void *u1, void *u2) {
    (void)u1; (void)u2;
    if (!g_cache_dir_w || !key || key_size == 0u || key_size > BD_CACHE_MAX_KEY) return 0u;
    char hex[65], name[72];
    bd_sha256_hex(key, key_size, hex);
    snprintf(name, sizeof(name), "%s.bin", hex);
    wchar_t *path = bd_win_join_ascii(name);
    if (!path) return 0u;
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    free(path);
    if (h == INVALID_HANDLE_VALUE) return 0u;
    size_t ret = 0u;
    BY_HANDLE_FILE_INFORMATION fi;
    if (GetFileType(h) == FILE_TYPE_DISK && GetFileInformationByHandle(h, &fi) &&
        fi.nNumberOfLinks == 1u &&
        (fi.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) == 0) {
        uint64_t fsz = ((uint64_t)fi.nFileSizeHigh << 32) | (uint64_t)fi.nFileSizeLow;
        uint8_t hdr[BD_CACHE_HDR_SIZE];
        if (fsz >= BD_CACHE_HDR_SIZE + key_size &&
            fsz <= (uint64_t)BD_CACHE_HDR_SIZE + BD_CACHE_MAX_KEY + BD_CACHE_MAX_VAL &&
            bd_win_read_exact(h, hdr, sizeof(hdr))) {
            uint32_t magic = bd_get_u32_le(hdr);
            uint32_t ver = bd_get_u32_le(hdr + 4);
            uint32_t klen = bd_get_u32_le(hdr + 8);
            uint32_t vlen = bd_get_u32_le(hdr + 12);
            if (magic == BD_CACHE_MAGIC && ver == BD_CACHE_VERSION &&
                klen == (uint32_t)key_size && vlen > 0u && vlen <= BD_CACHE_MAX_VAL &&
                fsz == (uint64_t)BD_CACHE_HDR_SIZE + (uint64_t)klen + (uint64_t)vlen) {
                uint8_t kstack[512];
                uint8_t *kbuf = key_size <= sizeof(kstack) ? kstack : (uint8_t *)malloc(key_size);
                if (kbuf) {
                    if (bd_win_read_exact(h, kbuf, key_size) && memcmp(kbuf, key, key_size) == 0) {
                        if (!val || val_size == 0u) {
                            ret = (size_t)vlen;
                        } else if (val_size >= (size_t)vlen && bd_win_read_exact(h, val, (size_t)vlen)) {
                            ret = (size_t)vlen;
                        }
                    }
                    if (kbuf != kstack) free(kbuf);
                }
            }
        }
    }
    CloseHandle(h);
    return ret;
}

static void bd_cache_store(size_t key_size, const uint8_t *key, size_t val_size, const uint8_t *val,
                           void *u1, void *u2) {
    (void)u1; (void)u2;
    if (!g_cache_dir_w || !key || !val || key_size == 0u || key_size > BD_CACHE_MAX_KEY ||
        val_size == 0u || val_size > BD_CACHE_MAX_VAL) return;
    char hex[65], name[72], tmp_name[64];
    bd_sha256_hex(key, key_size, hex);
    snprintf(name, sizeof(name), "%s.bin", hex);
    unsigned seq = atomic_fetch_add_explicit(&g_cache_seq, 1u, memory_order_relaxed);
    snprintf(tmp_name, sizeof(tmp_name), "tmp-%lu-%u-%.8s", (unsigned long)GetCurrentProcessId(), seq, hex);
    wchar_t *tmp_path = bd_win_join_ascii(tmp_name);
    wchar_t *dst_path = bd_win_join_ascii(name);
    if (!tmp_path || !dst_path) { free(tmp_path); free(dst_path); return; }
    HANDLE h = CreateFileW(tmp_path, GENERIC_WRITE, 0, NULL, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        uint8_t hdr[BD_CACHE_HDR_SIZE];
        bd_put_u32_le(hdr, BD_CACHE_MAGIC);
        bd_put_u32_le(hdr + 4, BD_CACHE_VERSION);
        bd_put_u32_le(hdr + 8, (uint32_t)key_size);
        bd_put_u32_le(hdr + 12, (uint32_t)val_size);
        int ok = bd_win_write_exact(h, hdr, sizeof(hdr)) &&
                 bd_win_write_exact(h, key, key_size) &&
                 bd_win_write_exact(h, val, val_size);
        if (!CloseHandle(h)) ok = 0;
        if (ok && MoveFileExW(tmp_path, dst_path, MOVEFILE_REPLACE_EXISTING)) {
            if (bd_cache_should_prune(key_size, val_size)) bd_cache_prune_win();
        } else {
            DeleteFileW(tmp_path);
        }
    }
    free(tmp_path);
    free(dst_path);
}

static int bd_cache_ready(void) {
    InitOnceExecuteOnce(&g_cache_once, bd_cache_init_win, NULL, NULL);
    return g_cache_dir_w != NULL;
}

#else /* POSIX (macOS / Linux) */

static pthread_once_t  g_cache_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_cache_prune_mu = PTHREAD_MUTEX_INITIALIZER;
static int             g_cache_dir_fd = -1;

static int bd_posix_step_dir(int parent_fd, const char *name, int strict_mode) {
    if (mkdirat(parent_fd, name, 0700) != 0 && errno != EEXIST) return -1;
    int fd = openat(parent_fd, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
        (strict_mode && (st.st_mode & 0022) != 0)) {
        close(fd);
        return -1;
    }
    return fd;
}

static void bd_cache_init_posix(void) {
    const char *dis = getenv("BLEED_NO_SHADER_CACHE");
    if (dis && strcmp(dis, "1") == 0) return;

    int cur = -1;
#if defined(__APPLE__)
    const char *home = getenv("HOME");
    if (!home || home[0] != '/') return;
    cur = open(home, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cur < 0) return;
    static const char *const steps[4] = { "Library", "Caches", "Bleed", "dawn" };
    for (int i = 0; i < 4; i++) {
        int next = bd_posix_step_dir(cur, steps[i], i >= 2);
        close(cur);
        if (next < 0) return;
        cur = next;
    }
#else
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] == '/') {
        if (mkdir(xdg, 0700) != 0 && errno != EEXIST) return;
        cur = open(xdg, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (cur < 0) return;
        struct stat xst;
        if (fstat(cur, &xst) != 0 || !S_ISDIR(xst.st_mode) || xst.st_uid != geteuid()) {
            close(cur);
            return;
        }
    } else {
        const char *home = getenv("HOME");
        if (!home || home[0] != '/') return;
        int hfd = open(home, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (hfd < 0) return;
        cur = bd_posix_step_dir(hfd, ".cache", 0);
        close(hfd);
        if (cur < 0) return;
    }
    static const char *const steps[2] = { "bleed", "dawn" };
    for (int i = 0; i < 2; i++) {
        int next = bd_posix_step_dir(cur, steps[i], 1);
        close(cur);
        if (next < 0) return;
        cur = next;
    }
#endif
    (void)fchmod(cur, 0700);
    g_cache_dir_fd = cur;
}

static int bd_posix_read_exact(int fd, uint8_t *dst, size_t n) {
    while (n > 0u) {
        ssize_t r = read(fd, dst, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        dst += (size_t)r;
        n -= (size_t)r;
    }
    return 1;
}

static int bd_posix_write_exact(int fd, const uint8_t *src, size_t n) {
    while (n > 0u) {
        ssize_t w = write(fd, src, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return 0;
        src += (size_t)w;
        n -= (size_t)w;
    }
    return 1;
}

static void bd_cache_prune_posix(void) {
    if (pthread_mutex_trylock(&g_cache_prune_mu) != 0) return;
    int dfd = openat(g_cache_dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) { pthread_mutex_unlock(&g_cache_prune_mu); return; }
    DIR *dir = fdopendir(dfd);
    if (!dir) { close(dfd); pthread_mutex_unlock(&g_cache_prune_mu); return; }
    size_t cap = 128u, cnt = 0u;
    uint64_t total = 0u;
    BdCacheEnt *ents = (BdCacheEnt *)malloc(cap * sizeof(BdCacheEnt));
    if (ents) {
        struct dirent *de;
        while ((de = readdir(dir)) != NULL) {
            if (!bd_is_cache_bin_name(de->d_name)) continue;
            struct stat st;
            if (fstatat(g_cache_dir_fd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) continue;
            if (!S_ISREG(st.st_mode) || st.st_size < 0) continue;
            if (cnt == cap) {
                if (cap >= 4096u) break;
                BdCacheEnt *ne = (BdCacheEnt *)realloc(ents, cap * 2u * sizeof(BdCacheEnt));
                if (!ne) break;
                ents = ne;
                cap *= 2u;
            }
            memcpy(ents[cnt].name, de->d_name, 69u);
            ents[cnt].size = (uint64_t)st.st_size;
            ents[cnt].mtime = (int64_t)st.st_mtime;
            total += (uint64_t)st.st_size;
            cnt++;
        }
    }
    closedir(dir);
    if (ents && (cnt > BD_CACHE_MAX_FILES || total > BD_CACHE_MAX_BYTES)) {
        qsort(ents, cnt, sizeof(BdCacheEnt), bd_cache_ent_cmp);
        size_t left = cnt;
        for (size_t i = 0; i < cnt && (left > BD_CACHE_KEEP_FILES || total > BD_CACHE_KEEP_BYTES); i++) {
            if (unlinkat(g_cache_dir_fd, ents[i].name, 0) == 0) {
                left--;
                total -= ents[i].size;
            }
        }
    }
    free(ents);
    pthread_mutex_unlock(&g_cache_prune_mu);
}

static size_t bd_cache_load(size_t key_size, const uint8_t *key, size_t val_size, uint8_t *val,
                            void *u1, void *u2) {
    (void)u1; (void)u2;
    if (g_cache_dir_fd < 0 || !key || key_size == 0u || key_size > BD_CACHE_MAX_KEY) return 0u;
    char hex[65], name[72];
    bd_sha256_hex(key, key_size, hex);
    snprintf(name, sizeof(name), "%s.bin", hex);
    int fd = openat(g_cache_dir_fd, name, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return 0u;
    size_t ret = 0u;
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_nlink <= 1 &&
        st.st_uid == geteuid() && st.st_size >= 0) {
        uint64_t fsz = (uint64_t)st.st_size;
        uint8_t hdr[BD_CACHE_HDR_SIZE];
        if (fsz >= (uint64_t)BD_CACHE_HDR_SIZE + key_size &&
            fsz <= (uint64_t)BD_CACHE_HDR_SIZE + BD_CACHE_MAX_KEY + BD_CACHE_MAX_VAL &&
            bd_posix_read_exact(fd, hdr, sizeof(hdr))) {
            uint32_t magic = bd_get_u32_le(hdr);
            uint32_t ver = bd_get_u32_le(hdr + 4);
            uint32_t klen = bd_get_u32_le(hdr + 8);
            uint32_t vlen = bd_get_u32_le(hdr + 12);
            if (magic == BD_CACHE_MAGIC && ver == BD_CACHE_VERSION &&
                klen == (uint32_t)key_size && vlen > 0u && vlen <= BD_CACHE_MAX_VAL &&
                fsz == (uint64_t)BD_CACHE_HDR_SIZE + (uint64_t)klen + (uint64_t)vlen) {
                uint8_t kstack[512];
                uint8_t *kbuf = key_size <= sizeof(kstack) ? kstack : (uint8_t *)malloc(key_size);
                if (kbuf) {
                    if (bd_posix_read_exact(fd, kbuf, key_size) && memcmp(kbuf, key, key_size) == 0) {
                        if (!val || val_size == 0u) {
                            ret = (size_t)vlen;
                        } else if (val_size >= (size_t)vlen && bd_posix_read_exact(fd, val, (size_t)vlen)) {
                            ret = (size_t)vlen;
                        }
                    }
                    if (kbuf != kstack) free(kbuf);
                }
            }
        }
    }
    close(fd);
    return ret;
}

static void bd_cache_store(size_t key_size, const uint8_t *key, size_t val_size, const uint8_t *val,
                           void *u1, void *u2) {
    (void)u1; (void)u2;
    if (g_cache_dir_fd < 0 || !key || !val || key_size == 0u || key_size > BD_CACHE_MAX_KEY ||
        val_size == 0u || val_size > BD_CACHE_MAX_VAL) return;
    char hex[65], name[72], tmp_name[64];
    bd_sha256_hex(key, key_size, hex);
    snprintf(name, sizeof(name), "%s.bin", hex);
    unsigned seq = atomic_fetch_add_explicit(&g_cache_seq, 1u, memory_order_relaxed);
    snprintf(tmp_name, sizeof(tmp_name), "tmp-%ld-%u-%.8s", (long)getpid(), seq, hex);
    int fd = openat(g_cache_dir_fd, tmp_name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return;
    uint8_t hdr[BD_CACHE_HDR_SIZE];
    bd_put_u32_le(hdr, BD_CACHE_MAGIC);
    bd_put_u32_le(hdr + 4, BD_CACHE_VERSION);
    bd_put_u32_le(hdr + 8, (uint32_t)key_size);
    bd_put_u32_le(hdr + 12, (uint32_t)val_size);
    int ok = bd_posix_write_exact(fd, hdr, sizeof(hdr)) &&
             bd_posix_write_exact(fd, key, key_size) &&
             bd_posix_write_exact(fd, val, val_size);
    if (close(fd) != 0) ok = 0;
    if (ok && renameat(g_cache_dir_fd, tmp_name, g_cache_dir_fd, name) == 0) {
        if (bd_cache_should_prune(key_size, val_size)) bd_cache_prune_posix();
    } else {
        (void)unlinkat(g_cache_dir_fd, tmp_name, 0);
    }
}

static int bd_cache_ready(void) {
    pthread_once(&g_cache_once, bd_cache_init_posix);
    return g_cache_dir_fd >= 0;
}

#endif /* _WIN32 */

int bd_dawn_fill_cache_desc(void *out_cache_desc) {
    if (!out_cache_desc || !bd_cache_ready()) return 0;
    WGPUDawnCacheDeviceDescriptor *cd = (WGPUDawnCacheDeviceDescriptor *)out_cache_desc;
    WGPUDawnCacheDeviceDescriptor init = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
    *cd = init;
    cd->isolationKey = SV("bleed-dawn-v1");
    cd->dawnLoadCacheDataCallbackInfo.callback = bd_cache_load;
    cd->dawnStoreCacheDataCallbackInfo.callback = bd_cache_store;
    return 1;
}

static void bd_dawn_try_request_device(BdDawn *g, const WGPUDeviceDescriptor *dd, int quiet) {
    int qflag = 1;
    WGPURequestDeviceCallbackInfo dcb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_device,
        .userdata1 = &g->device,
        .userdata2 = quiet ? &qflag : NULL,
    };
    (void)wait_future(g->instance, wgpuAdapterRequestDevice(g->adapter, dd, dcb));
}

static int bd_dawn_open_device_on_adapter(BdDawn *g, int want_dxgi, int quiet_final) {
#if !defined(_WIN32)
    (void)want_dxgi;
#endif
    g->adapter_name[0] = '\0';
    g->is_fallback_adapter = 0;
    {
        WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
        if (wgpuAdapterGetInfo(g->adapter, &info) == WGPUStatus_Success) {
            WGPUStringView nm = info.device.length ? info.device : info.description;
            if (nm.data && nm.length > 0) {
                size_t n = nm.length < sizeof(g->adapter_name) - 1 ? nm.length : sizeof(g->adapter_name) - 1;
                memcpy(g->adapter_name, nm.data, n);
                g->adapter_name[n] = '\0';
            }
            g->is_fallback_adapter = (info.adapterType == WGPUAdapterType_CPU) ? 1 : 0;
            wgpuAdapterInfoFreeMembers(info);
        }
    }

    WGPUFeatureName req_feats[12];
    size_t base_feat_count = 0;
    g->present_mode = BD_DAWN_PRESENT_READBACK;
#if defined(__APPLE__)
    if (wgpuAdapterHasFeature(g->adapter, WGPUFeatureName_SharedTextureMemoryIOSurface) &&
        wgpuAdapterHasFeature(g->adapter, WGPUFeatureName_SharedFenceMTLSharedEvent)) {
        req_feats[base_feat_count++] = WGPUFeatureName_SharedTextureMemoryIOSurface;
        req_feats[base_feat_count++] = WGPUFeatureName_SharedFenceMTLSharedEvent;
        g->present_mode = BD_DAWN_PRESENT_IOSURFACE;
    }
#elif defined(_WIN32)
    if (want_dxgi &&
        wgpuAdapterHasFeature(g->adapter, WGPUFeatureName_SharedTextureMemoryDXGISharedHandle) &&
        wgpuAdapterHasFeature(g->adapter, WGPUFeatureName_SharedFenceDXGISharedHandle)) {
        req_feats[base_feat_count++] = WGPUFeatureName_SharedTextureMemoryDXGISharedHandle;
        req_feats[base_feat_count++] = WGPUFeatureName_SharedFenceDXGISharedHandle;
        g->present_mode = BD_DAWN_PRESENT_DXGI;
    }
#endif
    if (wgpuAdapterHasFeature(g->adapter, WGPUFeatureName_ImplicitDeviceSynchronization)) {
        req_feats[base_feat_count++] = WGPUFeatureName_ImplicitDeviceSynchronization;
    }

    static const WGPUFeatureName k_opt_feats[6] = {
        WGPUFeatureName_ShaderF16,
        WGPUFeatureName_Subgroups,
        WGPUFeatureName_Float32Filterable,
        WGPUFeatureName_Float32Blendable,
        WGPUFeatureName_RG11B10UfloatRenderable,
        WGPUFeatureName_TextureFormatsTier1,
    };
    size_t all_feat_count = base_feat_count;
    for (size_t i = 0; i < 6u; i++) {
        if (wgpuAdapterHasFeature(g->adapter, k_opt_feats[i])) {
            req_feats[all_feat_count++] = k_opt_feats[i];
        }
    }
    int have_opt = all_feat_count > base_feat_count;

    WGPULimits alim = WGPU_LIMITS_INIT;
    WGPULimits rlim = WGPU_LIMITS_INIT;
    int have_limits = 0;
    if (wgpuAdapterGetLimits(g->adapter, &alim) == WGPUStatus_Success) {
        if (alim.maxTextureDimension2D > 0)
            rlim.maxTextureDimension2D = alim.maxTextureDimension2D < 16384u ? alim.maxTextureDimension2D : 16384u;
        if (alim.maxTextureDimension3D > 0)
            rlim.maxTextureDimension3D = alim.maxTextureDimension3D < 2048u ? alim.maxTextureDimension3D : 2048u;
        if (alim.maxTextureArrayLayers > 0)
            rlim.maxTextureArrayLayers = alim.maxTextureArrayLayers < 2048u ? alim.maxTextureArrayLayers : 2048u;
        if (alim.maxBufferSize > 0)
            rlim.maxBufferSize = alim.maxBufferSize < 1073741824uLL ? alim.maxBufferSize : 1073741824uLL;
        if (alim.maxStorageBufferBindingSize > 0)
            rlim.maxStorageBufferBindingSize = alim.maxStorageBufferBindingSize < 536870912uLL ? alim.maxStorageBufferBindingSize : 536870912uLL;
        if (alim.maxComputeWorkgroupStorageSize > 0)
            rlim.maxComputeWorkgroupStorageSize = alim.maxComputeWorkgroupStorageSize < 32768u ? alim.maxComputeWorkgroupStorageSize : 32768u;
        if (alim.maxComputeInvocationsPerWorkgroup > 0)
            rlim.maxComputeInvocationsPerWorkgroup = alim.maxComputeInvocationsPerWorkgroup < 1024u ? alim.maxComputeInvocationsPerWorkgroup : 1024u;
        if (alim.maxStorageBuffersPerShaderStage > 0)
            rlim.maxStorageBuffersPerShaderStage = alim.maxStorageBuffersPerShaderStage < 10u ? alim.maxStorageBuffersPerShaderStage : 10u;
        if (alim.maxStorageTexturesPerShaderStage > 0)
            rlim.maxStorageTexturesPerShaderStage = alim.maxStorageTexturesPerShaderStage < 8u ? alim.maxStorageTexturesPerShaderStage : 8u;
        have_limits = 1;
    }

    static const char *const k_cache_toggles[1] = { "blob_cache_hash_validation" };
    WGPUDawnTogglesDescriptor dev_toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
    dev_toggles.enabledToggleCount = 1;
    dev_toggles.enabledToggles = k_cache_toggles;
    WGPUDawnCacheDeviceDescriptor cache_desc = WGPU_DAWN_CACHE_DEVICE_DESCRIPTOR_INIT;
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    if (bd_dawn_fill_cache_desc(&cache_desc)) {
        cache_desc.chain.next = &dev_toggles.chain;
        dd.nextInChain = &cache_desc.chain;
    }
    dd.label = SV("bleed-dawn");
    dd.deviceLostCallbackInfo = (WGPUDeviceLostCallbackInfo){
        .mode = WGPUCallbackMode_AllowSpontaneous,
        .callback = on_lost,
        .userdata1 = g,
    };
    dd.uncapturedErrorCallbackInfo = (WGPUUncapturedErrorCallbackInfo){
        .callback = on_error,
        .userdata1 = g,
    };

    // Fallback order mirrors bd-rhi-webgpu.js while preserving base sharing/sync features.
    dd.requiredFeatureCount = all_feat_count;
    dd.requiredFeatures = all_feat_count ? req_feats : NULL;
    dd.requiredLimits = have_limits ? &rlim : NULL;
    bd_dawn_try_request_device(g, &dd, (have_opt || have_limits) ? 1 : quiet_final);

    if (!g->device && have_opt) {
        dd.requiredFeatureCount = base_feat_count;
        dd.requiredFeatures = base_feat_count ? req_feats : NULL;
        dd.requiredLimits = have_limits ? &rlim : NULL;
        bd_dawn_try_request_device(g, &dd, have_limits ? 1 : quiet_final);
    }
    if (!g->device && have_limits) {
        dd.requiredFeatureCount = all_feat_count;
        dd.requiredFeatures = all_feat_count ? req_feats : NULL;
        dd.requiredLimits = NULL;
        bd_dawn_try_request_device(g, &dd, have_opt ? 1 : quiet_final);
    }
    if (!g->device && have_opt && have_limits) {
        dd.requiredFeatureCount = base_feat_count;
        dd.requiredFeatures = base_feat_count ? req_feats : NULL;
        dd.requiredLimits = NULL;
        bd_dawn_try_request_device(g, &dd, quiet_final);
    }
    return g->device != NULL;
}

static uint64_t bd_dawn_create_impl(uint64_t ui_host, int want_dxgi,
                                    int have_luid, uint32_t luid_low, int32_t luid_high) {
#if !defined(_WIN32)
    (void)want_dxgi; (void)have_luid; (void)luid_low; (void)luid_high;
#endif
    BdDawn *g = (BdDawn *)calloc(1, sizeof(BdDawn));
    if (!g) return 0;
    g->ui_host = ui_host;
    g->pres_active = -1;
    atomic_init(&g->lost, 0u);
    atomic_init(&g->err_count, 0u);

#if defined(__linux__)
    if (ui_host != 0) {
        WGPUInstance inst = P(WGPUInstance, blood_linux_wgpu_instance(ui_host));
        WGPUDevice dev = P(WGPUDevice, blood_linux_wgpu_device(ui_host));
        if (inst && dev) {
            wgpuInstanceAddRef(inst);
            wgpuDeviceAddRef(dev);
            g->instance = inst;
            g->device = dev;
            g->queue = wgpuDeviceGetQueue(dev);
            g->owns_device = 0;
            g->present_mode = BD_DAWN_PRESENT_WGPU_VIEW;
            g->thread_safe = wgpuDeviceHasFeature(dev, WGPUFeatureName_ImplicitDeviceSynchronization) ? 1 : 0;
            WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
            if (wgpuDeviceGetAdapterInfo(dev, &info) == WGPUStatus_Success) {
                WGPUStringView name = info.device.length ? info.device : info.description;
                if (name.data && name.length) {
                    size_t n = name.length < sizeof(g->adapter_name) ? name.length : sizeof(g->adapter_name) - 1;
                    memcpy(g->adapter_name, name.data, n);
                    g->adapter_name[n] = '\0';
                }
                g->is_fallback_adapter = (info.adapterType == WGPUAdapterType_CPU) ? 1 : 0;
                wgpuAdapterInfoFreeMembers(info);
            }
            fill_limits(g);
            return H(g);
        }
    }
#endif

    WGPUInstanceFeatureName inst_feats[1] = { WGPUInstanceFeatureName_TimedWaitAny };
    WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = inst_feats;
#if defined(__APPLE__)
    // Instance-stage toggle: sets MTLDevice.shouldMaximizeConcurrentCompilation = YES
    // so cold frame-0 pipelines compile in parallel instead of being throttled.
    static const char *const k_inst_toggles[1] = { "metal_maximize_concurrent_compilation" };
    WGPUDawnTogglesDescriptor inst_toggles = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
    inst_toggles.enabledToggleCount = 1;
    inst_toggles.enabledToggles = k_inst_toggles;
    idesc.nextInChain = &inst_toggles.chain;
#endif
#if defined(_WIN32)
    g->instance = bd_dawn_create_instance_win(&idesc);
#else
    g->instance = wgpuCreateInstance(&idesc);
#endif
    if (!g->instance) goto fail;

    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    ao.powerPreference = WGPUPowerPreference_HighPerformance;
#if defined(_WIN32)
    const char *disabled_toggles[1] = { "use_dxc" };
    WGPUDawnTogglesDescriptor toggles = {
        .chain = { .sType = WGPUSType_DawnTogglesDescriptor },
        .disabledToggleCount = 1,
        .disabledToggles = disabled_toggles,
    };
    int use_dxc = bd_dawn_has_valid_local_dxc_win();
    int used_luid_adapter = 0;
    if (want_dxgi && have_luid) {
        int quiet = 1;
        ao.backendType = WGPUBackendType_D3D12;
        ao.nextInChain = use_dxc ? NULL : &toggles.chain;
        WGPURequestAdapterCallbackInfo lcb = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_adapter,
            .userdata1 = &g->adapter,
            .userdata2 = &quiet,
        };
        wait_future(g->instance, bd_dawn_request_adapter_luid_win(g->instance, &ao, luid_low, luid_high, lcb));
        if (g->adapter) {
            g->has_luid = 1;
            g->luid_low = luid_low;
            g->luid_high = luid_high;
            used_luid_adapter = 1;
        }
    }
    if (!g->adapter && want_dxgi) {
        int quiet = 1;
        ao.backendType = WGPUBackendType_D3D12;
        ao.nextInChain = use_dxc ? NULL : &toggles.chain;
        WGPURequestAdapterCallbackInfo dcb0 = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_adapter,
            .userdata1 = &g->adapter,
            .userdata2 = &quiet,
        };
        wait_future(g->instance, wgpuInstanceRequestAdapter(g->instance, &ao, dcb0));
    }
    if (!g->adapter) {
        ao.backendType = WGPUBackendType_Undefined;
        ao.nextInChain = use_dxc ? NULL : &toggles.chain;
        WGPURequestAdapterCallbackInfo acb = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_adapter,
            .userdata1 = &g->adapter,
        };
        wait_future(g->instance, wgpuInstanceRequestAdapter(g->instance, &ao, acb));
    }
#else
    {
        WGPURequestAdapterCallbackInfo acb = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_adapter,
            .userdata1 = &g->adapter,
        };
        wait_future(g->instance, wgpuInstanceRequestAdapter(g->instance, &ao, acb));
    }
#endif
    if (!g->adapter) goto fail;

#if defined(_WIN32)
    if (!bd_dawn_open_device_on_adapter(g, want_dxgi, used_luid_adapter) && used_luid_adapter) {
        // Retry once with the default adapter (readback present, since LUID no longer matches).
        wgpuAdapterRelease(g->adapter);
        g->adapter = NULL;
        g->has_luid = 0;
        g->luid_low = 0;
        g->luid_high = 0;
        g->adapter_name[0] = '\0';
        g->is_fallback_adapter = 0;
        g->present_mode = BD_DAWN_PRESENT_READBACK;
        ao.backendType = WGPUBackendType_Undefined;
        ao.nextInChain = use_dxc ? NULL : &toggles.chain;
        WGPURequestAdapterCallbackInfo rcb = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_adapter,
            .userdata1 = &g->adapter,
        };
        wait_future(g->instance, wgpuInstanceRequestAdapter(g->instance, &ao, rcb));
        if (g->adapter) {
            (void)bd_dawn_open_device_on_adapter(g, 0, 0);
        }
    }
#else
    (void)bd_dawn_open_device_on_adapter(g, 0, 0);
#endif
    if (!g->device) goto fail;

    g->queue = wgpuDeviceGetQueue(g->device);
    if (!g->queue) goto fail;
    g->owns_device = 1;
    g->thread_safe = wgpuDeviceHasFeature(g->device, WGPUFeatureName_ImplicitDeviceSynchronization) ? 1 : 0;
    fill_limits(g);
    return H(g);

fail:
    bd_dawn_destroy(H(g));
    return 0;
}

#if defined(_WIN32)
static SRWLOCK  g_prewarm_mu = SRWLOCK_INIT;
static HANDLE   g_prewarm_thread = NULL;
static uint64_t g_prewarm_ctx = 0;
static int      g_prewarm_started = 0;
static int      g_prewarm_atexit = 0;

static DWORD WINAPI bd_dawn_prewarm_proc(LPVOID arg) {
    (void)arg;
    uint32_t low = 0;
    int32_t high = 0;
    if (!bd_dawn_pick_default_luid_win(&low, &high)) return 0;
    uint64_t ctx = bd_dawn_create_impl(0, 1, 1, low, high);
    AcquireSRWLockExclusive(&g_prewarm_mu);
    g_prewarm_ctx = ctx;
    ReleaseSRWLockExclusive(&g_prewarm_mu);
    return 0;
}

static uint64_t bd_dawn_take_prewarm(void) {
    AcquireSRWLockExclusive(&g_prewarm_mu);
    HANDLE th = g_prewarm_thread;
    g_prewarm_thread = NULL;
    ReleaseSRWLockExclusive(&g_prewarm_mu);
    if (th) {
        (void)WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
    }
    AcquireSRWLockExclusive(&g_prewarm_mu);
    uint64_t ctx = g_prewarm_ctx;
    g_prewarm_ctx = 0;
    ReleaseSRWLockExclusive(&g_prewarm_mu);
    return ctx;
}

static void bd_dawn_prewarm_cleanup(void) {
    uint64_t ctx = bd_dawn_take_prewarm();
    if (ctx) bd_dawn_destroy(ctx);
}
#endif

void bd_dawn_prewarm(void) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&g_prewarm_mu);
    if (!g_prewarm_started) {
        g_prewarm_started = 1;
        if (!g_prewarm_atexit) {
            g_prewarm_atexit = 1;
            (void)atexit(bd_dawn_prewarm_cleanup);
        }
        g_prewarm_thread = CreateThread(NULL, 0, bd_dawn_prewarm_proc, NULL, 0, NULL);
    }
    ReleaseSRWLockExclusive(&g_prewarm_mu);
#endif
}

void bd_dawn_prewarm_cancel(void) {
#if defined(_WIN32)
    bd_dawn_prewarm_cleanup();
#endif
}

uint64_t bd_dawn_create(uint64_t ui_host) {
#if defined(_WIN32)
    uint32_t low = 0;
    int32_t high = 0;
    int have_luid = 0;
    if (ui_host != 0) {
        void *ui_dev = P(void *, blood_win_d3d12_device(ui_host));
        have_luid = bd_dawn_d3d12_luid_win(ui_dev, &low, &high);
        uint64_t pre = bd_dawn_take_prewarm();
        if (pre != 0) {
            BdDawn *pg = P(BdDawn *, pre);
            if (have_luid && pg->has_luid && pg->luid_low == low && pg->luid_high == high) {
                pg->ui_host = ui_host;
                return pre;
            }
            bd_dawn_destroy(pre);
        }
    }
    return bd_dawn_create_impl(ui_host, ui_host != 0, have_luid, low, high);
#else
    return bd_dawn_create_impl(ui_host, 0, 0, 0, 0);
#endif
}

void bd_dawn_destroy(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g) return;
    if (g->pipe_pool) {
        bd_pipe_pool_destroy(g->pipe_pool);
        g->pipe_pool = NULL;
    }
    if (g->queue && g->instance && !atomic_load_explicit(&g->lost, memory_order_acquire)) {
        (void)bd_dawn_wait_idle(ctx);
    }
    free_present_ring(g);
    if (g->queue) wgpuQueueRelease(g->queue);
    if (g->device) {
        if (g->owns_device) wgpuDeviceDestroy(g->device);
        if (g->instance) wgpuInstanceProcessEvents(g->instance);
        wgpuDeviceRelease(g->device);
    }
    if (g->adapter) wgpuAdapterRelease(g->adapter);
    if (g->instance) wgpuInstanceRelease(g->instance);
    free(g);
}

uint32_t bd_dawn_features(uint64_t ctx) { return ctx ? P(BdDawn *, ctx)->features : 0u; }

uint32_t bd_dawn_limits_ex(uint64_t ctx, uint32_t *out, size_t cap) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !out || cap < 9u) return 0u;
    out[0] = g->max_tex_dim_3d;
    out[1] = g->max_array_layers;
    out[2] = g->max_wg_per_dim;
    out[3] = g->max_wg_storage;
    out[4] = g->max_wg_invoc;
    out[5] = g->max_stor_bufs;
    out[6] = g->max_stor_texs;
    out[7] = g->min_ubo_align;
    out[8] = g->min_stor_align;
    return 1u;
}

uint32_t bd_dawn_max_tex_dim(uint64_t ctx) { return ctx ? P(BdDawn *, ctx)->max_tex_dim : 0u; }
uint64_t bd_dawn_max_buf_size(uint64_t ctx) { return ctx ? P(BdDawn *, ctx)->max_buf_size : 0u; }
uint64_t bd_dawn_max_storage_size(uint64_t ctx) { return ctx ? P(BdDawn *, ctx)->max_storage_size : 0u; }
uint32_t bd_dawn_is_lost(uint64_t ctx) {
#if defined(__linux__)
    if (ctx && !P(BdDawn *, ctx)->owns_device) {
        BdDawn *g = P(BdDawn *, ctx);
        return blood_linux_wgpu_device(g->ui_host) != H(g->device);
    }
#endif
    return ctx ? atomic_load_explicit(&P(BdDawn *, ctx)->lost, memory_order_acquire) : 1u;
}
uint32_t bd_dawn_error_count(uint64_t ctx) {
    if (!ctx) return 0u;
    BdDawn *g = P(BdDawn *, ctx);
#if defined(__linux__)
    if (!g->owns_device) return blood_linux_wgpu_errors(g->ui_host);
#endif
    return atomic_load_explicit(&g->err_count, memory_order_relaxed);
}
uint32_t bd_dawn_present_mode(uint64_t ctx) { return ctx ? P(BdDawn *, ctx)->present_mode : 0u; }
uint32_t bd_dawn_swap_format(uint64_t ctx) { (void)ctx; return BD_DAWN_FMT_RGBA8; }
uint64_t bd_dawn_instance(uint64_t ctx) { return ctx ? H(P(BdDawn *, ctx)->instance) : 0u; }
uint64_t bd_dawn_device(uint64_t ctx) { return ctx ? H(P(BdDawn *, ctx)->device) : 0u; }
uint64_t bd_dawn_queue(uint64_t ctx) { return ctx ? H(P(BdDawn *, ctx)->queue) : 0u; }

uint32_t bd_dawn_adapter_name(uint64_t ctx, uint8_t *out, size_t out_len) {
    if (!ctx || !out || out_len == 0) return 0u;
    const char *s = P(BdDawn *, ctx)->adapter_name;
    size_t n = strlen(s);
    if (n > out_len) n = out_len;
    memcpy(out, s, n);
    return (uint32_t)n;
}

uint32_t bd_dawn_wait_idle(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->queue || !g->instance) return 0u;
    uint32_t ok = 0u;
    WGPUQueueWorkDoneCallbackInfo cb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_work_done,
        .userdata1 = &ok,
    };
    if (!wait_future(g->instance, wgpuQueueOnSubmittedWorkDone(g->queue, cb))) return 0u;
    wgpuInstanceProcessEvents(g->instance);
    return ok;
}

void bd_dawn_tick(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g) return;
    if (g->device) wgpuDeviceTick(g->device);
    if (g->instance) wgpuInstanceProcessEvents(g->instance);
}

void bd_dawn_log_error(const uint8_t *msg, size_t len) {
    if (!msg || len == 0u) return;
    size_t n = len > 4096u ? 4096u : len;
    fprintf(stderr, "bleed-bdgp: %.*s\n", (int)n, (const char *)msg);
}

// ---- Buffers ----------------------------------------------------------------

uint64_t bd_dawn_buf_create(uint64_t ctx, uint64_t size, uint32_t usage) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || size == 0u || size > UINT64_MAX - 3uLL) return 0;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.size = (size + 3uLL) & ~3uLL;
    bd.usage = (WGPUBufferUsage)usage;
    return H(wgpuDeviceCreateBuffer(g->device, &bd));
}

void bd_dawn_buf_write(uint64_t ctx, uint64_t buf, uint64_t offset, const uint8_t *data, size_t len) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->queue || !buf || !data || len == 0u || (offset & 3uLL) != 0u) return;
    WGPUBuffer b = P(WGPUBuffer, buf);
    size_t aligned = len & ~(size_t)3u;
    if (aligned > 0) wgpuQueueWriteBuffer(g->queue, b, offset, data, aligned);
    if (aligned < len) {
        uint8_t tail[4] = { 0, 0, 0, 0 };
        memcpy(tail, data + aligned, len - aligned);
        wgpuQueueWriteBuffer(g->queue, b, offset + aligned, tail, 4);
    }
}

void bd_dawn_buf_release(uint64_t buf) {
    if (buf) wgpuBufferRelease(P(WGPUBuffer, buf));
}

void bd_dawn_buf_destroy(uint64_t buf) {
    if (!buf) return;
    WGPUBuffer b = P(WGPUBuffer, buf);
    wgpuBufferDestroy(b);
    wgpuBufferRelease(b);
}

uint32_t bd_dawn_buf_read_sync(uint64_t ctx, uint64_t buf, uint8_t *out, size_t out_len) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->instance || !buf || !out || out_len == 0u || out_len > SIZE_MAX - 3u) return 0u;
    WGPUBuffer b = P(WGPUBuffer, buf);
    uint64_t bsz = wgpuBufferGetSize(b);
    size_t map_len = (out_len + 3u) & ~(size_t)3u;
    if ((uint64_t)map_len > bsz) return 0u;
    uint32_t ok = 0u;
    WGPUBufferMapCallbackInfo cb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_mapped,
        .userdata1 = &ok,
    };
    if (!wait_future(g->instance, wgpuBufferMapAsync(b, WGPUMapMode_Read, 0, map_len, cb)) || !ok) {
        return 0u;
    }
    const void *ptr = wgpuBufferGetConstMappedRange(b, 0, map_len);
    if (!ptr) {
        wgpuBufferUnmap(b);
        return 0u;
    }
    memcpy(out, ptr, out_len);
    wgpuBufferUnmap(b);
    return 1u;
}

#define BD_MAP_FLAG_DONE      1u
#define BD_MAP_FLAG_ABANDONED 2u

typedef struct BdMapReq {
    WGPUBuffer  buf;
    size_t      map_len;
    WGPUFuture  fut;
    atomic_uint state;
    atomic_uint flags; // bit 0 = callback ran, bit 1 = caller released; last setter frees
    int         mapped;
} BdMapReq;

static void on_map_async(WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    BdMapReq *r = (BdMapReq *)u1;
    if (!r) return;
    uint32_t st = BD_DAWN_MAP_ERROR;
    if (status == WGPUMapAsyncStatus_Success) {
        st = BD_DAWN_MAP_OK;
        r->mapped = 1;
    } else if (status == WGPUMapAsyncStatus_CallbackCancelled ||
               status == WGPUMapAsyncStatus_Aborted) {
        st = BD_DAWN_MAP_CANCELED;
    }
    atomic_store_explicit(&r->state, st, memory_order_release);
    unsigned prev = atomic_fetch_or_explicit(&r->flags, BD_MAP_FLAG_DONE, memory_order_acq_rel);
    if ((prev & BD_MAP_FLAG_ABANDONED) != 0u) {
        if (r->mapped && r->buf) { wgpuBufferUnmap(r->buf); r->mapped = 0; }
        if (r->buf) { wgpuBufferRelease(r->buf); r->buf = NULL; }
        free(r);
    }
}

uint64_t bd_dawn_buf_map_read_async(uint64_t ctx, uint64_t buf, uint64_t len) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->instance || !g->device || !buf || len == 0u) return 0u;
    if (len > (uint64_t)(SIZE_MAX - 3u) || bd_dawn_is_lost(ctx)) return 0u;
    WGPUBuffer b = P(WGPUBuffer, buf);
    size_t map_len = ((size_t)len + 3u) & ~(size_t)3u;
    if ((uint64_t)map_len > wgpuBufferGetSize(b)) return 0u;

    BdMapReq *r = (BdMapReq *)calloc(1, sizeof(BdMapReq));
    if (!r) return 0u;
    wgpuBufferAddRef(b);
    r->buf = b;
    r->map_len = map_len;
    atomic_init(&r->state, BD_DAWN_MAP_PENDING);
    atomic_init(&r->flags, 0u);

    WGPUBufferMapCallbackInfo cb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowProcessEvents;
    cb.callback = on_map_async;
    cb.userdata1 = r;
    r->fut = wgpuBufferMapAsync(b, WGPUMapMode_Read, 0u, map_len, cb);
    if (r->fut.id == 0u && (atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) == 0u) {
        wgpuBufferRelease(r->buf);
        free(r);
        return 0u;
    }
    return H(r);
}

uint32_t bd_dawn_buf_map_poll(uint64_t ctx, uint64_t req) {
    BdMapReq *r = P(BdMapReq *, req);
    if (!r) return BD_DAWN_MAP_ERROR;
    if ((atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) != 0u) {
        return atomic_load_explicit(&r->state, memory_order_acquire);
    }
    BdDawn *g = P(BdDawn *, ctx);
    if (g && g->instance && r->fut.id != 0u) {
        WGPUFutureWaitInfo info = { .future = r->fut, .completed = 0 };
        WGPUWaitStatus ws = wgpuInstanceWaitAny(g->instance, 1u, &info, 0u);
        if ((atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) != 0u) {
            return atomic_load_explicit(&r->state, memory_order_acquire);
        }
        if (ws == WGPUWaitStatus_Error) {
            return bd_dawn_is_lost(ctx) ? BD_DAWN_MAP_LOST : BD_DAWN_MAP_ERROR;
        }
    }
    if (bd_dawn_is_lost(ctx)) return BD_DAWN_MAP_LOST;
    return BD_DAWN_MAP_PENDING;
}

uint32_t bd_dawn_buf_map_copy(uint64_t req, uint64_t src_off, uint8_t *out, size_t out_len) {
    BdMapReq *r = P(BdMapReq *, req);
    if (!r || !out || !r->buf) return 0u;
    if ((atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) == 0u) return 0u;
    if (atomic_load_explicit(&r->state, memory_order_acquire) != BD_DAWN_MAP_OK || !r->mapped) return 0u;
    if (src_off > (uint64_t)r->map_len || (uint64_t)out_len > (uint64_t)r->map_len - src_off) return 0u;
    if (out_len == 0u) return 1u;
    const uint8_t *ptr = (const uint8_t *)wgpuBufferGetConstMappedRange(r->buf, 0u, r->map_len);
    if (!ptr) return 0u;
    memcpy(out, ptr + (size_t)src_off, out_len);
    return 1u;
}

uint32_t bd_dawn_buf_map_copy_rows(uint64_t req, uint32_t src_bpr, uint32_t row_bytes,
                                   uint32_t rows, uint8_t *out, size_t out_len) {
    BdMapReq *r = P(BdMapReq *, req);
    if (!r || !out || !r->buf || rows == 0u || row_bytes == 0u || row_bytes > src_bpr) return 0u;
    if ((atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) == 0u) return 0u;
    if (atomic_load_explicit(&r->state, memory_order_acquire) != BD_DAWN_MAP_OK || !r->mapped) return 0u;
    uint64_t src_need = (uint64_t)(rows - 1u) * (uint64_t)src_bpr + (uint64_t)row_bytes;
    uint64_t dst_need = (uint64_t)rows * (uint64_t)row_bytes;
    if (src_need > (uint64_t)r->map_len || dst_need > (uint64_t)out_len) return 0u;
    const uint8_t *ptr = (const uint8_t *)wgpuBufferGetConstMappedRange(r->buf, 0u, r->map_len);
    if (!ptr) return 0u;
    if (src_bpr == row_bytes) {
        memcpy(out, ptr, (size_t)dst_need);
    } else {
        for (uint32_t y = 0u; y < rows; y++) {
            memcpy(out + (size_t)y * row_bytes, ptr + (size_t)y * src_bpr, (size_t)row_bytes);
        }
    }
    return 1u;
}

void bd_dawn_buf_map_release(uint64_t ctx, uint64_t req) {
    BdMapReq *r = P(BdMapReq *, req);
    if (!r) return;
    BdDawn *g = P(BdDawn *, ctx);
    int destroyed_buf = 0;
    if ((atomic_load_explicit(&r->flags, memory_order_acquire) & BD_MAP_FLAG_DONE) == 0u && r->buf) {
        // Abort an in-flight map before relinquishing ownership so the callback fires promptly.
        wgpuBufferDestroy(r->buf);
        destroyed_buf = 1;
        if (g && g->instance) wgpuInstanceProcessEvents(g->instance);
    }
    unsigned prev = atomic_fetch_or_explicit(&r->flags, BD_MAP_FLAG_ABANDONED, memory_order_acq_rel);
    if ((prev & BD_MAP_FLAG_DONE) != 0u) {
        if (r->mapped && !destroyed_buf && r->buf) {
            wgpuBufferUnmap(r->buf);
            r->mapped = 0;
        }
        if (r->buf) {
            wgpuBufferRelease(r->buf);
            r->buf = NULL;
        }
        free(r);
    }
}

// ---- Samplers & Textures ----------------------------------------------------

uint64_t bd_dawn_sampler_create(uint64_t ctx, uint32_t linear, uint32_t repeat) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device) return 0;
    WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
    WGPUFilterMode fm = linear ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
    WGPUAddressMode am = repeat ? WGPUAddressMode_Repeat : WGPUAddressMode_ClampToEdge;
    sd.minFilter = fm;
    sd.magFilter = fm;
    sd.mipmapFilter = WGPUMipmapFilterMode_Nearest;
    sd.addressModeU = am;
    sd.addressModeV = am;
    sd.addressModeW = am;
    sd.maxAnisotropy = 1;
    return H(wgpuDeviceCreateSampler(g->device, &sd));
}

uint64_t bd_dawn_sampler_create_compare(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device) return 0;
    WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
    sd.minFilter = WGPUFilterMode_Nearest;
    sd.magFilter = WGPUFilterMode_Nearest;
    sd.mipmapFilter = WGPUMipmapFilterMode_Nearest;
    sd.addressModeU = WGPUAddressMode_ClampToEdge;
    sd.addressModeV = WGPUAddressMode_ClampToEdge;
    sd.addressModeW = WGPUAddressMode_ClampToEdge;
    sd.compare = WGPUCompareFunction_Less;
    sd.maxAnisotropy = 1;
    return H(wgpuDeviceCreateSampler(g->device, &sd));
}

void bd_dawn_sampler_release(uint64_t samp) {
    if (samp) wgpuSamplerRelease(P(WGPUSampler, samp));
}

uint64_t bd_dawn_tex_create_ex(uint64_t ctx, uint32_t w, uint32_t h, uint32_t d,
                               uint32_t fmt, uint32_t dim, uint32_t mips, uint32_t usage) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || w == 0u || h == 0u || d == 0u || mips == 0u || dim > BD_DAWN_DIM_2D_ARRAY) {
        return 0;
    }
    WGPUTextureFormat wf = map_fmt(fmt);
    if (wf == WGPUTextureFormat_Undefined) return 0;
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = (WGPUTextureUsage)usage;
    td.dimension = (dim == BD_DAWN_DIM_3D) ? WGPUTextureDimension_3D : WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ w, h, d };
    td.format = wf;
    td.mipLevelCount = mips;
    td.sampleCount = 1;
    return H(wgpuDeviceCreateTexture(g->device, &td));
}

uint64_t bd_dawn_tex_create(uint64_t ctx, uint32_t w, uint32_t h, uint32_t fmt, uint32_t usage) {
    return bd_dawn_tex_create_ex(ctx, w, h, 1u, fmt, BD_DAWN_DIM_2D, 1u, usage);
}

uint64_t bd_dawn_tex_view_create(uint64_t tex) {
    return tex ? H(wgpuTextureCreateView(P(WGPUTexture, tex), NULL)) : 0;
}

uint64_t bd_dawn_tex_view_create_ex(uint64_t tex, uint32_t view_dim,
                                    uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count) {
    if (!tex || mip_count == 0u) return 0;
    WGPUTextureViewDimension vd_dim = map_view_dim(view_dim);
    if (vd_dim == WGPUTextureViewDimension_Undefined) return 0;
    if (view_dim != BD_DAWN_DIM_3D && layer_count == 0u) return 0;
    WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    vd.dimension = vd_dim;
    vd.baseMipLevel = base_mip;
    vd.mipLevelCount = mip_count;
    vd.baseArrayLayer = (view_dim == BD_DAWN_DIM_3D) ? 0u : base_layer;
    vd.arrayLayerCount = (view_dim == BD_DAWN_DIM_3D) ? 1u : layer_count;
    vd.aspect = WGPUTextureAspect_All;
    return H(wgpuTextureCreateView(P(WGPUTexture, tex), &vd));
}

void bd_dawn_tex_view_release(uint64_t view) {
    if (view) wgpuTextureViewRelease(P(WGPUTextureView, view));
}

void bd_dawn_tex_release(uint64_t tex) {
    if (tex) wgpuTextureRelease(P(WGPUTexture, tex));
}

void bd_dawn_tex_write_3d(uint64_t ctx, uint64_t tex, uint32_t mip,
                          uint32_t x, uint32_t y, uint32_t z,
                          uint32_t w, uint32_t h, uint32_t d,
                          uint32_t bytes_per_row, uint32_t rows_per_image,
                          const uint8_t *data, size_t len) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->queue || !tex || !data || w == 0u || h == 0u || d == 0u || len == 0u) return;
    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = P(WGPUTexture, tex);
    dst.mipLevel = mip;
    dst.origin = (WGPUOrigin3D){ x, y, z };
    dst.aspect = WGPUTextureAspect_All;
    WGPUTexelCopyBufferLayout lay = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    lay.bytesPerRow = bytes_per_row;
    lay.rowsPerImage = rows_per_image ? rows_per_image : h;
    WGPUExtent3D ext = { w, h, d };
    wgpuQueueWriteTexture(g->queue, &dst, data, len, &lay, &ext);
}

void bd_dawn_tex_write(uint64_t ctx, uint64_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                       uint32_t bytes_per_row, const uint8_t *data, size_t len) {
    bd_dawn_tex_write_3d(ctx, tex, 0u, x, y, 0u, w, h, 1u, bytes_per_row, h, data, len);
}

void bd_dawn_tex_write_ptr(uint64_t ctx, uint64_t tex, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                           uint32_t bytes_per_row, uint64_t data_ptr, uint64_t len) {
    if (!data_ptr) return;
    bd_dawn_tex_write(ctx, tex, x, y, w, h, bytes_per_row, P(const uint8_t *, data_ptr), (size_t)len);
}

// ---- Layouts & Bind Groups --------------------------------------------------

uint64_t bd_dawn_scene_bgl_create(uint64_t ctx, uint32_t frame_ubo_size) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device) return 0;
    WGPUShaderStage vfs = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    WGPUShaderStage fs = WGPUShaderStage_Fragment;
    WGPUBindGroupLayoutEntry e[4];
    memset(e, 0, sizeof(e));
    e[0].binding = 0; e[0].visibility = vfs;
    e[0].buffer.type = WGPUBufferBindingType_Uniform;
    e[0].buffer.hasDynamicOffset = 1;
    e[0].buffer.minBindingSize = frame_ubo_size;
    e[1].binding = 1; e[1].visibility = vfs;
    e[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    e[1].buffer.minBindingSize = 16;
    e[2].binding = 2; e[2].visibility = fs;
    e[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    e[2].buffer.minBindingSize = 16;
    e[3].binding = 3; e[3].visibility = fs;
    e[3].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    e[3].buffer.minBindingSize = 16;
    WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    d.entryCount = 4;
    d.entries = e;
    return H(wgpuDeviceCreateBindGroupLayout(g->device, &d));
}

uint64_t bd_dawn_draw_bgl_create(uint64_t ctx, uint32_t ubo_size, uint32_t vert_vis,
                                 uint32_t tex_count, uint32_t tb0, uint32_t tb1, uint32_t tb2,
                                 int32_t samp_bind) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device) return 0;
    WGPUBindGroupLayoutEntry e[5];
    memset(e, 0, sizeof(e));
    size_t n = 0;
    if (ubo_size > 0) {
        e[n].binding = 0;
        e[n].visibility = vert_vis ? (WGPUShaderStage_Vertex | WGPUShaderStage_Fragment) : WGPUShaderStage_Fragment;
        e[n].buffer.type = WGPUBufferBindingType_Uniform;
        e[n].buffer.hasDynamicOffset = 1;
        e[n].buffer.minBindingSize = ubo_size;
        n++;
    }
    uint32_t tbs[3] = { tb0, tb1, tb2 };
    if (tex_count > 3) tex_count = 3;
    for (uint32_t i = 0; i < tex_count; i++) {
        e[n].binding = tbs[i];
        e[n].visibility = WGPUShaderStage_Fragment;
        e[n].texture.sampleType = WGPUTextureSampleType_Float;
        e[n].texture.viewDimension = WGPUTextureViewDimension_2D;
        n++;
    }
    if (samp_bind >= 0) {
        e[n].binding = (uint32_t)samp_bind;
        e[n].visibility = WGPUShaderStage_Fragment;
        e[n].sampler.type = WGPUSamplerBindingType_Filtering;
        n++;
    }
    WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    d.entryCount = n;
    d.entries = e;
    return H(wgpuDeviceCreateBindGroupLayout(g->device, &d));
}

uint64_t bd_dawn_draw_bgl_create_ex(uint64_t ctx, uint32_t ubo_size, uint32_t vert_vis,
                                    const uint8_t *slots, size_t slots_len, int32_t samp_bind) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || (slots_len % 3u) != 0u || (slots_len > 0u && !slots)) return 0;
    size_t tex_count = slots_len / 3u;
    if (tex_count > 6u) return 0;
    WGPUBindGroupLayoutEntry e[8];
    memset(e, 0, sizeof(e));
    size_t n = 0;
    if (ubo_size > 0u) {
        e[n].binding = 0u;
        e[n].visibility = vert_vis ? (WGPUShaderStage_Vertex | WGPUShaderStage_Fragment) : WGPUShaderStage_Fragment;
        e[n].buffer.type = WGPUBufferBindingType_Uniform;
        e[n].buffer.hasDynamicOffset = 1;
        e[n].buffer.minBindingSize = ubo_size;
        n++;
    }
    for (size_t i = 0; i < tex_count; i++) {
        uint32_t binding = slots[i * 3u];
        WGPUTextureViewDimension vd = map_view_dim(slots[i * 3u + 1u]);
        WGPUTextureSampleType st = map_sample_type(slots[i * 3u + 2u]);
        if (vd == WGPUTextureViewDimension_Undefined || st == WGPUTextureSampleType_Undefined) return 0;
        e[n].binding = binding;
        e[n].visibility = WGPUShaderStage_Fragment;
        e[n].texture.sampleType = st;
        e[n].texture.viewDimension = vd;
        n++;
    }
    if (samp_bind >= 0) {
        e[n].binding = (uint32_t)samp_bind;
        e[n].visibility = WGPUShaderStage_Fragment;
        e[n].sampler.type = WGPUSamplerBindingType_Filtering;
        n++;
    }
    WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    d.entryCount = n;
    d.entries = n > 0u ? e : NULL;
    return H(wgpuDeviceCreateBindGroupLayout(g->device, &d));
}

void bd_dawn_bgl_add_ref(uint64_t bgl) {
    if (bgl) wgpuBindGroupLayoutAddRef(P(WGPUBindGroupLayout, bgl));
}

void bd_dawn_bgl_release(uint64_t bgl) {
    if (bgl) wgpuBindGroupLayoutRelease(P(WGPUBindGroupLayout, bgl));
}

uint64_t bd_dawn_pl_create(uint64_t ctx, uint64_t bgl0, uint64_t bgl1) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !bgl0) return 0;
    WGPUBindGroupLayout arr[2] = { P(WGPUBindGroupLayout, bgl0), P(WGPUBindGroupLayout, bgl1) };
    WGPUPipelineLayoutDescriptor d = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    d.bindGroupLayoutCount = bgl1 ? 2 : 1;
    d.bindGroupLayouts = arr;
    return H(wgpuDeviceCreatePipelineLayout(g->device, &d));
}

void bd_dawn_pl_release(uint64_t pl) {
    if (pl) wgpuPipelineLayoutRelease(P(WGPUPipelineLayout, pl));
}

uint64_t bd_dawn_scene_bg_create(uint64_t ctx, uint64_t bgl, uint64_t ubo_buf, uint32_t ubo_size,
                                 uint64_t b0, uint64_t b1, uint64_t b2) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !bgl) return 0;
    WGPUBindGroupEntry e[4];
    memset(e, 0, sizeof(e));
    e[0].binding = 0; e[0].buffer = P(WGPUBuffer, ubo_buf); e[0].offset = 0; e[0].size = ubo_size;
    e[1].binding = 1; e[1].buffer = P(WGPUBuffer, b0); e[1].offset = 0; e[1].size = WGPU_WHOLE_SIZE;
    e[2].binding = 2; e[2].buffer = P(WGPUBuffer, b1); e[2].offset = 0; e[2].size = WGPU_WHOLE_SIZE;
    e[3].binding = 3; e[3].buffer = P(WGPUBuffer, b2); e[3].offset = 0; e[3].size = WGPU_WHOLE_SIZE;
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = P(WGPUBindGroupLayout, bgl);
    d.entryCount = 4;
    d.entries = e;
    return H(wgpuDeviceCreateBindGroup(g->device, &d));
}

uint64_t bd_dawn_draw_bg_create(uint64_t ctx, uint64_t bgl, uint64_t ubo_buf, uint32_t ubo_size,
                                uint32_t tex_count,
                                uint32_t tb0, uint64_t v0,
                                uint32_t tb1, uint64_t v1,
                                uint32_t tb2, uint64_t v2,
                                int32_t samp_bind, uint64_t samp) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !bgl) return 0;
    WGPUBindGroupEntry e[5];
    memset(e, 0, sizeof(e));
    size_t n = 0;
    if (ubo_size > 0 && ubo_buf) {
        e[n].binding = 0;
        e[n].buffer = P(WGPUBuffer, ubo_buf);
        e[n].offset = 0;
        e[n].size = ubo_size;
        n++;
    }
    uint32_t tbs[3] = { tb0, tb1, tb2 };
    uint64_t vs[3] = { v0, v1, v2 };
    if (tex_count > 3) tex_count = 3;
    for (uint32_t i = 0; i < tex_count; i++) {
        e[n].binding = tbs[i];
        e[n].textureView = P(WGPUTextureView, vs[i]);
        n++;
    }
    if (samp_bind >= 0 && samp) {
        e[n].binding = (uint32_t)samp_bind;
        e[n].sampler = P(WGPUSampler, samp);
        n++;
    }
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = P(WGPUBindGroupLayout, bgl);
    d.entryCount = n;
    d.entries = e;
    return H(wgpuDeviceCreateBindGroup(g->device, &d));
}

uint64_t bd_dawn_draw_bg_create_ex(uint64_t ctx, uint64_t bgl, uint64_t ubo_buf, uint32_t ubo_size,
                                   const uint32_t *bindings, size_t bindings_len,
                                   const uint64_t *views, size_t views_len,
                                   int32_t samp_bind, uint64_t samp) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !bgl || bindings_len != views_len || bindings_len > 6u) return 0;
    if (bindings_len > 0u && (!bindings || !views)) return 0;
    WGPUBindGroupEntry e[8];
    memset(e, 0, sizeof(e));
    size_t n = 0;
    if (ubo_size > 0u && ubo_buf) {
        e[n].binding = 0u;
        e[n].buffer = P(WGPUBuffer, ubo_buf);
        e[n].offset = 0u;
        e[n].size = ubo_size;
        n++;
    }
    for (size_t i = 0; i < bindings_len; i++) {
        if (!views[i]) return 0;
        e[n].binding = bindings[i];
        e[n].textureView = P(WGPUTextureView, views[i]);
        n++;
    }
    if (samp_bind >= 0 && samp) {
        e[n].binding = (uint32_t)samp_bind;
        e[n].sampler = P(WGPUSampler, samp);
        n++;
    }
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = P(WGPUBindGroupLayout, bgl);
    d.entryCount = n;
    d.entries = n > 0u ? e : NULL;
    return H(wgpuDeviceCreateBindGroup(g->device, &d));
}

void bd_dawn_bg_release(uint64_t bg) {
    if (bg) wgpuBindGroupRelease(P(WGPUBindGroup, bg));
}

// ---- Shaders & Pipelines ----------------------------------------------------

typedef struct ErrBuf {
    int    has_err;
    char   buf[2048];
    size_t len;
} ErrBuf;

static void on_pop_scope(WGPUPopErrorScopeStatus st, WGPUErrorType type, WGPUStringView msg,
                         void *u1, void *u2) {
    (void)u2;
    ErrBuf *eb = (ErrBuf *)u1;
    if (st != WGPUPopErrorScopeStatus_Success || type != WGPUErrorType_NoError) {
        eb->has_err = 1;
        if (eb->len == 0 && msg.data && msg.length > 0) {
            size_t n = msg.length < sizeof(eb->buf) - 1 ? msg.length : sizeof(eb->buf) - 1;
            memcpy(eb->buf, msg.data, n);
            eb->buf[n] = '\0';
            eb->len = n;
        }
    }
}

static void on_comp_info(WGPUCompilationInfoRequestStatus st, const WGPUCompilationInfo *info,
                         void *u1, void *u2) {
    (void)u2;
    ErrBuf *eb = (ErrBuf *)u1;
    if (st != WGPUCompilationInfoRequestStatus_Success || !info) return;
    int shown = 0;
    for (size_t i = 0; i < info->messageCount && shown < 4; i++) {
        const WGPUCompilationMessage *m = &info->messages[i];
        if (m->type != WGPUCompilationMessageType_Error) continue;
        eb->has_err = 1;
        size_t rem = sizeof(eb->buf) - 1 - eb->len;
        if (rem < 16) break;
        int w = snprintf(eb->buf + eb->len, rem + 1, "%s%llu:%llu: %.*s",
                         shown > 0 ? " | " : "",
                         (unsigned long long)m->lineNum,
                         (unsigned long long)m->linePos,
                         (int)m->message.length,
                         m->message.data ? m->message.data : "");
        if (w > 0) {
            size_t add = (size_t)w < rem ? (size_t)w : rem;
            eb->len += add;
        }
        shown++;
    }
}

static void copy_err(const ErrBuf *primary, const ErrBuf *fallback,
                     uint8_t *out, size_t cap, uint32_t *len_out) {
    const ErrBuf *src = (primary && primary->len > 0) ? primary : fallback;
    if (!src || src->len == 0) {
        if (len_out) *len_out = 0;
        return;
    }
    size_t n = (out && cap > 0) ? (src->len < cap ? src->len : cap) : 0;
    if (n > 0) memcpy(out, src->buf, n);
    if (len_out) *len_out = (uint32_t)n;
}

uint64_t bd_dawn_shader_create(uint64_t ctx, const uint8_t *wgsl, size_t len, uint32_t validate,
                               uint8_t *err_out, size_t err_cap, uint32_t *err_len_out) {
    if (err_len_out) *err_len_out = 0;
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !wgsl || len == 0) return 0;
    if (validate) wgpuDevicePushErrorScope(g->device, WGPUErrorFilter_Validation);
    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = (WGPUStringView){ .data = (const char *)wgsl, .length = len };
    WGPUShaderModuleDescriptor md = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    md.nextInChain = &src.chain;
    WGPUShaderModule mod = wgpuDeviceCreateShaderModule(g->device, &md);
    if (!validate) return H(mod);

    ErrBuf scope_err = { 0 };
    ErrBuf info_err = { 0 };
    WGPUPopErrorScopeCallbackInfo pcb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_pop_scope,
        .userdata1 = &scope_err,
    };
    WGPUFuture pf = wgpuDevicePopErrorScope(g->device, pcb);
    wait_future(g->instance, pf);
    if (mod) {
        WGPUCompilationInfoCallbackInfo icb = {
            .mode = WGPUCallbackMode_WaitAnyOnly,
            .callback = on_comp_info,
            .userdata1 = &info_err,
        };
        WGPUFuture inf = wgpuShaderModuleGetCompilationInfo(mod, icb);
        wait_future(g->instance, inf);
    }
    if (!mod || scope_err.has_err || info_err.has_err) {
        copy_err(&info_err, &scope_err, err_out, err_cap, err_len_out);
        if (mod) wgpuShaderModuleRelease(mod);
        return 0;
    }
    return H(mod);
}

void bd_dawn_shader_release(uint64_t mod) {
    if (mod) wgpuShaderModuleRelease(P(WGPUShaderModule, mod));
}

typedef struct BdPipeDesc {
    WGPUVertexAttribute          attrs[4];
    WGPUVertexBufferLayout       vbl;
    WGPUBlendState               blend;
    WGPUColorTargetState         targets[2];
    WGPUDepthStencilState        ds;
    WGPUFragmentState            fs;
    WGPURenderPipelineDescriptor pd;
} BdPipeDesc;

static int fill_pipe_desc(BdPipeDesc *d, uint64_t pl, uint64_t mod,
                          uint32_t has_tris_vb, uint32_t premul_blend,
                          uint32_t fmt0, uint32_t fmt1, uint32_t has_depth) {
    WGPUTextureFormat wf0 = map_fmt(fmt0);
    if (wf0 == WGPUTextureFormat_Undefined || wf0 == WGPUTextureFormat_Depth24Plus) return 0;
    WGPUTextureFormat wf1 = WGPUTextureFormat_Undefined;
    if (fmt1 != BD_DAWN_FMT_NONE) {
        wf1 = map_fmt(fmt1);
        if (wf1 == WGPUTextureFormat_Undefined || wf1 == WGPUTextureFormat_Depth24Plus) return 0;
    }
    memset(d, 0, sizeof(*d));
    d->attrs[0] = (WGPUVertexAttribute){ .format = WGPUVertexFormat_Float32x2, .offset = 0,  .shaderLocation = 0 };
    d->attrs[1] = (WGPUVertexAttribute){ .format = WGPUVertexFormat_Float32x2, .offset = 8,  .shaderLocation = 1 };
    d->attrs[2] = (WGPUVertexAttribute){ .format = WGPUVertexFormat_Uint32,    .offset = 16, .shaderLocation = 2 };
    d->attrs[3] = (WGPUVertexAttribute){ .format = WGPUVertexFormat_Float32,   .offset = 20, .shaderLocation = 3 };
    d->vbl = (WGPUVertexBufferLayout){
        .stepMode = WGPUVertexStepMode_Vertex,
        .arrayStride = 24,
        .attributeCount = 4,
        .attributes = d->attrs,
    };
    WGPUBlendComponent premul = {
        .operation = WGPUBlendOperation_Add,
        .srcFactor = WGPUBlendFactor_One,
        .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha,
    };
    d->blend = (WGPUBlendState){ .color = premul, .alpha = premul };
    WGPUColorTargetState target_init = WGPU_COLOR_TARGET_STATE_INIT;
    d->targets[0] = target_init;
    d->targets[0].format = wf0;
    d->targets[0].blend = premul_blend ? &d->blend : NULL;
    d->targets[0].writeMask = WGPUColorWriteMask_All;
    size_t target_count = 1u;
    if (fmt1 != BD_DAWN_FMT_NONE) {
        d->targets[1] = target_init;
        d->targets[1].format = wf1;
        d->targets[1].blend = premul_blend ? &d->blend : NULL;
        d->targets[1].writeMask = WGPUColorWriteMask_All;
        target_count = 2u;
    }

    WGPUFragmentState fs_init = WGPU_FRAGMENT_STATE_INIT;
    d->fs = fs_init;
    d->fs.module = P(WGPUShaderModule, mod);
    d->fs.entryPoint = SV("fs_main");
    d->fs.targetCount = target_count;
    d->fs.targets = d->targets;

    WGPURenderPipelineDescriptor pd_init = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    d->pd = pd_init;
    d->pd.layout = P(WGPUPipelineLayout, pl);
    d->pd.vertex.module = P(WGPUShaderModule, mod);
    d->pd.vertex.entryPoint = SV("vs_main");
    d->pd.vertex.bufferCount = has_tris_vb ? 1 : 0;
    d->pd.vertex.buffers = has_tris_vb ? &d->vbl : NULL;
    d->pd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
    d->pd.primitive.cullMode = WGPUCullMode_None;
    d->pd.multisample.count = 1;
    d->pd.multisample.mask = 0xFFFFFFFFu;
    d->pd.fragment = &d->fs;
    if (has_depth) {
        WGPUDepthStencilState ds_init = WGPU_DEPTH_STENCIL_STATE_INIT;
        d->ds = ds_init;
        d->ds.format = WGPUTextureFormat_Depth24Plus;
        d->ds.depthWriteEnabled = WGPUOptionalBool_True;
        d->ds.depthCompare = WGPUCompareFunction_Less;
        d->pd.depthStencil = &d->ds;
    }
    return 1;
}

// Dawn's default AsyncWorkerThreadPool is fixed at 2 threads and sleeps up to
// 100 ms on teardown. When ImplicitDeviceSynchronization is active,
// wgpuDeviceCreateRenderPipeline is lock-free across PipelineBase::Initialize
// and error-scope stacks are per-thread, so compile on a bounded lazy pool of
// up to 8 workers with immediate shutdown; otherwise fall back to Dawn's async API.
#define BD_PIPE_POOL_MAX 8u

typedef struct AsyncPipeReq {
    struct AsyncPipeReq          *next;
    atomic_uintptr_t              pool; // cleared (0) before done=1 so post-destroy wait never locks freed pool
    int                           used_pool;
    WGPUInstance                  inst;
    WGPUDevice                    dev;
    WGPUPipelineLayout            pl;
    WGPUShaderModule              mod;
    uint32_t                      has_tris_vb;
    uint32_t                      premul_blend;
    uint32_t                      fmt0;
    uint32_t                      fmt1;
    uint32_t                      has_depth;
    WGPUFuture                    fut;
    WGPURenderPipeline            pipe;
    WGPUCreatePipelineAsyncStatus status;
    ErrBuf                        err;
    atomic_int                    done;
} AsyncPipeReq;

typedef struct BdPipePool {
#if defined(_WIN32)
    SRWLOCK            mu;
    CONDITION_VARIABLE work_cv;
    CONDITION_VARIABLE done_cv;
    HANDLE             threads[BD_PIPE_POOL_MAX];
#else
    pthread_mutex_t    mu;
    pthread_cond_t     work_cv;
    pthread_cond_t     done_cv;
    pthread_t          threads[BD_PIPE_POOL_MAX];
#endif
    AsyncPipeReq      *head;
    AsyncPipeReq      *tail;
    uint32_t           queued;
    uint32_t           idle;
    uint32_t           nthreads;
    uint32_t           max_threads;
    int                stop;
} BdPipePool;

static void bd_pool_lock(BdPipePool *p) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&p->mu);
#else
    pthread_mutex_lock(&p->mu);
#endif
}

static void bd_pool_unlock(BdPipePool *p) {
#if defined(_WIN32)
    ReleaseSRWLockExclusive(&p->mu);
#else
    pthread_mutex_unlock(&p->mu);
#endif
}

static void bd_pool_run_req(AsyncPipeReq *r) {
    BdPipeDesc d;
    if (!fill_pipe_desc(&d, H(r->pl), H(r->mod), r->has_tris_vb, r->premul_blend,
                        r->fmt0, r->fmt1, r->has_depth)) {
        wgpuShaderModuleRelease(r->mod);
        wgpuPipelineLayoutRelease(r->pl);
        r->mod = NULL;
        r->pl = NULL;
        r->pipe = NULL;
        r->status = WGPUCreatePipelineAsyncStatus_ValidationError;
        r->err.has_err = 1;
        static const char k_bad_fmt[] = "invalid render pipeline target format";
        memcpy(r->err.buf, k_bad_fmt, sizeof(k_bad_fmt));
        r->err.len = sizeof(k_bad_fmt) - 1u;
        return;
    }
    wgpuDevicePushErrorScope(r->dev, WGPUErrorFilter_Internal);
    wgpuDevicePushErrorScope(r->dev, WGPUErrorFilter_Validation);
    WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(r->dev, &d.pd);
    ErrBuf val_err = { 0 };
    ErrBuf int_err = { 0 };
    WGPUPopErrorScopeCallbackInfo vcb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_pop_scope,
        .userdata1 = &val_err,
    };
    WGPUPopErrorScopeCallbackInfo icb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_pop_scope,
        .userdata1 = &int_err,
    };
    WGPUFuture vf = wgpuDevicePopErrorScope(r->dev, vcb);
    WGPUFuture inf = wgpuDevicePopErrorScope(r->dev, icb);
    int vok = wait_future(r->inst, vf);
    int iok = wait_future(r->inst, inf);
    wgpuShaderModuleRelease(r->mod);
    wgpuPipelineLayoutRelease(r->pl);
    r->mod = NULL;
    r->pl = NULL;

    if (!vok || !iok || int_err.has_err || !pipe) {
        if (pipe) wgpuRenderPipelineRelease(pipe);
        r->pipe = NULL;
        r->status = WGPUCreatePipelineAsyncStatus_InternalError;
        r->err = int_err.has_err ? int_err : val_err;
        r->err.has_err = 1;
    } else if (val_err.has_err) {
        wgpuRenderPipelineRelease(pipe);
        r->pipe = NULL;
        r->status = WGPUCreatePipelineAsyncStatus_ValidationError;
        r->err = val_err;
    } else {
        r->pipe = pipe;
        r->status = WGPUCreatePipelineAsyncStatus_Success;
    }
}

static void bd_pool_worker_loop(BdPipePool *p) {
    bd_pool_lock(p);
    for (;;) {
        while (!p->head && !p->stop) {
            p->idle++;
#if defined(_WIN32)
            SleepConditionVariableSRW(&p->work_cv, &p->mu, INFINITE, 0);
#else
            pthread_cond_wait(&p->work_cv, &p->mu);
#endif
            p->idle--;
        }
        if (p->stop) break;
        AsyncPipeReq *r = p->head;
        p->head = r->next;
        if (!p->head) p->tail = NULL;
        r->next = NULL;
        p->queued--;
        bd_pool_unlock(p);

        bd_pool_run_req(r);

        bd_pool_lock(p);
        // Clear pool before publishing done=1; never touch `r` after done=1.
        atomic_store_explicit(&r->pool, 0u, memory_order_release);
        atomic_store_explicit(&r->done, 1, memory_order_release);
#if defined(_WIN32)
        WakeAllConditionVariable(&p->done_cv);
#else
        pthread_cond_broadcast(&p->done_cv);
#endif
    }
    bd_pool_unlock(p);
}

#if defined(_WIN32)
static DWORD WINAPI bd_pool_thread_entry(LPVOID arg) {
    bd_pool_worker_loop((BdPipePool *)arg);
    return 0;
}
#else
static void *bd_pool_thread_entry(void *arg) {
    bd_pool_worker_loop((BdPipePool *)arg);
    return NULL;
}
#endif

static uint32_t bd_pool_max_workers(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint32_t n = (uint32_t)si.dwNumberOfProcessors;
#else
    long raw = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t n = raw > 0 ? (uint32_t)raw : 2u;
#endif
    if (n < 2u) n = 2u;
    if (n > BD_PIPE_POOL_MAX) n = BD_PIPE_POOL_MAX;
    return n;
}

static BdPipePool *bd_pipe_pool_get(BdDawn *g) {
    if (g->pipe_pool) return g->pipe_pool;
    BdPipePool *p = (BdPipePool *)calloc(1, sizeof(BdPipePool));
    if (!p) return NULL;
#if defined(_WIN32)
    InitializeSRWLock(&p->mu);
    InitializeConditionVariable(&p->work_cv);
    InitializeConditionVariable(&p->done_cv);
#else
    if (pthread_mutex_init(&p->mu, NULL) != 0) { free(p); return NULL; }
    if (pthread_cond_init(&p->work_cv, NULL) != 0) { pthread_mutex_destroy(&p->mu); free(p); return NULL; }
    if (pthread_cond_init(&p->done_cv, NULL) != 0) {
        pthread_cond_destroy(&p->work_cv);
        pthread_mutex_destroy(&p->mu);
        free(p);
        return NULL;
    }
#endif
    p->max_threads = bd_pool_max_workers();
    g->pipe_pool = p;
    return p;
}

static int bd_pipe_pool_submit(BdPipePool *p, AsyncPipeReq *r) {
    bd_pool_lock(p);
    if (p->stop) {
        bd_pool_unlock(p);
        return 0;
    }
    if (p->idle <= p->queued && p->nthreads < p->max_threads) {
#if defined(_WIN32)
        HANDLE th = CreateThread(NULL, 0, bd_pool_thread_entry, p, 0, NULL);
        if (th) p->threads[p->nthreads++] = th;
#else
        pthread_t th;
        if (pthread_create(&th, NULL, bd_pool_thread_entry, p) == 0) {
            p->threads[p->nthreads++] = th;
        }
#endif
    }
    if (p->nthreads == 0u) {
        bd_pool_unlock(p);
        return 0;
    }
    r->used_pool = 1;
    atomic_store_explicit(&r->pool, (uintptr_t)p, memory_order_relaxed);
    atomic_store_explicit(&r->done, 0, memory_order_relaxed);
    r->next = NULL;
    if (p->tail) p->tail->next = r; else p->head = r;
    p->tail = r;
    p->queued++;
#if defined(_WIN32)
    WakeConditionVariable(&p->work_cv);
#else
    pthread_cond_signal(&p->work_cv);
#endif
    bd_pool_unlock(p);
    return 1;
}

static void bd_pipe_pool_destroy(BdPipePool *p) {
    if (!p) return;
    bd_pool_lock(p);
    p->stop = 1;
    // Detach queued unstarted requests so shutdown does not compile the backlog.
    AsyncPipeReq *canceled = p->head;
    p->head = NULL;
    p->tail = NULL;
    p->queued = 0u;
    uint32_t n = p->nthreads;
#if defined(_WIN32)
    WakeAllConditionVariable(&p->work_cv);
#else
    pthread_cond_broadcast(&p->work_cv);
#endif
    bd_pool_unlock(p);

    static const char k_cancel_msg[] = "pipeline compile canceled on shutdown";
    while (canceled) {
        AsyncPipeReq *next = canceled->next;
        canceled->next = NULL;
        if (canceled->mod) { wgpuShaderModuleRelease(canceled->mod); canceled->mod = NULL; }
        if (canceled->pl)  { wgpuPipelineLayoutRelease(canceled->pl); canceled->pl = NULL; }
        canceled->pipe = NULL;
        canceled->status = WGPUCreatePipelineAsyncStatus_CallbackCancelled;
        canceled->err.has_err = 1;
        memcpy(canceled->err.buf, k_cancel_msg, sizeof(k_cancel_msg));
        canceled->err.len = sizeof(k_cancel_msg) - 1u;
        bd_pool_lock(p);
        atomic_store_explicit(&canceled->pool, 0u, memory_order_release);
        atomic_store_explicit(&canceled->done, 1, memory_order_release);
#if defined(_WIN32)
        WakeAllConditionVariable(&p->done_cv);
#else
        pthread_cond_broadcast(&p->done_cv);
#endif
        bd_pool_unlock(p);
        canceled = next;
    }

    // Drain active in-flight workers; each clears r->pool and sets r->done = 1.
    for (uint32_t i = 0; i < n; i++) {
#if defined(_WIN32)
        (void)WaitForSingleObject(p->threads[i], INFINITE);
        CloseHandle(p->threads[i]);
#else
        (void)pthread_join(p->threads[i], NULL);
#endif
    }
#if !defined(_WIN32)
    pthread_cond_destroy(&p->done_cv);
    pthread_cond_destroy(&p->work_cv);
    pthread_mutex_destroy(&p->mu);
#endif
    free(p);
}

static void on_pipe_async(WGPUCreatePipelineAsyncStatus st, WGPURenderPipeline pipe,
                          WGPUStringView msg, void *u1, void *u2) {
    (void)u2;
    AsyncPipeReq *r = (AsyncPipeReq *)u1;
    r->status = st;
    if (st == WGPUCreatePipelineAsyncStatus_Success && pipe) {
        r->pipe = pipe;
    } else {
        if (pipe) wgpuRenderPipelineRelease(pipe);
        r->err.has_err = 1;
        if (msg.data && msg.length > 0) {
            size_t n = msg.length < sizeof(r->err.buf) - 1 ? msg.length : sizeof(r->err.buf) - 1;
            memcpy(r->err.buf, msg.data, n);
            r->err.buf[n] = '\0';
            r->err.len = n;
        }
    }
    atomic_store_explicit(&r->done, 1, memory_order_release);
}

uint64_t bd_dawn_pipeline_create_async_ex(uint64_t ctx, uint64_t pl, uint64_t mod,
                                          uint32_t has_tris_vb, uint32_t premul_blend,
                                          uint32_t fmt0, uint32_t fmt1, uint32_t has_depth) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !pl || !mod) return 0;
    WGPUTextureFormat wf0 = map_fmt(fmt0);
    if (wf0 == WGPUTextureFormat_Undefined || wf0 == WGPUTextureFormat_Depth24Plus) return 0;
    if (fmt1 != BD_DAWN_FMT_NONE) {
        WGPUTextureFormat wf1 = map_fmt(fmt1);
        if (wf1 == WGPUTextureFormat_Undefined || wf1 == WGPUTextureFormat_Depth24Plus) return 0;
    }
    AsyncPipeReq *r = (AsyncPipeReq *)calloc(1, sizeof(AsyncPipeReq));
    if (!r) return 0;
    atomic_init(&r->pool, 0u);
    atomic_init(&r->done, 0);
    if (g->thread_safe && g->instance) {
        BdPipePool *pool = bd_pipe_pool_get(g);
        if (pool) {
            r->inst = g->instance;
            r->dev = g->device;
            r->pl = P(WGPUPipelineLayout, pl);
            r->mod = P(WGPUShaderModule, mod);
            r->has_tris_vb = has_tris_vb;
            r->premul_blend = premul_blend;
            r->fmt0 = fmt0;
            r->fmt1 = fmt1;
            r->has_depth = has_depth;
            wgpuPipelineLayoutAddRef(r->pl);
            wgpuShaderModuleAddRef(r->mod);
            if (bd_pipe_pool_submit(pool, r)) return H(r);
            r->used_pool = 0;
            atomic_store_explicit(&r->pool, 0u, memory_order_relaxed);
            wgpuShaderModuleRelease(r->mod);
            wgpuPipelineLayoutRelease(r->pl);
            r->pl = NULL;
            r->mod = NULL;
        }
    }
    BdPipeDesc d;
    if (!fill_pipe_desc(&d, pl, mod, has_tris_vb, premul_blend, fmt0, fmt1, has_depth)) {
        free(r);
        return 0;
    }
    WGPUCreateRenderPipelineAsyncCallbackInfo cb = WGPU_CREATE_RENDER_PIPELINE_ASYNC_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_WaitAnyOnly;
    cb.callback = on_pipe_async;
    cb.userdata1 = r;
    r->fut = wgpuDeviceCreateRenderPipelineAsync(g->device, &d.pd, cb);
    if (r->fut.id == 0) {
        free(r);
        return 0;
    }
    return H(r);
}

uint64_t bd_dawn_pipeline_create_async(uint64_t ctx, uint64_t pl, uint64_t mod,
                                       uint32_t has_tris_vb, uint32_t premul_blend, uint32_t fmt) {
    return bd_dawn_pipeline_create_async_ex(ctx, pl, mod, has_tris_vb, premul_blend,
                                            fmt, BD_DAWN_FMT_NONE, 0u);
}

uint64_t bd_dawn_pipeline_wait_async(uint64_t ctx, uint64_t req,
                                     uint8_t *err_out, size_t err_cap, uint32_t *err_len_out) {
    if (err_len_out) *err_len_out = 0;
    AsyncPipeReq *r = P(AsyncPipeReq *, req);
    if (!r) return 0;
    BdDawn *g = P(BdDawn *, ctx);
    if (!atomic_load_explicit(&r->done, memory_order_acquire)) {
        if (r->used_pool) {
            BdPipePool *p = (BdPipePool *)atomic_load_explicit(&r->pool, memory_order_acquire);
            if (p) {
                bd_pool_lock(p);
                while (!atomic_load_explicit(&r->done, memory_order_acquire)) {
#if defined(_WIN32)
                    SleepConditionVariableSRW(&p->done_cv, &p->mu, INFINITE, 0);
#else
                    pthread_cond_wait(&p->done_cv, &p->mu);
#endif
                }
                bd_pool_unlock(p);
            } else {
                // Worker or pool shutdown cleared r->pool right before publishing r->done = 1.
                while (!atomic_load_explicit(&r->done, memory_order_acquire)) {
#if defined(_WIN32)
                    Sleep(0);
#else
                    sched_yield();
#endif
                }
            }
        } else if (g && g->instance && r->fut.id != 0u) {
            (void)wait_future(g->instance, r->fut);
        }
    }
    int is_done = atomic_load_explicit(&r->done, memory_order_acquire);
    WGPURenderPipeline pipe = r->pipe;
    if (!pipe || r->err.has_err) {
        if (!is_done || r->status == WGPUCreatePipelineAsyncStatus_InternalError) {
            if (g) atomic_fetch_add_explicit(&g->err_count, 1u, memory_order_relaxed);
            fprintf(stderr, "bleed: dawn async pipeline compile failed (%s)\n",
                    r->err.len > 0 ? r->err.buf : (!is_done ? "wait incomplete" : "internal error"));
        }
        copy_err(&r->err, NULL, err_out, err_cap, err_len_out);
        if (pipe) { wgpuRenderPipelineRelease(pipe); pipe = NULL; }
    }
    // Only free once the worker or Dawn has finished so teardown cannot touch freed memory.
    if (is_done) free(r);
    return H(pipe);
}

void bd_dawn_pipeline_cancel_queued(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->pipe_pool) return;
    BdPipePool *p = g->pipe_pool;
    g->pipe_pool = NULL;
    bd_pipe_pool_destroy(p);
}

uint64_t bd_dawn_pipeline_create_ex(uint64_t ctx, uint64_t pl, uint64_t mod,
                                    uint32_t has_tris_vb, uint32_t premul_blend,
                                    uint32_t fmt0, uint32_t fmt1, uint32_t has_depth,
                                    uint32_t validate, uint8_t *err_out, size_t err_cap, uint32_t *err_len_out) {
    if (err_len_out) *err_len_out = 0;
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !pl || !mod) return 0;
    BdPipeDesc d;
    if (!fill_pipe_desc(&d, pl, mod, has_tris_vb, premul_blend, fmt0, fmt1, has_depth)) {
        ErrBuf bad = { 0 };
        static const char k_bad_fmt[] = "invalid render pipeline target format";
        bad.has_err = 1;
        memcpy(bad.buf, k_bad_fmt, sizeof(k_bad_fmt));
        bad.len = sizeof(k_bad_fmt) - 1u;
        copy_err(&bad, NULL, err_out, err_cap, err_len_out);
        return 0;
    }

    if (validate) wgpuDevicePushErrorScope(g->device, WGPUErrorFilter_Validation);
    WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(g->device, &d.pd);
    if (!validate) return H(pipe);

    ErrBuf scope_err = { 0 };
    WGPUPopErrorScopeCallbackInfo pcb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_pop_scope,
        .userdata1 = &scope_err,
    };
    wait_future(g->instance, wgpuDevicePopErrorScope(g->device, pcb));
    if (!pipe || scope_err.has_err) {
        copy_err(&scope_err, NULL, err_out, err_cap, err_len_out);
        if (pipe) wgpuRenderPipelineRelease(pipe);
        return 0;
    }
    return H(pipe);
}

uint64_t bd_dawn_pipeline_create(uint64_t ctx, uint64_t pl, uint64_t mod,
                                 uint32_t has_tris_vb, uint32_t premul_blend, uint32_t fmt,
                                 uint32_t validate, uint8_t *err_out, size_t err_cap, uint32_t *err_len_out) {
    return bd_dawn_pipeline_create_ex(ctx, pl, mod, has_tris_vb, premul_blend,
                                      fmt, BD_DAWN_FMT_NONE, 0u,
                                      validate, err_out, err_cap, err_len_out);
}

void bd_dawn_pipeline_release(uint64_t pipe) {
    if (pipe) wgpuRenderPipelineRelease(P(WGPURenderPipeline, pipe));
}

// ---- Command Encoder & Render Pass ------------------------------------------

uint64_t bd_dawn_enc_create(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device) return 0;
    return H(wgpuDeviceCreateCommandEncoder(g->device, NULL));
}

uint32_t bd_dawn_enc_submit_checked(uint64_t ctx, uint64_t enc) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!enc) return 0u;
    WGPUCommandEncoder e = P(WGPUCommandEncoder, enc);
    uint32_t ok = 0u;
    if (g && g->queue && !bd_dawn_is_lost(ctx)) {
        WGPUCommandBuffer cb = wgpuCommandEncoderFinish(e, NULL);
        if (cb) {
            wgpuQueueSubmit(g->queue, 1, &cb);
            wgpuCommandBufferRelease(cb);
            ok = bd_dawn_is_lost(ctx) ? 0u : 1u;
        }
    }
    wgpuCommandEncoderRelease(e);
    return ok;
}

void bd_dawn_enc_submit(uint64_t ctx, uint64_t enc) {
    (void)bd_dawn_enc_submit_checked(ctx, enc);
}

void bd_dawn_enc_discard(uint64_t enc) {
    if (enc) wgpuCommandEncoderRelease(P(WGPUCommandEncoder, enc));
}

void bd_dawn_enc_copy_buf(uint64_t enc, uint64_t src, uint64_t src_off,
                          uint64_t dst, uint64_t dst_off, uint64_t size) {
    if (!enc || !src || !dst || size == 0u) return;
    wgpuCommandEncoderCopyBufferToBuffer(
        P(WGPUCommandEncoder, enc),
        P(WGPUBuffer, src), src_off,
        P(WGPUBuffer, dst), dst_off,
        size);
}

void bd_dawn_enc_copy_tex(uint64_t enc, uint64_t src, uint32_t sx, uint32_t sy,
                          uint64_t dst, uint32_t dx, uint32_t dy, uint32_t w, uint32_t h) {
    if (!enc || !src || !dst || w == 0 || h == 0) return;
    WGPUTexelCopyTextureInfo s = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    s.texture = P(WGPUTexture, src);
    s.origin = (WGPUOrigin3D){ sx, sy, 0 };
    s.aspect = WGPUTextureAspect_All;
    WGPUTexelCopyTextureInfo d = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    d.texture = P(WGPUTexture, dst);
    d.origin = (WGPUOrigin3D){ dx, dy, 0 };
    d.aspect = WGPUTextureAspect_All;
    WGPUExtent3D ext = { w, h, 1 };
    wgpuCommandEncoderCopyTextureToTexture(P(WGPUCommandEncoder, enc), &s, &d, &ext);
}

void bd_dawn_enc_copy_tex_to_buf_ex(uint64_t enc, uint64_t src, uint32_t mip,
                                    uint32_t sx, uint32_t sy, uint32_t sz,
                                    uint64_t buf, uint64_t buf_off,
                                    uint32_t bpr, uint32_t rows, uint32_t w, uint32_t h) {
    if (!enc || !src || !buf || w == 0u || h == 0u) return;
    WGPUTexelCopyTextureInfo s = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    s.texture = P(WGPUTexture, src);
    s.mipLevel = mip;
    s.origin = (WGPUOrigin3D){ sx, sy, sz };
    s.aspect = WGPUTextureAspect_All;
    WGPUTexelCopyBufferInfo d = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    d.buffer = P(WGPUBuffer, buf);
    d.layout.offset = buf_off;
    d.layout.bytesPerRow = bpr;
    d.layout.rowsPerImage = rows;
    WGPUExtent3D ext = { w, h, 1u };
    wgpuCommandEncoderCopyTextureToBuffer(P(WGPUCommandEncoder, enc), &s, &d, &ext);
}

void bd_dawn_enc_copy_tex_to_buf(uint64_t enc, uint64_t src, uint32_t sx, uint32_t sy,
                                 uint64_t buf, uint32_t bpr, uint32_t rows, uint32_t w, uint32_t h) {
    bd_dawn_enc_copy_tex_to_buf_ex(enc, src, 0u, sx, sy, 0u, buf, 0u, bpr, rows, w, h);
}

void bd_dawn_enc_copy_buf_to_tex(uint64_t enc, uint64_t buf, uint64_t buf_off,
                                 uint32_t bpr, uint32_t rows,
                                 uint64_t dst, uint32_t mip,
                                 uint32_t dx, uint32_t dy, uint32_t dz,
                                 uint32_t w, uint32_t h) {
    if (!enc || !buf || !dst || w == 0u || h == 0u) return;
    WGPUTexelCopyBufferInfo s = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    s.buffer = P(WGPUBuffer, buf);
    s.layout.offset = buf_off;
    s.layout.bytesPerRow = bpr;
    s.layout.rowsPerImage = rows;
    WGPUTexelCopyTextureInfo d = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    d.texture = P(WGPUTexture, dst);
    d.mipLevel = mip;
    d.origin = (WGPUOrigin3D){ dx, dy, dz };
    d.aspect = WGPUTextureAspect_All;
    WGPUExtent3D ext = { w, h, 1u };
    wgpuCommandEncoderCopyBufferToTexture(P(WGPUCommandEncoder, enc), &s, &d, &ext);
}

uint64_t bd_dawn_pass_begin(uint64_t enc, uint64_t view, uint32_t do_clear,
                            float r, float g, float b, float a) {
    if (!enc || !view) return 0;
    WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    ca.view = P(WGPUTextureView, view);
    ca.loadOp = do_clear ? WGPULoadOp_Clear : WGPULoadOp_Load;
    ca.storeOp = WGPUStoreOp_Store;
    ca.clearValue = (WGPUColor){ (double)r, (double)g, (double)b, (double)a };
    WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    rd.colorAttachmentCount = 1;
    rd.colorAttachments = &ca;
    return H(wgpuCommandEncoderBeginRenderPass(P(WGPUCommandEncoder, enc), &rd));
}

uint64_t bd_dawn_pass_begin_mrt(uint64_t enc, uint64_t c0_view, uint64_t c1_view, uint64_t depth_view,
                                uint32_t clear_mask,
                                float c0r, float c0g, float c0b, float c0a,
                                float c1r, float c1g, float c1b, float c1a,
                                float depth_clear) {
    if (!enc || !c0_view) return 0;
    WGPURenderPassColorAttachment ca_init = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    WGPURenderPassColorAttachment cas[2];
    cas[0] = ca_init;
    cas[0].view = P(WGPUTextureView, c0_view);
    cas[0].loadOp = (clear_mask & 1u) ? WGPULoadOp_Clear : WGPULoadOp_Load;
    cas[0].storeOp = WGPUStoreOp_Store;
    cas[0].clearValue = (WGPUColor){ (double)c0r, (double)c0g, (double)c0b, (double)c0a };
    size_t ca_count = 1u;
    if (c1_view) {
        cas[1] = ca_init;
        cas[1].view = P(WGPUTextureView, c1_view);
        cas[1].loadOp = (clear_mask & 2u) ? WGPULoadOp_Clear : WGPULoadOp_Load;
        cas[1].storeOp = WGPUStoreOp_Store;
        cas[1].clearValue = (WGPUColor){ (double)c1r, (double)c1g, (double)c1b, (double)c1a };
        ca_count = 2u;
    }
    WGPURenderPassDepthStencilAttachment dsa = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    WGPURenderPassDescriptor rd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    rd.colorAttachmentCount = ca_count;
    rd.colorAttachments = cas;
    if (depth_view) {
        dsa.view = P(WGPUTextureView, depth_view);
        dsa.depthLoadOp = (clear_mask & 4u) ? WGPULoadOp_Clear : WGPULoadOp_Load;
        dsa.depthStoreOp = WGPUStoreOp_Store;
        dsa.depthClearValue = depth_clear;
        dsa.depthReadOnly = 0;
        rd.depthStencilAttachment = &dsa;
    }
    return H(wgpuCommandEncoderBeginRenderPass(P(WGPUCommandEncoder, enc), &rd));
}

void bd_dawn_pass_end(uint64_t pass) {
    if (!pass) return;
    WGPURenderPassEncoder p = P(WGPURenderPassEncoder, pass);
    wgpuRenderPassEncoderEnd(p);
    wgpuRenderPassEncoderRelease(p);
}

void bd_dawn_pass_viewport(uint64_t pass, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (pass) wgpuRenderPassEncoderSetViewport(P(WGPURenderPassEncoder, pass),
                                               (float)x, (float)y, (float)w, (float)h, 0.0f, 1.0f);
}

void bd_dawn_pass_scissor(uint64_t pass, uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    if (pass) wgpuRenderPassEncoderSetScissorRect(P(WGPURenderPassEncoder, pass), x, y, w, h);
}

void bd_dawn_pass_set_pipeline(uint64_t pass, uint64_t pipe) {
    if (pass && pipe) wgpuRenderPassEncoderSetPipeline(P(WGPURenderPassEncoder, pass), P(WGPURenderPipeline, pipe));
}

void bd_dawn_pass_set_vb(uint64_t pass, uint32_t slot, uint64_t buf) {
    if (pass && buf) wgpuRenderPassEncoderSetVertexBuffer(P(WGPURenderPassEncoder, pass), slot,
                                                          P(WGPUBuffer, buf), 0, WGPU_WHOLE_SIZE);
}

void bd_dawn_pass_set_ib_u32(uint64_t pass, uint64_t buf) {
    if (pass && buf) wgpuRenderPassEncoderSetIndexBuffer(P(WGPURenderPassEncoder, pass),
                                                         P(WGPUBuffer, buf), WGPUIndexFormat_Uint32,
                                                         0, WGPU_WHOLE_SIZE);
}

void bd_dawn_pass_set_bg_dyn(uint64_t pass, uint32_t group, uint64_t bg, uint32_t dyn_off) {
    if (pass && bg) wgpuRenderPassEncoderSetBindGroup(P(WGPURenderPassEncoder, pass), group,
                                                      P(WGPUBindGroup, bg), 1, &dyn_off);
}

void bd_dawn_pass_set_bg(uint64_t pass, uint32_t group, uint64_t bg) {
    if (pass && bg) wgpuRenderPassEncoderSetBindGroup(P(WGPURenderPassEncoder, pass), group,
                                                      P(WGPUBindGroup, bg), 0, NULL);
}

void bd_dawn_pass_draw(uint64_t pass, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    if (pass) wgpuRenderPassEncoderDraw(P(WGPURenderPassEncoder, pass), vc, ic, fv, fi);
}

void bd_dawn_pass_draw_indexed(uint64_t pass, uint32_t ic, uint32_t inst, uint32_t fi,
                               int32_t bv, uint32_t f_inst) {
    if (pass) wgpuRenderPassEncoderDrawIndexed(P(WGPURenderPassEncoder, pass), ic, inst, fi, bv, f_inst);
}

// ---- Zero-Copy Present Surface Ring + Readback Fallback ---------------------

#if defined(__APPLE__)
static int init_iosurface_slot(BdDawn *g, PresentSlot *s, uint32_t w, uint32_t h) {
    CFMutableDictionaryRef props = CFDictionaryCreateMutable(
        NULL, 4, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (!props) return 0;
    CFStringRef keys[4] = {
        kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement, kIOSurfacePixelFormat
    };
    int32_t vals[4] = { (int32_t)w, (int32_t)h, 4, (int32_t)kCVPixelFormatType_32RGBA };
    for (int i = 0; i < 4; i++) {
        CFNumberRef num = CFNumberCreate(NULL, kCFNumberSInt32Type, &vals[i]);
        if (!num) { CFRelease(props); return 0; }
        CFDictionarySetValue(props, keys[i], num);
        CFRelease(num);
    }
    s->iosurface = IOSurfaceCreate(props);
    CFRelease(props);
    if (!s->iosurface) return 0;

    WGPUSharedTextureMemoryIOSurfaceDescriptor io = WGPU_SHARED_TEXTURE_MEMORY_IO_SURFACE_DESCRIPTOR_INIT;
    io.ioSurface = s->iosurface;
    WGPUSharedTextureMemoryDescriptor desc = WGPU_SHARED_TEXTURE_MEMORY_DESCRIPTOR_INIT;
    desc.nextInChain = &io.chain;
    s->shared = wgpuDeviceImportSharedTextureMemory(g->device, &desc);
    if (!s->shared) { free_present_slot(s); return 0; }

    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ w, h, 1 };
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    s->tex = wgpuSharedTextureMemoryCreateTexture(s->shared, &td);
    if (!s->tex) { free_present_slot(s); return 0; }
    s->view = wgpuTextureCreateView(s->tex, NULL);
    if (!s->view) { free_present_slot(s); return 0; }
    s->initialized = 0;
    return 1;
}
#elif defined(_WIN32)
static int init_dxgi_slot(BdDawn *g, PresentSlot *s, uint32_t w, uint32_t h) {
    ID3D12Device *ui_dev = P(ID3D12Device *, blood_win_d3d12_device(g->ui_host));
    if (!ui_dev) return 0;
    // Dawn imports a typed UNORM texture. The UI samples it through an sRGB
    // SRV, which requires fully typed format casting on this D3D12 device.
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options = {0};
    if (FAILED(ID3D12Device_CheckFeatureSupport(ui_dev, D3D12_FEATURE_D3D12_OPTIONS3,
                                               &options, sizeof(options))) ||
        !options.CastingFullyTypedFormatSupported) return 0;
    D3D12_HEAP_PROPERTIES hp;
    memset(&hp, 0, sizeof(hp));
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd;
    memset(&rd, 0, sizeof(rd));
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rd.SampleDesc.Count = 1;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    HRESULT hr = ID3D12Device_CreateCommittedResource(
        ui_dev, &hp, D3D12_HEAP_FLAG_SHARED, &rd,
        D3D12_RESOURCE_STATE_COMMON, NULL, &IID_ID3D12Resource, (void **)&s->d3d_res);
    if (FAILED(hr) || !s->d3d_res) return 0;
    hr = ID3D12Device_CreateSharedHandle(
        ui_dev, (ID3D12DeviceChild *)s->d3d_res, NULL, GENERIC_ALL, NULL, &s->shared_handle);
    if (FAILED(hr) || !s->shared_handle) { free_present_slot(s); return 0; }

    WGPUSharedTextureMemoryDXGISharedHandleDescriptor dx =
        WGPU_SHARED_TEXTURE_MEMORY_DXGI_SHARED_HANDLE_DESCRIPTOR_INIT;
    dx.handle = s->shared_handle;
    dx.useKeyedMutex = 0;
    WGPUSharedTextureMemoryDescriptor desc = WGPU_SHARED_TEXTURE_MEMORY_DESCRIPTOR_INIT;
    desc.nextInChain = &dx.chain;
    s->shared = wgpuDeviceImportSharedTextureMemory(g->device, &desc);
    if (!s->shared) { free_present_slot(s); return 0; }
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ w, h, 1 };
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    s->tex = wgpuSharedTextureMemoryCreateTexture(s->shared, &td);
    if (!s->tex) { free_present_slot(s); return 0; }
    s->view = wgpuTextureCreateView(s->tex, NULL);
    if (!s->view) { free_present_slot(s); return 0; }
    s->initialized = 0;
    return 1;
}
#endif

static int init_plain_slot(BdDawn *g, PresentSlot *s, uint32_t w, uint32_t h, int with_srgb_view) {
    WGPUTextureFormat vf[1] = { WGPUTextureFormat_RGBA8UnormSrgb };
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc |
               WGPUTextureUsage_CopyDst | (with_srgb_view ? WGPUTextureUsage_TextureBinding : 0);
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ w, h, 1 };
    td.format = WGPUTextureFormat_RGBA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    if (with_srgb_view) {
        td.viewFormatCount = 1;
        td.viewFormats = vf;
    }
    s->tex = wgpuDeviceCreateTexture(g->device, &td);
    if (!s->tex) return 0;
    s->view = wgpuTextureCreateView(s->tex, NULL);
    if (!s->view) { free_present_slot(s); return 0; }
    if (with_srgb_view) {
        WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        vd.format = WGPUTextureFormat_RGBA8UnormSrgb;
        vd.dimension = WGPUTextureViewDimension_2D;
        vd.mipLevelCount = 1;
        vd.arrayLayerCount = 1;
        s->srgb_view = wgpuTextureCreateView(s->tex, &vd);
        if (!s->srgb_view) { free_present_slot(s); return 0; }
    }
    s->initialized = 0;
    return 1;
}

uint32_t bd_dawn_present_configure(uint64_t ctx, uint32_t w, uint32_t h) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || w == 0 || h == 0) return 0u;
    if (w > g->max_tex_dim) w = g->max_tex_dim;
    if (h > g->max_tex_dim) h = g->max_tex_dim;
    if (g->pres_w == w && g->pres_h == h && g->ring[0].tex) return 1u;
    free_present_ring(g);
    g->pres_w = w;
    g->pres_h = h;
    g->pres_cursor = 0;
    return 1u;
}

uint64_t bd_dawn_present_begin(uint64_t ctx) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || g->pres_w == 0 || g->pres_h == 0) return 0;
    uint32_t idx = g->pres_cursor % BD_PRESENT_RING;
    if (g->present_mode == BD_DAWN_PRESENT_READBACK) {
        idx = 0;
        if (g->ring[0].shared) free_present_slot(&g->ring[0]);
    }
#if defined(__APPLE__)
    else if (g->present_mode == BD_DAWN_PRESENT_IOSURFACE) {
        // Prefer a ring slot not currently retained by pkg/ui's Metal command buffers.
        int found = -1;
        for (uint32_t k = 0; k < BD_PRESENT_RING; k++) {
            uint32_t c = (g->pres_cursor + k) % BD_PRESENT_RING;
            if (!g->ring[c].iosurface || !IOSurfaceIsInUse(g->ring[c].iosurface)) {
                found = (int)c;
                break;
            }
        }
        if (found >= 0) {
            idx = (uint32_t)found;
        } else {
            // All 3 surfaces are still in flight; replace the oldest slot (Metal retains the old one).
            free_present_slot(&g->ring[idx]);
        }
    }
#endif
    PresentSlot *s = &g->ring[idx];
    if (!s->tex) {
        int ok = 0;
#if defined(__APPLE__)
        if (g->present_mode == BD_DAWN_PRESENT_IOSURFACE) {
            ok = init_iosurface_slot(g, s, g->pres_w, g->pres_h);
            if (!ok) {
                fprintf(stderr, "bleed-dawn: IOSurface import failed; falling back to readback\n");
                g->present_mode = BD_DAWN_PRESENT_READBACK;
                idx = 0; s = &g->ring[0];
                free_present_slot(s);
            }
        }
#elif defined(_WIN32)
        if (g->present_mode == BD_DAWN_PRESENT_DXGI) {
            ok = init_dxgi_slot(g, s, g->pres_w, g->pres_h);
            if (!ok) {
                fprintf(stderr, "bleed-dawn: DXGI shared handle failed; falling back to readback\n");
                g->present_mode = BD_DAWN_PRESENT_READBACK;
                idx = 0; s = &g->ring[0];
                free_present_slot(s);
            }
        }
#endif
        if (!ok) {
            int srgb = (g->present_mode == BD_DAWN_PRESENT_WGPU_VIEW);
            ok = init_plain_slot(g, s, g->pres_w, g->pres_h, srgb);
            if (!ok) return 0;
        }
    }

    if (s->shared) {
        WGPUSharedTextureMemoryBeginAccessDescriptor ba = WGPU_SHARED_TEXTURE_MEMORY_BEGIN_ACCESS_DESCRIPTOR_INIT;
        ba.concurrentRead = 0;
        ba.initialized = 0; // Present pass always clears/overwrites the entire surface.
        if (wgpuSharedTextureMemoryBeginAccess(s->shared, s->tex, &ba) != WGPUStatus_Success) {
            fprintf(stderr, "bleed-dawn: SharedTextureMemory BeginAccess failed\n");
            free_present_slot(s);
            if (idx != 0) free_present_slot(&g->ring[0]);
            g->present_mode = BD_DAWN_PRESENT_READBACK;
            if (!init_plain_slot(g, &g->ring[0], g->pres_w, g->pres_h, 0)) return 0;
            g->pres_active = 0;
            return H(g->ring[0].view);
        }
    }

    g->pres_active = (int)idx;
    g->pres_cursor = (idx + 1u) % BD_PRESENT_RING;
    return H(s->view);
}

uint32_t bd_dawn_present_end_and_bind(uint64_t ctx, uint64_t ui_host, uint32_t slot) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || g->pres_active < 0) return BD_DAWN_BIND_ERR;
    PresentSlot *s = &g->ring[g->pres_active];

    if (s->shared) {
        WGPUSharedTextureMemoryEndAccessState end = WGPU_SHARED_TEXTURE_MEMORY_END_ACCESS_STATE_INIT;
        WGPUStatus st = wgpuSharedTextureMemoryEndAccess(s->shared, s->tex, &end);
        int ok = (st == WGPUStatus_Success && end.initialized);
#if defined(_WIN32)
        uint64_t fence_handle = 0;
        uint64_t fence_val = 0;
        if (ok && end.fenceCount == 1 && end.fences && end.signaledValues) {
            WGPUSharedFenceDXGISharedHandleExportInfo dx_fi =
                WGPU_SHARED_FENCE_DXGI_SHARED_HANDLE_EXPORT_INFO_INIT;
            WGPUSharedFenceExportInfo fi = WGPU_SHARED_FENCE_EXPORT_INFO_INIT;
            fi.nextInChain = &dx_fi.chain;
            wgpuSharedFenceExportInfo(end.fences[0], &fi);
            if (dx_fi.handle) {
                fence_handle = H(dx_fi.handle);
                fence_val = end.signaledValues[0];
            }
        }
        uint32_t bound = 0;
        if (ok && ui_host && s->shared_handle && (fence_handle || bd_dawn_wait_idle(ctx))) {
            bound = (uint32_t)blood_win_set_external_d3d12_handle_synced(
                ui_host, slot, H(s->shared_handle), g->pres_w, g->pres_h,
                BD_UI_EXT_PREMULTIPLIED, fence_handle, fence_val);
        }
        wgpuSharedTextureMemoryEndAccessStateFreeMembers(end);
        s->initialized = ok;
        if (bound) {
            g->pres_active = -1;
            return BD_DAWN_BIND_ZEROCOPY;
        }
        // Keep this slot for the current frame's readback. Next frame starts
        // with a plain texture even if another shared slot was already live.
        g->present_mode = BD_DAWN_PRESENT_READBACK;
        if (!ok) {
            g->pres_active = -1;
            return BD_DAWN_BIND_ERR;
        }
        return BD_DAWN_BIND_READBACK;
#elif defined(__APPLE__)
        wgpuSharedTextureMemoryEndAccessStateFreeMembers(end);
        s->initialized = ok;
        if (!ok || !ui_host || !s->iosurface) {
            g->pres_active = -1;
            return BD_DAWN_BIND_ERR;
        }
        // pkg/ui's macOS host does not consume an MTLSharedEvent, so finish Dawn's
        // queue before handing the IOSurface to pkg/ui's Metal queue.
        if (!bd_dawn_wait_idle(ctx)) {
            g->pres_active = -1;
            return BD_DAWN_BIND_ERR;
        }
        uint64_t bound = blood_mac_set_external_texture(
            ui_host, slot, BD_UI_EXT_SOURCE_SURFACE, H(s->iosurface), BD_UI_EXT_PREMULTIPLIED);
        if (bound == 1u) {
            g->pres_active = -1;
            return BD_DAWN_BIND_ZEROCOPY;
        }
        return BD_DAWN_BIND_READBACK;
#else
        wgpuSharedTextureMemoryEndAccessStateFreeMembers(end);
        (void)ok;
#endif
    }

#if defined(__linux__)
    if (g->present_mode == BD_DAWN_PRESENT_WGPU_VIEW && s->srgb_view && ui_host) {
        uint64_t bound = blood_linux_set_external_wgpu_texture(
            ui_host, slot, H(s->srgb_view), g->pres_w, g->pres_h, BD_UI_EXT_PREMULTIPLIED);
        if (bound == 1u) {
            s->initialized = 1;
            g->pres_active = -1;
            return BD_DAWN_BIND_ZEROCOPY;
        }
    }
#endif
    return BD_DAWN_BIND_READBACK;
}

uint32_t bd_dawn_present_readback(uint64_t ctx, uint8_t *out_rgba, size_t out_len) {
    BdDawn *g = P(BdDawn *, ctx);
    if (!g || !g->device || !out_rgba || g->pres_w == 0 || g->pres_h == 0) return 0u;
    if (g->pres_active < 0) return 0u;
    PresentSlot *s = &g->ring[g->pres_active];
    g->pres_active = -1;
    if (!s->tex) return 0u;
    uint32_t w = g->pres_w, h = g->pres_h;
    if ((uint64_t)w * (uint64_t)h * 4u > (uint64_t)out_len) return 0u;
    uint32_t bpr = (w * 4u + 255u) & ~255u;
    uint64_t need = (uint64_t)bpr * (uint64_t)h;
    if (!g->readback_buf || g->readback_cap < need) {
        if (g->readback_buf) wgpuBufferRelease(g->readback_buf);
        WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
        bd.size = need;
        bd.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
        g->readback_buf = wgpuDeviceCreateBuffer(g->device, &bd);
        if (!g->readback_buf) return 0u;
        g->readback_cap = need;
        g->readback_bpr = bpr;
    }
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->device, NULL);
    if (!enc) return 0u;
    // A failed UI bind follows EndAccess. Obtain a new read lease before
    // copying the initialized shared image, then release it after submission.
    if (s->shared) {
        WGPUSharedTextureMemoryBeginAccessDescriptor ba = WGPU_SHARED_TEXTURE_MEMORY_BEGIN_ACCESS_DESCRIPTOR_INIT;
        ba.initialized = 1;
        if (!s->initialized || !bd_dawn_wait_idle(ctx) ||
            wgpuSharedTextureMemoryBeginAccess(s->shared, s->tex, &ba) != WGPUStatus_Success) {
            wgpuCommandEncoderRelease(enc);
            return 0u;
        }
    }
    bd_dawn_enc_copy_tex_to_buf(H(enc), H(s->tex), 0, 0, H(g->readback_buf), bpr, h, w, h);
    bd_dawn_enc_submit(ctx, H(enc));
    if (s->shared) {
        WGPUSharedTextureMemoryEndAccessState end = WGPU_SHARED_TEXTURE_MEMORY_END_ACCESS_STATE_INIT;
        WGPUStatus status = wgpuSharedTextureMemoryEndAccess(s->shared, s->tex, &end);
        wgpuSharedTextureMemoryEndAccessStateFreeMembers(end);
        if (status != WGPUStatus_Success) return 0u;
    }

    uint32_t ok = 0u;
    WGPUBufferMapCallbackInfo cb = {
        .mode = WGPUCallbackMode_WaitAnyOnly,
        .callback = on_mapped,
        .userdata1 = &ok,
    };
    if (!wait_future(g->instance, wgpuBufferMapAsync(g->readback_buf, WGPUMapMode_Read, 0, (size_t)need, cb)) || !ok) {
        return 0u;
    }
    const uint8_t *src = (const uint8_t *)wgpuBufferGetConstMappedRange(g->readback_buf, 0, (size_t)need);
    if (!src) {
        wgpuBufferUnmap(g->readback_buf);
        return 0u;
    }
    // Convert premultiplied RGBA8 to straight RGBA8 for Window.upload_external.
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *sr = src + (size_t)y * bpr;
        uint8_t *dr = out_rgba + (size_t)y * w * 4u;
        for (uint32_t x = 0; x < w; x++) {
            uint32_t a = sr[x * 4u + 3u];
            if (a == 255u) {
                dr[x * 4u + 0u] = sr[x * 4u + 0u];
                dr[x * 4u + 1u] = sr[x * 4u + 1u];
                dr[x * 4u + 2u] = sr[x * 4u + 2u];
                dr[x * 4u + 3u] = 255u;
            } else if (a == 0u) {
                dr[x * 4u + 0u] = dr[x * 4u + 1u] = dr[x * 4u + 2u] = dr[x * 4u + 3u] = 0u;
            } else {
                uint32_t r = (sr[x * 4u + 0u] * 255u + a / 2u) / a;
                uint32_t gr = (sr[x * 4u + 1u] * 255u + a / 2u) / a;
                uint32_t b = (sr[x * 4u + 2u] * 255u + a / 2u) / a;
                dr[x * 4u + 0u] = (uint8_t)(r > 255u ? 255u : r);
                dr[x * 4u + 1u] = (uint8_t)(gr > 255u ? 255u : gr);
                dr[x * 4u + 2u] = (uint8_t)(b > 255u ? 255u : b);
                dr[x * 4u + 3u] = (uint8_t)a;
            }
        }
    }
    wgpuBufferUnmap(g->readback_buf);
    return 1u;
}
