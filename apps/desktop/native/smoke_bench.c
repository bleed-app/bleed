/* Headless C11 host. Build with scripts/build-native-editor.{sh,ps1} --smoke.
 * Pass --phase0 to also benchmark the built-in photo sample and a 2048x2048
 * pixel-layer edit/undo cycle. Keep the workload in sync with wasm_bench.mjs.
 * Times are wall milliseconds; no drawing, image decoding, font measurement
 * or GPU work runs on the host. */
#if defined(__linux__)
#define _POSIX_C_SOURCE 200809L
#endif
#include "bleed_editor_api.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/resource.h>
#include <time.h>
#endif

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "smoke:%d: %s\n", __LINE__, #test); exit(1); \
} } while (0)

static void check_trap(int line) {
    int32_t code = blood_last_trap_code();
    if (code) {
        fprintf(stderr, "smoke:%d: Blood trap %" PRId32 ": %s\n", line, code, blood_last_trap_msg());
        exit(1);
    }
}
#define CALL(expr) do { (expr); check_trap(__LINE__); } while (0)

static double ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER ticks;
    if (!freq.QuadPart) CHECK(QueryPerformanceFrequency(&freq));
    CHECK(QueryPerformanceCounter(&ticks));
    return 1000.0 * (double)ticks.QuadPart / (double)freq.QuadPart;
#elif defined(__APPLE__)
    return 1e-6 * (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return 1000.0 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
#endif
}

static uint64_t peak_rss_bytes(void) {
#if defined(_WIN32)
    return 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0 || ru.ru_maxrss <= 0) return 0;
#if defined(__APPLE__)
    return (uint64_t)ru.ru_maxrss;
#else
    return (uint64_t)ru.ru_maxrss * 1024u;
#endif
#endif
}

typedef struct Counts {
    uint64_t submits, bdgp_v1, bdgp_v2, commands, opcodes, uniforms;
    uint64_t buffers, buffer_bytes, textures, texture_bytes;
    uint64_t presents, canvas_bytes, measures;
    double now;
} Counts;

typedef struct BenchStat {
    double p50;
    double p95;
} BenchStat;

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint16_t le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static void submit(void *ctx, const uint8_t *cmds, size_t n, const uint8_t *ubo, size_t u) {
    Counts *c = ctx;
    CHECK(n >= 16 && !memcmp(cmds, "BDGP", 4) && le32(cmds + 12) == n - 16);
    uint16_t ver = le16(cmds + 4);
    CHECK(ver == 1 || ver == 2);
    CHECK(!u || ubo);
    c->submits++;
    if (ver == 1) c->bdgp_v1++; else c->bdgp_v2++;
    c->commands += n;
    c->opcodes += le32(cmds + 8);
    c->uniforms += u;
}

static void upload_buf(void *ctx, uint32_t slot, const uint8_t *data, size_t n) {
    Counts *c = ctx;
    (void)slot;
    CHECK(data && n);
    c->buffers++;
    c->buffer_bytes += n;
}

static void upload_tex(void *ctx, uint32_t id, uint32_t fmt, uint32_t x, uint32_t y,
                       uint32_t w, uint32_t h, const uint8_t *data, size_t n) {
    Counts *c = ctx;
    (void)id; (void)fmt; (void)x; (void)y;
    CHECK(w && h && data && n);
    c->textures++;
    c->texture_bytes += n;
}

static void present(void *ctx, uint32_t target, const uint8_t *data, size_t n) {
    Counts *c = ctx;
    CHECK(target <= 2 && n >= 16 && !memcmp(data, "BWC2\1\0", 6));
    CHECK((size_t)le32(data + 8) + le32(data + 12) == n - 16);
    c->presents++;
    c->canvas_bytes += n;
}

static uint32_t measure(void *ctx, const uint8_t *font, size_t font_n, const uint8_t *text,
                        size_t text_n, float spacing, uint8_t *out, size_t n) {
    (void)spacing;
    CHECK((!font_n || font) && (!text_n || text) && out && n == 12);
    ((Counts *)ctx)->measures++;
    return 0;
}

static double now_ms(void *ctx) { return ((Counts *)ctx)->now; }
static uint64_t rand_u64(void *ctx) { (void)ctx; return 123; }

static const BdHostCallbacks callbacks = {
    submit, upload_buf, upload_tex, present, measure, now_ms, rand_u64
};

static uint64_t handle;
static Counts count = {.now = 1000};
static uint8_t output[262144];
static const char *json = (const char *)output;

/* Exercise both short-buffer paths without replaying a mount or an edit. */
static void mount(void) {
    uint32_t need, n;
    CALL(need = bw_mount(handle, output, 1));
    CHECK(need >= 16 && need <= sizeof(output));
    CALL(n = bw_flush(handle, output, need));
    CHECK(n == need && !memcmp(output, "BWOP", 4));
}

static double rpc(const char *cmd, const char *params) {
    static char request[65536];
    int bytes = snprintf(request, sizeof(request),
        "{\"__bd_local_qa\":true,\"body\":{\"v\":1,\"id\":1,\"cmd\":\"%s\",\"params\":%s}}",
        cmd, params);
    CHECK(bytes > 0 && (size_t)bytes < sizeof(request));
    uint32_t need, n;
    double start = ms();
    CALL(need = bd_agent_rpc(handle, (const uint8_t *)request, (size_t)bytes, output, 1));
    CHECK(need > 1 && need < sizeof(output));
    CALL(n = bd_rpc_flush(handle, output, need));
    double elapsed = ms() - start;
    CHECK(n == need);
    output[n] = 0;
    if (!strstr(json, "\"ok\":true") || strstr(json, "\"ok\":false")) {
        fprintf(stderr, "%s failed: %.512s\n", cmd, json);
        exit(1);
    }
    return elapsed;
}

/* Read only the known scalar fields in this built-in sample's compact replies. */
static const char *after(const char *s, const char *key) {
    const char *p = strstr(s, key);
    CHECK(p);
    return p + strlen(key);
}

static uint64_t opt_u64(const char *s, const char *key) {
    const char *p = strstr(s, key);
    if (!p) return 0;
    return (uint64_t)strtoull(p + strlen(key), NULL, 10);
}

static int opt_bool(const char *s, const char *key) {
    const char *p = strstr(s, key);
    if (!p) return 0;
    return strncmp(p + strlen(key), "true", 4) == 0;
}

static const char *node_id(const char *s, char id[48]) {
    const char *p = after(s, "\"id\":\"");
    size_t len = strspn(p, "n_abcdef0123456789:");
    CHECK(len > 2 && len < 48 && p[len] == '"');
    memcpy(id, p, len);
    id[len] = 0;
    return p + len + 1;
}

static char roots[4][48];

static double duplicate(int from, int to) {
    /* Repeat every Product subtree on the same page, with small offsets to keep
     * the same content visible. Other pages and document resources stay shared. */
    static char body[64000];
    size_t used = (size_t)snprintf(body, sizeof(body), "{\"commands\":[");
    for (int i = from; i < to; i++) {
        for (int j = 0; j < 4; j++) {
            int n = snprintf(body + used, sizeof(body) - used,
                "%s{\"cmd\":\"node.duplicate\",\"params\":{\"id\":\"%s\",\"dx\":%d,\"dy\":%d}}",
                i == from && !j ? "" : ",", roots[j], i % 8 * 8, i / 8 * 8);
            CHECK(n > 0 && (size_t)n + 3 <= sizeof(body) - used);
            used += (size_t)n;
        }
    }
    memcpy(body + used, "]}", 3);
    return rpc("batch.run", body);
}

static void frame(uint32_t force) {
    count.now += 16;
    CALL(bd_frame(handle, count.now, 16, force));
}

enum Task { SCENE, PAN, ZOOM, HOVER, STATS };
enum { WARMUP = 3, SAMPLES = 21 };

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static BenchStat bench(enum Task task) {
    double times[SAMPLES];
    uint32_t n = 0;
    for (int i = 0; i < WARMUP + SAMPLES; i++) {
        int sign = (i & 1) ? -1 : 1;
        double start = ms();
        switch (task) {
        case SCENE: frame(1); break;
        case PAN:
            CALL(bd_wheel(handle, 737, 540, sign * 3, sign * 2, 0, 0));
            frame(0);
            break;
        case ZOOM:
            CALL(bd_wheel(handle, 737, 540, 0, sign * -5, 0, 2));
            frame(0);
            break;
        case HOVER:
            CALL(bd_pointer(handle, 2, 737 + sign, 540, 0, 0, 0, 0, 1, 0));
            break;
        case STATS:
            CALL(n = bd_stats_json(handle, output, sizeof(output) - 1));
            break;
        }
        if (i >= WARMUP) times[i - WARMUP] = ms() - start;
    }
    if (task == STATS) {
        CHECK(n && n < sizeof(output));
        output[n] = 0;
    }
    qsort(times, SAMPLES, sizeof(*times), compare);
    int p95_idx = (SAMPLES * 95 + 99) / 100 - 1;
    if (p95_idx < 0) p95_idx = 0;
    if (p95_idx >= SAMPLES) p95_idx = SAMPLES - 1;
    BenchStat st = { times[SAMPLES / 2], times[p95_idx] };
    return st;
}

static void stage(int from, int copies) {
    double clone_ms = 0;
    if (from != copies) {
        clone_ms = duplicate(from, copies);
        frame(1);
    }
    uint64_t before = count.submits;
    BenchStat scene = bench(SCENE);
    BenchStat pan = bench(PAN);
    BenchStat zoom = bench(ZOOM);
    BenchStat hover = bench(HOVER);
    BenchStat stats = bench(STATS);
    CHECK(count.submits - before >= 3 * (WARMUP + SAMPLES));
    unsigned long nodes = strtoul(after(json, "\"nodeCount\":"), NULL, 10);
    unsigned long shapes = strtoul(after(json, "\"shapes\":"), NULL, 10);
    const char *digest = after(json, "\"digest\":\"");
    CHECK(strspn(digest, "0123456789abcdef") == 16);
    CHECK(nodes == 465ul + 381ul * (copies - 1) && shapes == 311ul * copies);
    printf("%s{\"copies\":%d,\"nodes\":%lu,\"shapes\":%lu,\"digest\":\"%.16s\","
           "\"clone_ms\":%.6f,\"scene_ms\":%.6f,\"scene_p95_ms\":%.6f,"
           "\"pan_ms\":%.6f,\"pan_p95_ms\":%.6f,\"zoom_ms\":%.6f,\"zoom_p95_ms\":%.6f,"
           "\"hover_ms\":%.6f,\"stats_ms\":%.6f}",
           copies == 1 ? "" : ",", copies, nodes, shapes, digest, clone_ms,
           scene.p50, scene.p95, pan.p50, pan.p95, zoom.p50, zoom.p95, hover.p50, stats.p50);
}

static void run_phase0_photo(void) {
    static const uint8_t pinit[] = "{\"sample\":\"photo\",\"qa\":true,\"winW\":1474,\"winH\":1080,\"dpr\":2}";
    uint32_t bits;
    double t0 = ms();
    CALL(handle = bw_open(pinit, sizeof(pinit) - 1));
    double t1 = ms();
    CHECK(handle);
    mount();
    CALL(bits = bd_init_gpu(handle, 1, 8192));
    CHECK(bits & 1);
    CALL(bits = bd_resize(handle, 1474, 1080, 0, 0, 1474, 1080, 2));
    CHECK(bits & 1);
    double t2 = ms();
    frame(1);
    double t3 = ms();
    BenchStat scene = bench(SCENE);
    BenchStat pan = bench(PAN);
    BenchStat zoom = bench(ZOOM);
    (void)bench(STATS);
    unsigned long nodes = strtoul(after(json, "\"nodeCount\":"), NULL, 10);

    double new_2k_ms = rpc("pixel.new_layer", "{\"name\":\"Bench2K\",\"w\":2048,\"h\":2048,\"fill\":\"#5a7896\"}");
    char id[48], params[220];
    node_id(after(json, "\"result\":"), id);
    double edit_total_ms = 0;
    for (int i = 0; i < 6; i++) {
        snprintf(params, sizeof(params),
            "{\"id\":\"%s\",\"kind\":\"photo-filter\",\"params\":{\"preset\":\"cooling-80\",\"density\":0.%d}}",
            id, i + 1);
        edit_total_ms += rpc("adjust.add", params);
    }
    double f0 = ms();
    frame(1);
    double frame_2k_ms = ms() - f0;
    double undo_total_ms = 0;
    for (int i = 0; i < 6; i++) {
        undo_total_ms += rpc("history.undo", "{}");
    }
    CALL(bits = bw_close(handle));
    CHECK(bits == 1);
    printf(",\"phase0_photo\":{\"nodes\":%lu,\"open_ms\":%.6f,\"first_frame_ms\":%.6f,"
           "\"scene_ms\":%.6f,\"scene_p95_ms\":%.6f,\"pan_ms\":%.6f,\"pan_p95_ms\":%.6f,"
           "\"zoom_ms\":%.6f,\"zoom_p95_ms\":%.6f,\"layer_2k_ms\":%.6f,"
           "\"adj6_total_ms\":%.6f,\"frame_2k_ms\":%.6f,\"undo6_total_ms\":%.6f}",
           nodes, t1 - t0, t3 - t2, scene.p50, scene.p95, pan.p50, pan.p95,
           zoom.p50, zoom.p95, new_2k_ms, edit_total_ms, frame_2k_ms, undo_total_ms);
}

int main(int argc, char **argv) {
    int phase0 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--phase0")) phase0 = 1;
        else {
            fprintf(stderr, "usage: %s [--phase0]\n", argv[0]);
            return 2;
        }
    }
    static const uint8_t init[] = "{\"sample\":\"fieldnote\",\"qa\":true,\"winW\":1474,\"winH\":1080,\"dpr\":2}";
    CHECK(blood_thread_enter() == 0);
    CALL(bd_host_set_callbacks(&callbacks, &count));
    double t0 = ms();
    CALL(handle = bw_open(init, sizeof(init) - 1));
    double t1 = ms();
    CHECK(handle);
    mount();
    double t2 = ms();
    uint32_t bits;
    CALL(bits = bd_init_gpu(handle, 1, 8192));
    CHECK(bits & 1);
    CALL(bits = bd_resize(handle, 1474, 1080, 0, 0, 1474, 1080, 2));
    CHECK(bits & 1);
    double t3 = ms();
    frame(1);
    double t4 = ms();
    uint32_t sn = 0;
    CALL(sn = bd_stats_json(handle, output, sizeof(output) - 1));
    CHECK(sn && sn < sizeof(output));
    output[sn] = 0;
    uint64_t save_reserve = opt_u64(json, "\"saveReserveBytes\":");
    int is_desktop = opt_bool(json, "\"isDesktop\":");
    int host_caps_ready = opt_bool(json, "\"hostCapsReady\":");
    double info = rpc("doc.info", "{}");
    CHECK(strstr(json, "\"id\":\"sample-fieldnote\""));
    rpc("tree.get", "{\"depth\":1}");
    const char *p = after(json, "\"children\":[");
    for (int i = 0; i < 4; i++) p = node_id(p, roots[i]);
    CHECK(!strstr(p, "\"id\":\""));
    printf("{\"runtime\":\"native\",\"samples\":%d,\"open_ms\":%.6f,\"mount_ms\":%.6f,"
           "\"gpu_resize_ms\":%.6f,\"first_frame_ms\":%.6f,\"info_ms\":%.6f,"
           "\"save_reserve_bytes\":%" PRIu64 ",\"is_desktop\":%s,\"host_caps_ready\":%s,\"stages\":[",
           SAMPLES, t1-t0, t2-t1, t3-t2, t4-t3, info,
           save_reserve, is_desktop ? "true" : "false", host_caps_ready ? "true" : "false");
    stage(1, 1);
    stage(1, 10);
    stage(10, 40);

    double photo = rpc("pixel.new_layer", "{\"name\":\"Photo\",\"w\":64,\"h\":64,\"fill\":\"#808080\"}");
    char id[48], params[200];
    node_id(after(json, "\"result\":"), id);
    snprintf(params, sizeof(params),
        "{\"id\":\"%s\",\"kind\":\"photo-filter\",\"params\":{\"preset\":\"cooling-80\",\"density\":0.4}}", id);
    photo += rpc("adjust.add", params);
    CHECK(strstr(json, "\"kind\":\"photo-filter\""));
    frame(1);
    CHECK(count.opcodes && count.buffers && count.textures && count.presents && count.measures);
    Counts main_count = count;
    CALL(bits = bw_close(handle));
    CHECK(bits == 1);
    printf("],\"photo_ms\":%.6f,\"submits\":%" PRIu64 ",\"bdgp_v1\":%" PRIu64 ",\"bdgp_v2\":%" PRIu64
           ",\"bdgp_bytes\":%" PRIu64 ",\"opcodes\":%" PRIu64 ",\"ubo_bytes\":%" PRIu64
           ",\"buffers\":%" PRIu64 ",\"buffer_bytes\":%" PRIu64 ",\"textures\":%" PRIu64
           ",\"texture_bytes\":%" PRIu64 ",\"presents\":%" PRIu64 ",\"bwc2_bytes\":%" PRIu64
           ",\"measures\":%" PRIu64,
           photo, main_count.submits, main_count.bdgp_v1, main_count.bdgp_v2,
           main_count.commands, main_count.opcodes, main_count.uniforms,
           main_count.buffers, main_count.buffer_bytes, main_count.textures,
           main_count.texture_bytes, main_count.presents, main_count.canvas_bytes,
           main_count.measures);
    if (phase0) run_phase0_photo();
    CALL(bd_host_set_callbacks(NULL, NULL));
    /* Exercise real clock and random defaults after unregistering the host. */
    static const uint8_t empty[] = "{\"sample\":\"blank\"}";
    CALL(handle = bw_open(empty, sizeof(empty) - 1));
    CHECK(handle);
    CALL(bits = bw_close(handle));
    CHECK(bits == 1 && blood_last_trap_code() == 0);
    blood_thread_leave();
    printf(",\"peak_rss_bytes\":%" PRIu64 "}\n", peak_rss_bytes());
    return 0;
}