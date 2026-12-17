/* Copyright (C) 2026 SharpEmu Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * gpuflip: the one synthetic guest that makes the GPU host process (B) work. Pass/fail test, not a bench.
 *
 * Call sequence (what a title does to show CPU-drawn frames):
 *   sceKernelAllocateDirectMemory + sceKernelMapDirectMemory (CPU+GPU read/write) for BUFFERS display buffers;
 *   sceVideoOutOpen(255, main bus, 0) -> handle; sceKernelCreateEqueue + sceVideoOutAddFlipEvent;
 *   sceVideoOutRegisterBuffers2(handle, set 0, 0, {addr, 0} x BUFFERS, attr2: B8G8R8A8 sRGB (64-bit Gen5 format), tiling 0,
 *   WIDTH x HEIGHT, category 0, no option)
 *   (this starts the presenter in B); then per frame f < FRAMES:
 *     write frame f's pattern into buffer f % BUFFERS on the CPU;
 *     sceVideoOutSubmitFlip(handle, f % BUFFERS, vsync, f);
 *     sceKernelWaitEqueue for the flip event (timeout WAIT_US: a missing event is an error, not a hang);
 *     sceVideoOutGetFlipStatus: count must be f + 1, flipArg f, currentBuffer f % BUFFERS.
 *   Then hold the last frame HOLD_MS, sceVideoOutClose, return 0 (the loader's normal exit: Result=ORBIS_GEN2_OK).
 *
 * Pattern (A8R8G8B8, stored as 0xAARRGGBB words): eight vertical colour bars (white yellow cyan green magenta red blue
 * black) and, over the top band, the frame index in BITS blocks of BLOCK x BLOCK pixels, most significant first (white = 1,
 * dark grey = 0), with a red marker block after them. Only the band is rewritten per frame. The pixels are written in the
 * display tiling's layout (SWIZZLE=1, see pixel()), so the window shows the bars; SWIZZLE=0 writes them linear and the
 * window shows them scrambled (a control for any picture check).
 *
 * Output: "@@ gpuflip.cfg ...", "@@ gpuflip.total frames=.. flips_ok=.. events=.. verify_bad=.. ..." and "@@ DONE".
 * Any failed check prints "@@ ERROR gpuflip_verify ..." and faults (deliberate null write), so the run cannot end
 * ORBIS_GEN2_OK.
 */
#ifndef WARMUP_S
#define WARMUP_S 0
#endif
#include "common.h"

#ifndef FRAMES
#define FRAMES 120
#endif
#ifndef WIDTH
#define WIDTH 1920
#endif
#ifndef HEIGHT
#define HEIGHT 1080
#endif
#ifndef BUFFERS
#define BUFFERS 3
#endif
#ifndef WAIT_US
#define WAIT_US 2000000 /* one flip event may take this long before the guest calls it a hang */
#endif
#ifndef HOLD_MS
#define HOLD_MS 300 /* the last frame stays up this long before the guest closes VideoOut */
#endif
#ifndef AGC
#define AGC 1 /* 0: flips only (step 1). 1: each frame also submits a DCB (WRITE_DATA + end-of-pipe label) and checks what the GPU wrote */
#endif
#ifndef SLOTS
#define SLOTS 4 /* AGC: data and label slots in rotation, so a stale value from an earlier frame cannot pass */
#endif
#ifndef POLL_US
#define POLL_US 50 /* AGC: sleep between polls of the end-of-pipe label; 0 spins, so a value that lands late is caught at once */
#endif
#ifndef SWIZZLE
#define SWIZZLE 1 /* 1: write pixels in the display tiling's layout (the window shows the bars). 0: linear (scrambled) */
#endif
#ifndef VERIFY_CORRUPT
#define VERIFY_CORRUPT 0 /* test hook: 1 makes the flip-status check expect a wrong count */
#endif

#define BLOCK 32
#define BITS 16
#define BAND_H (BLOCK * 2)

/* ---- imports (NID = symbol name) ------------------------------------------------------------------------- */
typedef signed short i16;
typedef u64 SceKernelEqueue;
typedef struct {
    u64 ident;
    i16 filter;
    u16 flags;
    u32 fflags;
    u64 data;
    u64 udata;
} SceKernelEvent;

extern int sceKernelAllocateDirectMemory(i64 search_start, i64 search_end, u64 len, u64 align, int type, i64 *phys) __asm__("rTXw65xmLIA");
extern int sceKernelMapDirectMemory(void **addr, u64 len, int prot, int flags, i64 phys, u64 align) __asm__("L-Q3LEjIbgA");
extern u64 sceKernelGetDirectMemorySize(void) __asm__("pO96TwzOm5E");
extern int sceKernelCreateEqueue(SceKernelEqueue *eq, const char *name) __asm__("D0OdFMjp46I");
extern int sceKernelWaitEqueue(SceKernelEqueue eq, SceKernelEvent *ev, int num, int *out, u32 *timeout_us) __asm__("fzyMKs9kim0");
extern int sceKernelDeleteEqueue(SceKernelEqueue eq) __asm__("jpFjmgAC5AE");

extern int sceVideoOutOpen(int user, int bus, int index, const void *param) __asm__("Up36PTk687E");
extern int sceVideoOutClose(int handle) __asm__("uquVH4-Du78");
extern int sceVideoOutRegisterBuffers2(int handle, int set, int start, const void *buffers, int num, const void *attr, int category, void *option) __asm__("rKBUtgRrtbk");
extern int sceVideoOutAddFlipEvent(SceKernelEqueue eq, int handle, void *udata) __asm__("HXzjK9yI30k");
extern int sceVideoOutSubmitFlip(int handle, int index, int mode, i64 arg) __asm__("U46NwOiJpys");
extern int sceVideoOutGetFlipStatus(int handle, void *status) __asm__("SbU3dwp80lQ");

/* AGC: the DCB builders a title calls and the driver submit (sceAgcDriverSubmitDcb takes {u64 address; u32 dwords}). */
extern u32 *sceAgcDcbWriteData(void *dcb, u32 dst, u32 cache_policy, u64 dst_addr, const void *data, u32 dwords, u32 increment, u32 write_confirm) __asm__("i1jyy49AjXU");
extern u32 *sceAgcCbReleaseMem(void *cb, u32 action, u32 gcr, u32 dst, u32 cache_policy, u64 dst_addr, u32 data_sel, u64 data, u32 gds_offset, u32 gds_size, u32 interrupt, u32 interrupt_ctx) __asm__("wr23dPKyWc0");
extern int sceAgcDriverSubmitDcb(const void *packet) __asm__("UglJIZjGssM");

#define PROT_CPU_RW 0x03
#define PROT_GPU_RW 0x30
#define FLIP_MODE_VSYNC 1
#define EVFILT_VIDEO_OUT (-13)
#define PIXEL_B8G8R8A8_SRGB 0x8000000000000000ull /* the 64-bit Gen5 format (DisplayFormatRule.Table); 0xAARRGGBB words */
/* Tiling 0, the display tiling titles register. The Metal presenter takes only that one (ImageRequestBuilders.DisplaySurface:
 * tiling 1, linear, is a GPU fatal); the guest writes its pixels in that layout (pixel()). */
#define TILING_DISPLAY 0

typedef struct { /* SceVideoOutBufferAttribute2, the offsets VideoOutExports.TryReadBufferAttribute reads */
    u32 reserved0;      /* 0x00 */
    u32 tiling_mode;    /* 0x04 */
    u32 aspect_ratio;   /* 0x08 */
    u32 width;          /* 0x0C */
    u32 height;         /* 0x10 */
    u32 reserved1;      /* 0x14 */
    u64 option;         /* 0x18 */
    u64 pixel_format;   /* 0x20 */
    u64 reserved2[3];   /* to 0x40 */
} VideoOutBufferAttribute2;
typedef struct { u64 data, metadata, reserved[2]; } VideoOutBuffers; /* one 0x20-byte SceVideoOutBuffers entry: surface, (unused) metadata */

typedef struct { /* SceVideoOutFlipStatus, the offsets VideoOutExports writes */
    u64 count;            /* 0x00 */
    u64 process_time;     /* 0x08 */
    u64 tsc;              /* 0x10 */
    i64 flip_arg;         /* 0x18 */
    u64 submit_tsc;       /* 0x20 */
    u64 reserved0;        /* 0x28 */
    i32 gpu_pending;      /* 0x30 */
    i32 flip_pending;     /* 0x34 */
    i32 current_buffer;   /* 0x38 */
    u32 reserved1;        /* 0x3C */
    u64 submit_counter;   /* 0x40 */
    u64 reserved2[7];     /* to 0x80: the export writes all 0x80 bytes */
} FlipStatus;
_Static_assert(sizeof(FlipStatus) == 0x80, "SceVideoOutFlipStatus is 0x80 bytes");

static const u32 k_bars[8] = { 0xFFFFFFFFu, 0xFFFFFF00u, 0xFF00FFFFu, 0xFF00FF00u, 0xFFFF00FFu, 0xFFFF0000u, 0xFF0000FFu, 0xFF000000u };
#define BIT_ONE 0xFFFFFFFFu
#define BIT_ZERO 0xFF202020u
#define MARKER 0xFFFF0000u

static u64 g_bad;
static void fail(const char *what, i64 got, i64 want);

/* AGC command buffer object as the exports use it (AgcExports.cs): +0x10 cursor, +0x18 end, +0x20 buffer-full callback,
 * +0x28 user data, +0x30 reserved dwords. */
static u64 g_dcb[8] ALIGNED(64);
#define WRITE_DATA_DST_MEMORY 5 /* memory (selectors 1, 2, 4 and 5 are memory to the command processor) */
#define EOP_BOTTOM_OF_PIPE 0x28
#define EOP_DATA_64 2
#define AGC_BYTES 0x200000ull /* DCB at +0, data slots at +0x10000, labels at +0x11000 */
#define DCB_DWORDS 0x4000u
static u64 g_agc_submits, g_agc_writes_ok, g_agc_labels_ok, g_agc_max_wait_us;

/* One frame's GPU work: WRITE_DATA of four known dwords into slot f % SLOTS, then an end-of-pipe release of a 64-bit label
 * in the same slot; submit; poll the label like a title polls its EOP label; once it lands, the data written before it
 * must be there too (the command processor's stores land in order). */
static void agc_frame(u8 *agc, u32 f)
{
    u32 slot = f % SLOTS;
    volatile u32 *data = (volatile u32 *)(agc + 0x10000 + slot * 16);
    volatile u64 *label = (volatile u64 *)(agc + 0x11000 + slot * 8);
    u32 words[4] = { 0xC0DE0000u | (f & 0xFFFFu), f, ~f, 0x600DF00Du ^ f };
    u64 want_label = 0xEE11000000000000ull | ((u64)f + 1);
    for (int i = 0; i < 4; i++) data[i] = 0;
    *label = 0;
    __asm__ volatile("mfence" ::: "memory");
    g_dcb[2] = (u64)agc;
    g_dcb[3] = (u64)(agc + DCB_DWORDS * 4);
    u32 *wd = sceAgcDcbWriteData(g_dcb, WRITE_DATA_DST_MEMORY, 0, (u64)data, words, 4, 0, 1);
    if (!wd) { fail("dcb_write_data", 0, 1); return; }
    u32 *rm = sceAgcCbReleaseMem(g_dcb, EOP_BOTTOM_OF_PIPE, 0, 0, 0, (u64)label, EOP_DATA_64, want_label, 0, 0, 0, 0);
    if (!rm) { fail("cb_release_mem", 0, 1); return; }
    struct { u64 address; u32 dwords; u32 pad; } packet = { (u64)agc, (u32)((g_dcb[2] - (u64)agc) / 4), 0 };
    if (packet.dwords == 0 || (u64)rm <= (u64)wd) { fail("dcb_cursor", (i64)packet.dwords, 1); return; }
    int rc = sceAgcDriverSubmitDcb(&packet);
    if (rc != 0) { fail("driver_submit_dcb", rc, 0); return; }
    g_agc_submits++;
    u64 w0 = now_us();
    while (*label != want_label) {
        if (now_us() - w0 > WAIT_US) { fail("eop_label_timeout", (i64)*label, (i64)want_label); return; }
        if (POLL_US) sceKernelUsleep(POLL_US);
    }
    u64 w = now_us() - w0;
    if (w > g_agc_max_wait_us) g_agc_max_wait_us = w;
    g_agc_labels_ok++;
    int ok = 1;
    u32 got[4];
    for (int i = 0; i < 4; i++) got[i] = data[i];
    for (int i = 0; i < 4; i++) {
        u32 want = words[i] + (VERIFY_CORRUPT && i == 0 ? 1u : 0u);
        if (got[i] != want) { fail("write_data_value", (i64)got[i], (i64)want); ok = 0; }
    }
    if (!ok) {
        /* Tells a store that landed after its label (right 2 ms later) from one lost under another store (still wrong). */
        sceKernelUsleep(2000);
        EMIT("gpuflip.late frame=%u slot=%u first=%x,%x,%x,%x after_2ms=%x,%x,%x,%x", f, slot, got[0], got[1],
             got[2], got[3], data[0], data[1], data[2], data[3]);
    }
    if (ok) g_agc_writes_ok++;
}

static void fail(const char *what, i64 got, i64 want)
{
    g_bad++;
    EMIT("ERROR gpuflip_verify what=%s got=%ld want=%ld", what, got, want);
}

static NOINLINE void die(void)
{
    EMIT("gpuflip.verdict FAIL bad=%lu", g_bad);
    *(volatile int *)0 = 0;
}

/* Tiling 0 of a 4-byte display surface is the emulator's GuestTileMode.RenderTarget, TileBlockKind.RenderTarget64KBGen5
 * (TileGeometry.cs): 64 KiB blocks of 128 x 128 elements, row-major with the pitch padded to 128, and inside a block
 * TileGeometry.Blocks.cs Gen5RenderTargetOffset(x, y, 4). Its per-block XOR term (the same function at the block origin)
 * is 0 for 4-byte elements: no bit of x or y above 6 reaches the offset. Ported here; nothing of the emulator is linked. */
#define TILE 128u
#define PITCH ((WIDTH + TILE - 1) & ~(TILE - 1))
static inline u64 gen5_rt_offset_4(u32 x, u32 y)
{
    u32 o = 0;
    o ^= (y << 4) & 0x0070;
    o ^= (y << 5) & 0x0f00;
    o ^= (y << 9) & 0x1000;
    o ^= (y << 8) & 0x4000;
    o ^= (x << 2) & 0x000c;
    o ^= (x << 5) & 0x0380;
    o ^= (x << 4) & 0x0400;
    o ^= (x << 6) & 0x0800;
    o ^= (x << 9) & 0xa000;
    return o;
}
static inline u32 *pixel(u32 *px, u32 x, u32 y)
{
    if (!SWIZZLE) return px + (u64)y * WIDTH + x;
    u64 block = (u64)(y / TILE) * (PITCH / TILE) + x / TILE;
    return (u32 *)((u8 *)px + block * 0x10000 + gen5_rt_offset_4(x % TILE, y % TILE));
}

static void fill_bars(u32 *px)
{
    for (u32 y = 0; y < HEIGHT; y++)
        for (u32 x = 0; x < WIDTH; x++) *pixel(px, x, y) = k_bars[(x * 8) / WIDTH];
}

/* The top band: frame index bits, then the marker. Rows below BAND_H keep the bars. */
static void draw_band(u32 *px, u32 frame)
{
    for (u32 y = 0; y < BAND_H; y++) {
        for (u32 x = 0; x < WIDTH; x++) {
            u32 block = x / BLOCK, c;
            if (y >= BLOCK) c = k_bars[(x * 8) / WIDTH];
            else if (block < BITS) c = ((frame >> (BITS - 1 - block)) & 1) ? BIT_ONE : BIT_ZERO;
            else if (block == BITS) c = MARKER;
            else c = 0xFF000000u;
            *pixel(px, x, y) = c;
        }
    }
}

int _start(void *args, void *exit_fn)
{
    (void)args; (void)exit_fn;
    synth_init("gpuflip");
    EMIT("gpuflip.cfg frames=%d width=%d height=%d buffers=%d wait_us=%d hold_ms=%d agc=%d slots=%d poll_us=%d swizzle=%d", FRAMES, WIDTH, HEIGHT, BUFFERS, WAIT_US, HOLD_MS, AGC, SLOTS, POLL_US, SWIZZLE);

    /* Room for the tiled footprint (pitch and height padded), each buffer 2 MiB aligned (the surface needs 64 KiB). */
    const u64 buf_bytes = ((u64)((WIDTH + 255) & ~255) * ((HEIGHT + 255) & ~255) * 4 + 0x1FFFFF) & ~0x1FFFFFull;
    const u64 total = buf_bytes * BUFFERS + (AGC ? AGC_BYTES : 0);
    i64 phys = 0;
    int rc = sceKernelAllocateDirectMemory(0, (i64)sceKernelGetDirectMemorySize(), total, 0x200000, 0, &phys);
    if (rc != 0) { fail("allocate_direct_memory", rc, 0); die(); }
    void *base = NULL;
    rc = sceKernelMapDirectMemory(&base, total, PROT_CPU_RW | PROT_GPU_RW, 0, phys, 0x200000);
    if (rc != 0 || !base) { fail("map_direct_memory", rc, 0); die(); }
    void *bufs[BUFFERS];
    for (int i = 0; i < BUFFERS; i++) {
        bufs[i] = (u8 *)base + buf_bytes * (u64)i;
        fill_bars((u32 *)bufs[i]);
    }

    int handle = sceVideoOutOpen(255, 0, 0, NULL);
    if (handle <= 0) { fail("videoout_open", handle, 1); die(); }
    SceKernelEqueue eq = 0;
    rc = sceKernelCreateEqueue(&eq, "gpuflip");
    if (rc != 0) { fail("create_equeue", rc, 0); die(); }
    rc = sceVideoOutAddFlipEvent(eq, handle, (void *)0x6770u);
    if (rc != 0) { fail("add_flip_event", rc, 0); die(); }
    VideoOutBufferAttribute2 attr;
    memset(&attr, 0, sizeof(attr));
    attr.pixel_format = PIXEL_B8G8R8A8_SRGB;
    attr.tiling_mode = TILING_DISPLAY;
    attr.width = WIDTH;
    attr.height = HEIGHT;
    VideoOutBuffers entries[BUFFERS];
    for (int i = 0; i < BUFFERS; i++) { memset(&entries[i], 0, sizeof(entries[i])); entries[i].data = (u64)bufs[i]; }
    rc = sceVideoOutRegisterBuffers2(handle, 0, 0, entries, BUFFERS, &attr, 0, NULL);
    if (rc != 0) { fail("register_buffers2", rc, 0); die(); }
    EMIT("gpuflip.setup handle=%d base=0x%llx buf_bytes=%lu", handle, (u64)base, buf_bytes);

    warmup_and_start();
    u64 events = 0, flips_ok = 0, max_wait_us = 0;
    u64 t_start = now_us();
    for (u32 f = 0; f < FRAMES; f++) {
        int idx = (int)(f % BUFFERS);
        draw_band((u32 *)bufs[idx], f);
        if (AGC) {
            agc_frame((u8 *)base + buf_bytes * BUFFERS, f);
            if (g_bad) break;
        }
        rc = sceVideoOutSubmitFlip(handle, idx, FLIP_MODE_VSYNC, (i64)f);
        if (rc != 0) { fail("submit_flip", rc, 0); break; }
        /* Wait for this flip's event like a title's flip thread: the event, then the status it published. */
        u64 w0 = now_us();
        for (;;) {
            SceKernelEvent ev[4];
            int got = 0;
            u32 timeout = WAIT_US;
            memset(ev, 0, sizeof(ev));
            rc = sceKernelWaitEqueue(eq, ev, 4, &got, &timeout);
            if (rc != 0 || got <= 0) { fail("wait_flip_event", rc, got); break; }
            int seen = 0;
            for (int i = 0; i < got; i++) {
                if (ev[i].filter != EVFILT_VIDEO_OUT) { fail("event_filter", ev[i].filter, EVFILT_VIDEO_OUT); continue; }
                if (ev[i].udata != 0x6770u) fail("event_udata", (i64)ev[i].udata, 0x6770);
                seen++;
            }
            events += (u64)seen;
            FlipStatus st;
            memset(&st, 0, sizeof(st));
            rc = sceVideoOutGetFlipStatus(handle, &st);
            if (rc != 0) { fail("get_flip_status", rc, 0); break; }
            if (st.count >= (u64)f + 1) {
                if (st.count != (u64)f + 1 + VERIFY_CORRUPT) fail("flip_count", (i64)st.count, (i64)f + 1 + VERIFY_CORRUPT);
                if (st.flip_arg != (i64)f) fail("flip_arg", st.flip_arg, (i64)f);
                if (st.current_buffer != idx) fail("current_buffer", st.current_buffer, idx);
                break;
            }
        }
        u64 w = now_us() - w0;
        if (w > max_wait_us) max_wait_us = w;
        if (g_bad) break;
        flips_ok++;
    }
    u64 elapsed_us = now_us() - t_start;
    if (!g_bad) sceKernelUsleep(HOLD_MS * 1000);
    measure_end();
    if (AGC) EMIT("gpuflip.agc submits=%lu writes_ok=%lu labels_ok=%lu max_label_wait_us=%lu", g_agc_submits, g_agc_writes_ok, g_agc_labels_ok, g_agc_max_wait_us);
    EMIT("gpuflip.total frames=%d flips_ok=%lu events=%lu verify_bad=%lu elapsed_us=%lu max_wait_us=%lu",
         FRAMES, flips_ok, events, g_bad, elapsed_us, max_wait_us);
    if (g_bad) die();
    sceKernelDeleteEqueue(eq);
    rc = sceVideoOutClose(handle);
    if (rc != 0) { fail("videoout_close", rc, 0); die(); }
    EMIT("gpuflip.verdict ok frames=%lu", flips_ok);
    EMIT("DONE guest=gpuflip");
    return 0;
}
