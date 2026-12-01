/* Copyright (C) 2026 SharpEmu Emulator Project
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Synthetic (t): a burst of TBB worker threads. Astro Bot starts 8-12 guest threads named "tbb_thead" at once; the
 * emulator routes that name to its native-worker path, and a host without native guest workers used to refuse each
 * one after ~2 s of retries and leave it blocked forever (entry never called, join never returns).
 *
 * Main starts THREADS joinable threads named "tbb_thead" back to back. Each one waits at a start gate (condvar, so it
 * blocks and is resumed through a continuation), does real work (a checksum over its index plus SPIN_MS of CPU), takes
 * a shared mutex, sleeps briefly (another block/resume), records its result and counts itself done. Main waits up to
 * TIMEOUT_S for every thread to report, checks each checksum, joins them all and prints
 * "@@ tbbburst.verdict ok ran=N/N joined=N". On any failure it prints "tbbburst.verdict FAIL ..." and faults (null
 * write) so the run cannot end with Result=ORBIS_GEN2_OK.
 */
#include "common.h"

#ifndef THREADS
#define THREADS 12
#endif
#ifndef SPIN_MS
#define SPIN_MS 20
#endif
#ifndef TIMEOUT_S
#define TIMEOUT_S 30
#endif

static ScePthreadMutex s_gate_mutex;
static ScePthreadCond s_gate_cond;
static ScePthreadMutex s_shared_mutex;
static volatile int s_gate_open;
static volatile int s_started;
static volatile int s_done;
static volatile u64 s_shared_counter;

typedef struct {
    int idx;
    u64 checksum;
    u32 tid;
    int ran;
} ALIGNED(CACHELINE) Slot;

static Slot s_slots[THREADS];

static u64 expected_checksum(int idx)
{
    u64 h = 0xcbf29ce484222325ull ^ (u64)idx;
    for (int i = 0; i < 100000; i++) {
        h ^= (u64)(i + idx);
        h *= 0x100000001b3ull;
    }
    return h;
}

static void *worker(void *arg)
{
    Slot *slot = (Slot *)arg;
    __atomic_fetch_add(&s_started, 1, __ATOMIC_ACQ_REL);
    scePthreadMutexLock(&s_gate_mutex);
    while (!s_gate_open) scePthreadCondWait(&s_gate_cond, &s_gate_mutex);
    scePthreadMutexUnlock(&s_gate_mutex);

    u64 sum = expected_checksum(slot->idx);
    spin_cpu(ns_to_tsc((u64)SPIN_MS * 1000000ull));
    scePthreadMutexLock(&s_shared_mutex);
    s_shared_counter += (u64)slot->idx + 1;
    scePthreadMutexUnlock(&s_shared_mutex);
    sceKernelUsleep(1000);

    slot->checksum = sum;
    slot->tid = scePthreadGetthreadid();
    __atomic_store_n(&slot->ran, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&s_done, 1, __ATOMIC_ACQ_REL);
    return (void *)(u64)(slot->idx + 1);
}

static void fail(const char *what, int ran, int joined)
{
    EMIT("tbbburst.verdict FAIL %s ran=%d/%d joined=%d", what, ran, THREADS, joined);
    EMIT("DONE guest=tbbburst");
    *(volatile int *)0 = 0;
}

int _start(void *args, void *exit_fn)
{
    (void)args; (void)exit_fn;
    synth_init("tbbburst");
    EMIT("tbbburst.cfg threads=%d spin_ms=%d timeout_s=%d", THREADS, SPIN_MS, TIMEOUT_S);
    scePthreadMutexInit(&s_gate_mutex, NULL, "tbbburst_gate");
    scePthreadCondInit(&s_gate_cond, NULL, "tbbburst_gate");
    scePthreadMutexInit(&s_shared_mutex, NULL, "tbbburst_shared");

    ScePthread threads[THREADS];
    int created = 0;
    for (int i = 0; i < THREADS; i++) {
        s_slots[i].idx = i;
        int rc = thread_spawn(&threads[i], worker, &s_slots[i], "tbb_thead", 0);
        if (rc != 0) {
            EMIT("tbbburst.create_failed idx=%d rc=0x%x", i, (u32)rc);
            break;
        }
        created++;
    }
    if (created != THREADS) fail("create", 0, 0);

    u64 t0 = now_us();
    u64 deadline = t0 + (u64)TIMEOUT_S * 1000000ull;
    while (__atomic_load_n(&s_started, __ATOMIC_ACQUIRE) < THREADS && now_us() < deadline) sceKernelUsleep(1000);
    u64 started_us = now_us() - t0;
    scePthreadMutexLock(&s_gate_mutex);
    s_gate_open = 1;
    scePthreadCondBroadcast(&s_gate_cond);
    scePthreadMutexUnlock(&s_gate_mutex);

    while (__atomic_load_n(&s_done, __ATOMIC_ACQUIRE) < THREADS && now_us() < deadline) sceKernelUsleep(1000);
    u64 done_us = now_us() - t0;
    int ran = __atomic_load_n(&s_done, __ATOMIC_ACQUIRE);
    EMIT("tbbburst.progress started=%d started_us=%lu ran=%d done_us=%lu", __atomic_load_n(&s_started, __ATOMIC_ACQUIRE),
         started_us, ran, done_us);
    if (ran != THREADS) fail("timeout", ran, 0);

    for (int i = 0; i < THREADS; i++) {
        if (!__atomic_load_n(&s_slots[i].ran, __ATOMIC_ACQUIRE) || s_slots[i].checksum != expected_checksum(i)) {
            EMIT("tbbburst.bad idx=%d ran=%d", i, s_slots[i].ran);
            fail("checksum", ran, 0);
        }
    }

    int joined = 0;
    for (int i = 0; i < THREADS; i++) {
        void *ret = NULL;
        if (scePthreadJoin(threads[i], &ret) == 0 && (u64)ret == (u64)(i + 1)) joined++;
        else EMIT("tbbburst.join_bad idx=%d ret=%lu", i, (u64)ret);
    }
    u64 expect_counter = (u64)THREADS * (THREADS + 1) / 2;
    if (joined != THREADS || s_shared_counter != expect_counter) fail("join", ran, joined);

    EMIT("tbbburst.verdict ok ran=%d/%d joined=%d counter=%lu elapsed_us=%lu", ran, THREADS, joined, s_shared_counter,
         now_us() - t0);
    EMIT("DONE guest=tbbburst");
    return 0;
}
