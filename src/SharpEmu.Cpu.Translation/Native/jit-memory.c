// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Writes finished code into MAP_JIT memory.
//
// A thread sees MAP_JIT pages either writable or executable, and the switch covers every such page of the
// process, the .NET JIT's own code included. Managed code therefore cannot do this itself: it would stop
// being executable half way. This file is compiled ahead of time and lives in ordinary, always executable
// pages. Making a page executable with mprotect instead needs allow-unsigned-executable-memory, which the
// dotnet host does not have (macOS kills the process on the first call).

#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

__attribute__((visibility("default"))) void sharpemu_jit_write(void *target, const void *code, size_t bytes)
{
    pthread_jit_write_protect_np(0);
    memcpy(target, code, bytes);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(target, bytes);
}

// Replaces one instruction that other threads may be running. ARM64 allows that for a branch, provided the
// store is a single one: they run either the old or the new branch.
// Shared with HostCodeMemory.cs.
struct code_patch
{
    uint32_t *site;
    uint64_t instruction;
};

// Other threads may be running the old instructions. ARM allows that for b, bl and nop: they see either one.
__attribute__((visibility("default"))) void sharpemu_jit_patch(const struct code_patch *patches, size_t count)
{
    pthread_jit_write_protect_np(0);
    for (size_t i = 0; i < count; i++)
    {
        __atomic_store_n(patches[i].site, (uint32_t)patches[i].instruction, __ATOMIC_RELEASE);
    }

    pthread_jit_write_protect_np(1);
    for (size_t i = 0; i < count; i++)
    {
        sys_icache_invalidate(patches[i].site, sizeof(uint32_t));
    }
}

// Where the calling thread has its pthread_getspecific slots.
__attribute__((visibility("default"))) uint64_t sharpemu_thread_slots(void)
{
    // The low bits have been the number of the CPU on some systems.
    uint64_t base;
    __asm__("mrs %0, tpidrro_el0" : "=r"(base));
    return base & ~(uint64_t)7;
}

// How often CNTVCT_EL0 counts in a second.
__attribute__((visibility("default"))) uint64_t sharpemu_counter_frequency(void)
{
    uint64_t frequency;
    __asm__("mrs %0, cntfrq_el0" : "=r"(frequency));
    return frequency;
}

// Writes one entry of the dispatch table. Translated code reads both halves with one ldp, which every Apple CPU does
// in one piece for an aligned address (FEAT_LSE2). It must never see one entry's guest address with another's code.
__attribute__((visibility("default"))) void sharpemu_table_write(unsigned __int128 *entry, uint64_t guest, uint64_t host)
{
    __atomic_store_n(entry, (unsigned __int128)host << 64 | guest, __ATOMIC_RELEASE);
}
