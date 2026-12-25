// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Memory faults of translated code, and of native host code that touches guest memory (HostFaults.cs).
//
// Only a fault whose program counter lies in the calling thread's translated code is ours, or one in
// sharpemu_guest_copy, or one that the host resolver takes. .NET turns the others of its own threads into exceptions
// such as NullReferenceException. It gets them through a Mach port and has no signal handler. A thread that runs
// guest code has that port taken away, or it would never get here. The first fault that is not ours puts the port back and lets the instruction fault
// again; GuestRunner takes it away the next time it enters guest code. A swap on every entry and exit would cost
// two system calls for each call the guest makes to the host.
//
// The handler runs on the faulting thread's normal stack. That is the host's own stack: translated code never
// points sp at guest memory.

#include <dlfcn.h>
#include <errno.h>
#include <mach/mach.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ucontext.h>

// Shared with GuestFaults.cs.
struct guest_fault
{
    uint64_t pc;
    uint64_t address;
    uint32_t is_write;
    uint32_t is_misaligned;
    uint64_t *registers; // x0-x28
};

// One per host thread. The fields up to split_atomics belong to GuestFaults.cs; an empty code range means that
// the thread is not running guest code.
struct guest_thread
{
    uint64_t code_start;
    uint64_t code_end;
    // Returns nonzero when the access may be tried again, at the pc it leaves behind. Otherwise it has changed pc
    // and registers so that the thread leaves the guest code. With a pc of zero it is only asked for the first.
    int (*resolve)(void *context, struct guest_fault *fault);
    void *context;
    uint64_t split_atomics;
    // Nonzero while .NET's port is back in place.
    volatile uint32_t host_has_port;

    // Set while this file touches guest memory itself for a split atomic, whose operand is there.
    volatile int in_access;
    uint64_t operand;
    uint64_t failed_address;
    uint32_t failed_is_write;
    sigjmp_buf recover;

    // .NET's port for this thread's access faults.
    mach_port_t port;
    exception_behavior_t behavior;
    thread_state_flavor_t flavor;
};

static pthread_key_t thread_key;
// Not zero while the calling thread is in the host resolver.
static pthread_key_t resolving_key;
// Set by HostFaults.cs. Returns nonzero when the access may be tried again.
static int (*_Atomic host_resolver)(struct guest_fault *fault);
static struct sigaction previous_segv, previous_bus;
static atomic_flag split_lock = ATOMIC_FLAG_INIT;

// int copy_guest_memory(void *to, const void *from, size_t bytes)
//
// Returns 1. It has no stack frame, so the handler can send a fault between the two labels to copy_failed, which
// returns 0 to the same caller. What remains of 1, 2, 4, 8 or 16 bytes is one access each, as for a guest instruction.
int copy_guest_memory(void *to, const void *from, size_t bytes) __asm__("_sharpemu_copy_begin") __attribute__((visibility("hidden")));
extern const char copy_begin[] __asm__("_sharpemu_copy_begin") __attribute__((visibility("hidden")));
extern const char copy_failed[] __asm__("_sharpemu_copy_failed") __attribute__((visibility("hidden")));
__asm__(".text\n"
        ".p2align 2\n"
        ".private_extern _sharpemu_copy_begin\n"
        ".private_extern _sharpemu_copy_failed\n"
        "_sharpemu_copy_begin:\n"
        "    subs x2, x2, #32\n"
        "    b.lo 2f\n"
        "1:  ldp q0, q1, [x1], #32\n"
        "    stp q0, q1, [x0], #32\n"
        "    subs x2, x2, #32\n"
        "    b.hs 1b\n"
        // The low five bits still say how many are left.
        "2:  tbz x2, #4, 3f\n"
        "    ldr q0, [x1], #16\n"
        "    str q0, [x0], #16\n"
        "3:  tbz x2, #3, 4f\n"
        "    ldr x3, [x1], #8\n"
        "    str x3, [x0], #8\n"
        "4:  tbz x2, #2, 5f\n"
        "    ldr w3, [x1], #4\n"
        "    str w3, [x0], #4\n"
        "5:  tbz x2, #1, 6f\n"
        "    ldrh w3, [x1], #2\n"
        "    strh w3, [x0], #2\n"
        "6:  tbz x2, #0, 7f\n"
        "    ldrb w3, [x1]\n"
        "    strb w3, [x0]\n"
        "7:  mov w0, #1\n"
        "    ret\n"
        "_sharpemu_copy_failed:\n"
        "    mov w0, #0\n"
        "    ret\n");

static uint64_t read_register(const uint64_t *x, unsigned n)
{
    return n == 31 ? 0 : x[n];
}

static uint64_t width_mask(unsigned bytes)
{
    return bytes == 8 ? UINT64_MAX : (UINT64_C(1) << (bytes * 8)) - 1;
}

typedef unsigned __int128 u128;

// Every chunk is 16 bytes and aligned, so each step below is one atomic of the CPU.
static u128 chunk_load(u128 *chunk)
{
    return __atomic_load_n(chunk, __ATOMIC_SEQ_CST);
}

static bool chunk_swap(u128 *chunk, u128 *seen, u128 wanted)
{
    return __atomic_compare_exchange_n(chunk, seen, wanted, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

static u128 low_bits(unsigned bytes)
{
    return bytes >= 16 ? ~(u128)0 : ((u128)1 << (bytes * 8)) - 1;
}

enum operation
{
    OP_ADD,
    OP_CLEAR,
    OP_XOR,
    OP_SET,
    OP_SWAP
};

static u128 combine(enum operation op, u128 old, u128 operand, u128 carry)
{
    switch (op)
    {
    case OP_ADD:
        return old + operand + carry;
    case OP_CLEAR:
        return old & ~operand;
    case OP_XOR:
        return old ^ operand;
    case OP_SET:
        return old | operand;
    default:
        return operand;
    }
}

// Applies an operation to the bytes [shift, shift + bytes) of a chunk and returns what was there.
static u128 chunk_apply(u128 *chunk, unsigned shift, unsigned bytes, enum operation op, u128 operand, u128 carry)
{
    u128 mask = low_bits(bytes);
    u128 seen = chunk_load(chunk);
    for (;;)
    {
        u128 old = (seen >> (shift * 8)) & mask;
        u128 wanted = (seen & ~(mask << (shift * 8))) | ((combine(op, old, operand & mask, carry) & mask) << (shift * 8));
        if (chunk_swap(chunk, &seen, wanted))
        {
            return old;
        }
    }
}

// An operand of up to 16 bytes that begins in one chunk and ends in the next.
struct split
{
    u128 *low;
    u128 *high;
    unsigned shift;
    unsigned low_bytes;
    unsigned high_bytes;
};

static struct split split_at(uint64_t address, unsigned bytes)
{
    struct split s;
    s.low = (u128 *)(address & ~UINT64_C(15));
    s.high = s.low + 1;
    s.shift = address & 15;
    s.low_bytes = 16 - s.shift;
    s.high_bytes = bytes - s.low_bytes;
    return s;
}

// Fails here, before anything has changed, if either half cannot be written. Only a page that is closed between this
// and the change itself, and stays closed, leaves the change half done.
static void split_probe(const struct split *s)
{
    chunk_apply(s->low, 0, 16, OP_CLEAR, 0, 0);
    chunk_apply(s->high, 0, 16, OP_CLEAR, 0, 0);
}

static u128 split_apply(const struct split *s, enum operation op, u128 operand)
{
    // Nothing flows from the high half to the low one, and only a carry the other way.
    u128 low = chunk_apply(s->low, s->shift, s->low_bytes, op, operand, 0);
    u128 carry = op == OP_ADD ? ((low + (operand & low_bits(s->low_bytes))) >> (s->low_bytes * 8)) & 1 : 0;
    u128 high = chunk_apply(s->high, 0, s->high_bytes, op, operand >> (s->low_bytes * 8), carry);
    return low | high << (s->low_bytes * 8);
}

static u128 split_compare_swap(const struct split *s, u128 expected, u128 wanted)
{
    u128 low_mask = low_bits(s->low_bytes), high_mask = low_bits(s->high_bytes);
    for (;;)
    {
        u128 low = chunk_load(s->low), high = chunk_load(s->high);
        u128 old = ((low >> (s->shift * 8)) & low_mask) | (high & high_mask) << (s->low_bytes * 8);
        if (old != expected)
        {
            return old;
        }

        u128 new_low = (low & ~(low_mask << (s->shift * 8))) | (wanted & low_mask) << (s->shift * 8);
        u128 new_high = (high & ~high_mask) | ((wanted >> (s->low_bytes * 8)) & high_mask);
        if (!chunk_swap(s->low, &low, new_low))
        {
            continue;
        }

        for (;;)
        {
            if (chunk_swap(s->high, &high, new_high))
            {
                return old;
            }

            if ((high & high_mask) != (expected >> (s->low_bytes * 8)))
            {
                break;
            }

            // Only bytes next to the operand changed.
            new_high = (high & ~high_mask) | ((wanted >> (s->low_bytes * 8)) & high_mask);
        }

        // The high half changed in between: take the low half back and look again. If that has changed too, the value
        // there is another thread's and stays.
        low = chunk_load(s->low);
        while (((low >> (s->shift * 8)) & low_mask) == (wanted & low_mask) &&
               !chunk_swap(s->low, &low, (low & ~(low_mask << (s->shift * 8))) | (expected & low_mask) << (s->shift * 8)))
        {
        }
    }
}

// x86 locks the bus for an atomic that crosses a cache line. ARM64 raises an alignment fault for one that
// crosses 16 bytes. Here each half is changed with one atomic of its own, and split_lock keeps split atomics apart. So
// no update by another split atomic is lost, and none by an ordinary atomic while this one adds, exchanges or
// changes bits. What x86 also promises and this does not: another thread can see the new low half together with the
// old high half for a moment. And a compare and exchange that finds the high half changed cannot put the low half
// back if another thread has changed that in this moment: both changes of the low half then stay.
//
// Returns false for an instruction the translator does not emit.
static bool run_split_atomic(uint32_t word, uint64_t *x)
{
    unsigned rs = word >> 16 & 31, rn = word >> 5 & 31, rt = word & 31;
    if ((word & 0x3FE0FC00) == 0x08E0FC00 && word >> 30 != 0)
    {
        // casal
        unsigned bytes = 1u << (word >> 30);
        struct split s = split_at(x[rn], bytes);
        split_probe(&s);
        uint64_t old = (uint64_t)split_compare_swap(&s, read_register(x, rs) & width_mask(bytes), read_register(x, rt) & width_mask(bytes));
        if (rs != 31)
        {
            x[rs] = old;
        }

        return true;
    }

    if ((word & 0xBFE0FC00) == 0x0860FC00)
    {
        // caspal of two words. That of two double words is cmpxchg16b, which faults on x86 too.
        if (word >> 30 & 1)
        {
            return false;
        }

        struct split s = split_at(x[rn], 8);
        split_probe(&s);
        uint64_t old = (uint64_t)split_compare_swap(&s, (uint32_t)x[rs] | x[rs + 1] << 32, (uint32_t)x[rt] | x[rt + 1] << 32);
        x[rs] = (uint32_t)old;
        x[rs + 1] = old >> 32;
        return true;
    }

    if ((word & 0x3FE00C00) == 0x38E00000 && word >> 30 != 0)
    {
        // ldaddal, ldclral, ldeoral, ldsetal, swpal
        unsigned code = word >> 12 & 15;
        if (code > 3 && code != 8)
        {
            return false;
        }

        unsigned bytes = 1u << (word >> 30);
        struct split s = split_at(x[rn], bytes);
        split_probe(&s);
        uint64_t old = (uint64_t)split_apply(&s, code == 8 ? OP_SWAP : (enum operation)code, read_register(x, rs) & width_mask(bytes));
        if (rt != 31)
        {
            x[rt] = old;
        }

        return true;
    }

    return false;
}

static void lock_splits(void)
{
    while (atomic_flag_test_and_set_explicit(&split_lock, memory_order_acquire))
    {
        __builtin_arm_yield();
    }
}

static void unlock_splits(void)
{
    atomic_flag_clear_explicit(&split_lock, memory_order_release);
}

static void chain(int number, siginfo_t *info, void *context)
{
    const struct sigaction *previous = number == SIGSEGV ? &previous_segv : &previous_bus;
    if (previous->sa_flags & SA_SIGINFO)
    {
        previous->sa_sigaction(number, info, context);
    }
    else if (previous->sa_handler == SIG_DFL || previous->sa_handler == SIG_IGN)
    {
        // Ignoring a fault would repeat it forever. Returning with the default action ends the process there.
        signal(number, SIG_DFL);
    }
    else
    {
        previous->sa_handler(number);
    }
}

static bool set_port(mach_port_t port, exception_behavior_t behavior, thread_state_flavor_t flavor)
{
    mach_port_t self = mach_thread_self();
    kern_return_t result = thread_set_exception_ports(self, EXC_MASK_BAD_ACCESS, port, behavior, flavor);
    mach_port_deallocate(mach_task_self(), self);
    return result == KERN_SUCCESS;
}

static bool take_faults(struct guest_thread *thread)
{
    if (thread->host_has_port && set_port(MACH_PORT_NULL, EXCEPTION_DEFAULT, THREAD_STATE_NONE))
    {
        thread->host_has_port = 0;
    }

    return !thread->host_has_port;
}

// Asks the runner. Its code may have had a fault of its own, which gives the port back.
static bool resolve(struct guest_thread *thread, struct guest_fault *fault)
{
    return thread->resolve(thread->context, fault) && take_faults(thread);
}

// .NET makes NullReferenceExceptions of faults below this address, and ends the process for one in managed code above.
#define LOWEST_HOST_FAULT UINT64_C(0x10000)

static bool resolve_for_host(struct guest_fault *fault)
{
    int (*resolver)(struct guest_fault *) = atomic_load_explicit(&host_resolver, memory_order_acquire);
    Dl_info image;
    if (resolver == NULL || fault->is_misaligned || fault->address < LOWEST_HOST_FAULT || fault->address == fault->pc ||
        pthread_getspecific(resolving_key) != NULL)
    {
        return false;
    }

    // Managed code is in no image. It must not touch memory that can fault: .NET ends the process if managed code
    // calls the resolver from there. Passing the fault on ends it as well, but with the stack trace of the mistake.
    if (dladdr((const void *)fault->pc, &image) == 0)
    {
        return false;
    }

    pthread_setspecific(resolving_key, &host_resolver);
    bool resolved = resolver(fault) != 0;
    pthread_setspecific(resolving_key, NULL);
    return resolved;
}

// A fault that guest code has nothing to do with.
static void pass_on(struct guest_thread *thread, int number, siginfo_t *info, void *context)
{
    if (thread != NULL && thread->port != MACH_PORT_NULL && !thread->host_has_port &&
        set_port(thread->port, thread->behavior, thread->flavor))
    {
        thread->host_has_port = 1;
        return;
    }

    // Also where a fault ends up that .NET has just refused to handle.
    chain(number, info, context);
}

static void handle_fault(int number, siginfo_t *info, void *context)
{
    int saved_errno = errno;
    struct guest_thread *thread = pthread_getspecific(thread_key);
    ucontext_t *user = context;
    _STRUCT_MCONTEXT64 *machine = user->uc_mcontext;
    uint64_t pc = machine->__ss.__pc;
    const uint32_t alignment_fault = 0x21;
    struct guest_fault fault = {
        .pc = pc,
        .address = machine->__es.__far,
        .is_write = machine->__es.__esr >> 6 & 1,
        .is_misaligned = (machine->__es.__esr & 0x3F) == alignment_fault,
        .registers = machine->__ss.__x,
    };
    if (thread == NULL)
    {
        if (!resolve_for_host(&fault))
        {
            pass_on(NULL, number, info, context);
        }

        errno = saved_errno;
        return;
    }

    if (pc >= (uint64_t)copy_begin && pc < (uint64_t)copy_failed)
    {
        // The resolver may open the page. If not, the copy fails, and with it the instruction it was made for.
        fault.pc = 0;
        if (!resolve(thread, &fault))
        {
            thread->failed_address = fault.address;
            thread->failed_is_write = fault.is_write;
            machine->__ss.__pc = (uint64_t)copy_failed;
        }

        errno = saved_errno;
        return;
    }

    if (thread->in_access)
    {
        // One half of a split atomic. The resolver may open the page. If not, the guest's own instruction fails.
        // To x86 a locked instruction is a write, and begins at its operand and not at the 16 bytes around it.
        fault.pc = 0;
        fault.is_write = 1;
        fault.address = fault.address < thread->operand ? thread->operand : fault.address;

        // The resolver may wait for a thread with a split atomic of its own, and may have faults of its own.
        thread->in_access = 0;
        unlock_splits();
        if (!resolve(thread, &fault))
        {
            thread->failed_address = fault.address;
            siglongjmp(thread->recover, 1);
        }

        lock_splits();
        thread->in_access = 1;
        errno = saved_errno;
        return;
    }

    if (pc < thread->code_start || pc >= thread->code_end)
    {
        if (!resolve_for_host(&fault))
        {
            pass_on(thread, number, info, context);
        }

        errno = saved_errno;
        return;
    }

    // Guest code changes how the CPU rounds, flushes and merges; the resolver must not run like that. Returning
    // from the signal restores the guest's setting.
    __builtin_arm_wsr64("fpcr", 0);
    if (fault.is_misaligned)
    {
        bool done = false;
        uint32_t word = *(const uint32_t *)pc;
        thread->operand = machine->__ss.__x[word >> 5 & 31];
        if (sigsetjmp(thread->recover, 0) == 0)
        {
            lock_splits();
            thread->in_access = 1;
            done = run_split_atomic(word, machine->__ss.__x);
            thread->in_access = 0;
            unlock_splits();
        }
        else
        {
            fault.address = thread->failed_address;
            fault.is_write = 1;
            fault.is_misaligned = 0;
        }

        if (done)
        {
            thread->split_atomics++;
            machine->__ss.__pc = pc + 4;
            errno = saved_errno;
            return;
        }
    }

    resolve(thread, &fault);
    machine->__ss.__pc = fault.pc;
    errno = saved_errno;
}

static bool installed;

static void destroy(void *record)
{
    struct guest_thread *thread = record;
    if (thread->port != MACH_PORT_NULL)
    {
        mach_port_deallocate(mach_task_self(), thread->port);
    }

    free(thread);
}

static void install(void)
{
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_sigaction = handle_fault;
    action.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&action.sa_mask);
    installed = pthread_key_create(&thread_key, destroy) == 0 && pthread_key_create(&resolving_key, NULL) == 0 &&
                sigaction(SIGSEGV, &action, &previous_segv) == 0 && sigaction(SIGBUS, &action, &previous_bus) == 0;
}

static bool ensure_installed(void)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, install);
    return installed;
}

// Has the faults of host code brought to a resolver first. Returns zero if the signal handler is missing.
__attribute__((visibility("default"))) int sharpemu_host_faults_install(int (*resolver)(struct guest_fault *fault))
{
    atomic_store_explicit(&host_resolver, resolver, memory_order_release);
    return ensure_installed();
}

// Prepares the calling thread for guest code. Returns its record, which lives as long as the thread, or NULL.
__attribute__((visibility("default"))) struct guest_thread *sharpemu_guest_thread_create(void)
{
    struct guest_thread *thread = ensure_installed() ? calloc(1, sizeof *thread) : NULL;
    if (thread == NULL)
    {
        return NULL;
    }

    exception_mask_t masks[EXC_TYPES_COUNT];
    mach_port_t ports[EXC_TYPES_COUNT];
    exception_behavior_t behaviors[EXC_TYPES_COUNT];
    thread_state_flavor_t flavors[EXC_TYPES_COUNT];
    mach_msg_type_number_t count = EXC_TYPES_COUNT;
    mach_port_t self = mach_thread_self();
    kern_return_t result = thread_get_exception_ports(self, EXC_MASK_BAD_ACCESS, masks, &count, ports, behaviors, flavors);
    mach_port_deallocate(mach_task_self(), self);
    if (result == KERN_SUCCESS && count != 0)
    {
        thread->port = ports[0];
        thread->behavior = behaviors[0];
        thread->flavor = flavors[0];
    }

    if (result != KERN_SUCCESS || pthread_setspecific(thread_key, thread) != 0)
    {
        destroy(thread);
        return NULL;
    }

    thread->host_has_port = 1;
    return thread;
}

// Takes the calling thread's access faults from .NET. Needed before guest code runs while host_has_port is set.
__attribute__((visibility("default"))) int sharpemu_guest_thread_take_faults(struct guest_thread *thread)
{
    return take_faults(thread);
}

// Copies to or from guest memory on behalf of a guest instruction, whose faults go to the resolver like those of
// translated code. Returns zero if one stays; the fault is then in failed_address and failed_is_write, and part of
// the bytes may have been copied. The barriers keep the x86 order between this access and those of translated code.
__attribute__((visibility("default"))) int sharpemu_guest_copy(struct guest_thread *thread, void *to, const void *from, size_t bytes,
                                                               struct guest_fault *fault)
{
    __builtin_arm_dmb(0xB); // ish
    if (copy_guest_memory(to, from, bytes))
    {
        __builtin_arm_dmb(0x9); // ishld
        return 1;
    }

    fault->address = thread->failed_address;
    fault->is_write = thread->failed_is_write;
    return 0;
}
