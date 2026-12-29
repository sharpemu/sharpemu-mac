// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Runs small x86-64 programs and reports the registers, flags and memory they leave behind.
//
// stdin, per case: u32 code size, code, u64 gpr[16], u64 rflags, u8 ymm[16][32], u64 mxcsr, data[4096].
// stdout, per case: the same without the code.
// Each result is flushed, so a crash can be pinned to the case that caused it.
// The code runs at CODE and the data sits at DATA, the same addresses the translator's tests use. It
// ends with "jmp [rip]" through the literal behind it, which this program points at its own exit.

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CODE ((uint8_t *)0x200000000000)
#define DATA ((uint8_t *)0x200000100000)
#define DATA_SIZE 4096
#define CODE_SIZE 65536

uint64_t gpr[16], flags, host_rsp, mxcsr;
uint8_t ymm[16][32];
uint32_t host_mxcsr = 0x1F80;
void *entry = CODE;

#define EACH_YMM(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define LOAD(n) "vmovups _ymm+" #n "*32(%rip), %ymm" #n "\n"
#define SAVE(n) "vmovups %ymm" #n ", _ymm+" #n "*32(%rip)\n"
// Empty registers keep what the program before left in them, and fnsave shows it. Zeros in all eight make the answer to a
// program independent of the programs that ran earlier in the process.
#define CLEAR_X87 "fninit\nfldz\nfldz\nfldz\nfldz\nfldz\nfldz\nfldz\nfldz\nfninit\n"

__asm__(".text\n"
        ".globl _run\n_run:\n"
        "pushq %rbx\npushq %rbp\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
        "movq %rsp, _host_rsp(%rip)\n"
        CLEAR_X87
        EACH_YMM(LOAD)
        "ldmxcsr _mxcsr(%rip)\n"
        "pushq _flags(%rip)\npopfq\n"
        "movq _gpr+0(%rip), %rax\nmovq _gpr+8(%rip), %rcx\nmovq _gpr+16(%rip), %rdx\nmovq _gpr+24(%rip), %rbx\n"
        "movq _gpr+32(%rip), %rsp\nmovq _gpr+40(%rip), %rbp\nmovq _gpr+48(%rip), %rsi\nmovq _gpr+56(%rip), %rdi\n"
        "movq _gpr+64(%rip), %r8\nmovq _gpr+72(%rip), %r9\nmovq _gpr+80(%rip), %r10\nmovq _gpr+88(%rip), %r11\n"
        "movq _gpr+96(%rip), %r12\nmovq _gpr+104(%rip), %r13\nmovq _gpr+112(%rip), %r14\nmovq _gpr+120(%rip), %r15\n"
        "jmpq *_entry(%rip)\n"
        ".globl _leave_guest\n_leave_guest:\n"
        "movq %rax, _gpr+0(%rip)\nmovq %rcx, _gpr+8(%rip)\nmovq %rdx, _gpr+16(%rip)\nmovq %rbx, _gpr+24(%rip)\n"
        "movq %rsp, _gpr+32(%rip)\nmovq %rbp, _gpr+40(%rip)\nmovq %rsi, _gpr+48(%rip)\nmovq %rdi, _gpr+56(%rip)\n"
        "movq %r8, _gpr+64(%rip)\nmovq %r9, _gpr+72(%rip)\nmovq %r10, _gpr+80(%rip)\nmovq %r11, _gpr+88(%rip)\n"
        "movq %r12, _gpr+96(%rip)\nmovq %r13, _gpr+104(%rip)\nmovq %r14, _gpr+112(%rip)\nmovq %r15, _gpr+120(%rip)\n"
        "movq _host_rsp(%rip), %rsp\n"
        "pushfq\npopq _flags(%rip)\n"
        "cld\n"
        "stmxcsr _mxcsr(%rip)\n"
        "ldmxcsr _host_mxcsr(%rip)\n"
        EACH_YMM(SAVE)
        "vzeroupper\n"
        "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbp\npopq %rbx\n"
        "retq\n");

void run(void);
void leave_guest(void);

int main(void)
{
    if (mmap(CODE, CODE_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != CODE ||
        mmap(DATA, 16384, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) != DATA)
    {
        perror("mmap");
        return 1;
    }

    uint32_t size;
    static uint8_t code[1024];
    while (fread(&size, sizeof size, 1, stdin) == 1)
    {
        if (size < 14 || size > sizeof code || fread(code, 1, size, stdin) != size ||
            fread(gpr, sizeof gpr, 1, stdin) != 1 || fread(&flags, sizeof flags, 1, stdin) != 1 ||
            fread(ymm, sizeof ymm, 1, stdin) != 1 || fread(&mxcsr, sizeof mxcsr, 1, stdin) != 1 ||
            fread(DATA, 1, DATA_SIZE, stdin) != DATA_SIZE)
        {
            fprintf(stderr, "bad request\n");
            return 1;
        }

        void *target = (void *)leave_guest;
        memcpy(code + size - 8, &target, 8);
        memcpy(CODE, code, size);
        run();
        if (fwrite(gpr, sizeof gpr, 1, stdout) != 1 || fwrite(&flags, sizeof flags, 1, stdout) != 1 ||
            fwrite(ymm, sizeof ymm, 1, stdout) != 1 || fwrite(&mxcsr, sizeof mxcsr, 1, stdout) != 1 ||
            fwrite(DATA, 1, DATA_SIZE, stdout) != DATA_SIZE || fflush(stdout) != 0)
        {
            return 1;
        }
    }

    return 0;
}
