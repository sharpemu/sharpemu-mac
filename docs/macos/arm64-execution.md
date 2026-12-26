# Native arm64 guest execution

The emulator runs guest x86-64 code directly, so today its main process is an x86-64 process under Rosetta 2.
Apple ends general-purpose Rosetta after macOS 27. This page describes the replacement: a translator from x86-64 to
ARM64 inside a native osx-arm64 process. It is a separate build (`-p:SharpEmuNativeArm64=true`, below); the default
build still runs under Rosetta.

## Decisions (2026-12-24)

- Our own translator, in C#, in `src/SharpEmu.Cpu.Translation`. Iced decodes.
- The native build needs macOS 26.5 or later.
- The Rosetta build keeps shipping until the native one runs the smoke set and Demon's Souls with the same image and
  equal or better frame rate. Then it is removed.
- Releases are signed with a Developer ID profile that carries the cross-architecture entitlement (below). Builds
  without it work too, with slower memory ordering.

## How it works

A region is everything reachable from an entry point through direct jumps and past calls, up to the start of another
known function. It becomes one piece of ARM64 code. It can be entered at its first instruction, at every return address
behind a call and at every target of a direct jump: its joints. So a function is translated once however many calls it
makes. A region ends where another one already has the code that follows, and links to it. Without that, each case of a
switch came with a copy of the rest of its function, because only an indirect jump leads to a case: a game with 143 MB
of code filled the 1 GiB for translations in ten minutes.

| Guest | Host |
| --- | --- |
| rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15 | x0-x15 (the x86 encoding order) |
| ZF, SF, OF | NZCV |
| CF | NZCV.C, inverted, so x86 compares need no fix-up |
| PF, AF | the parity byte in x26, bit 4 of x27 |
| ymm0-ymm15, bits 0-127 | v0-v15 |
| ymm0-ymm7, bits 128-255 | v24-v31 |
| ymm8-ymm15, bits 128-255 | in `GuestState` |
| thread state | x28 points at `GuestState` |
| MXCSR | FPCR and FPSR |
| the return stack | x25 |
| temporaries | x16, x17, x19-x24, v16-v23 |

x18 belongs to macOS and is never used. The host stack pointer is never the guest's, so signals cannot touch the guest
red zone. A flag is only computed when something can read it; leaving a region counts as reading all of them. The one
exception is a loop left through `ExitRequested`: a flag that the loop overwrites before reading may then be stale.

Backward jumps, backward calls and the dispatcher test `GuestState.ExitRequested`, so another thread can always bring a
guest thread out without a signal. An instruction that is not implemented ends execution at its own address with
`GuestExit.Unsupported`; nothing is guessed. Code that is not mapped ends it with `GuestExit.UnmappedCode` and is not
remembered, so it can be mapped later.

Instructions whose answer is the console's rather than the Mac's (`cpuid`, `xgetbv`, `rdtsc`, `rdtscp`, `rdpru`,
`rdpid`, `rdrand`, `rdseed`) end it with `GuestExit.System`: the caller answers and moves Rip on. Instructions the
console's CPU does not have (XOP, TBM, AVX-512, 256-bit AES) are refused like unimplemented ones.

A range of addresses stands for the host. Nothing in it is translated: reaching one ends the run, and the caller sees
in Rip which one it was.

### Connection to the emulator

`DirectExecutionBackend` serves both builds. The scheduler, the import gateway, guest callbacks and the fault recovery
chain are the same; `DirectExecutionCapabilities.TranslatedGuestCode` selects the lowest step, which is in
`DirectExecutionBackend.Translation.cs`. `GuestTranslation` holds the session's `GuestCode` and the reserved range:
one address for each import, one for the return from an entry function, one for a context transfer. For an import,
`CallImport` lays out in host memory what the x64 trampoline puts on the guest's stack, and calls the same gateway. The
gateway asks `ImportStackPointer` where the guest's stack is.

A fault, a trap or an unimplemented instruction also returns from `Run`. `RecoverTranslated` puts it in the form the
x64 signal bridge produces and hands it to the same chain. It runs outside any signal handler, so it may take locks and
allocate. A guest fault nobody recovers ends the process, as on x64.

The import stubs that the emulator emits as x86 code (memory copies, mutexes, constants, thread-local reads) are
translated like guest code. Their thread-local reads use `gs:[key * 8]`, the pthread slots of an x86-64 macOS process;
an arm64 process has the same array at `TPIDRRO_EL0`, so the translated gs base points there. Stubs that call host
functions, such as the clock, stay x64-only and go through the import gateway instead.

The sleep of a guest thread that only waits (`SHARPEMU_IDLE_THREADS`, `IdleWaitHooks`) is such a stub too. It needs three
host functions, which are three more addresses of the reserved range: `CallRoutine` yields, sleeps or gives the thread's
number and returns to the stub. The monitor that finds these threads reads their registers. A signal would show those of
the translation, so `GuestRunner.TryCapture` asks the thread: it leaves translated code at its next jump back, writes its
registers down and goes on. A thread inside an import does not answer.

### One set of translations

`GuestCode` holds the translations of one guest address space. Each guest thread runs them through a `GuestRunner` of
its own, which holds its registers and its return stack. A thread that needs a translation makes it itself, without a
lock; if another was faster, the result is thrown away.

`GuestCode.Prepare` translates a list of functions up front on several threads. All 132,353 functions of the Demon's
Souls program take 1.2 to 2.4 s on eight threads of an M4 and 2.9 s on one, and become 97 MiB of ARM64 code (110 MiB
with `MemoryOrdering.Barriers`). So there is no cache on disk.

`GuestCode.Invalidate` drops the translations of code that was changed or unmapped. It never waits for a guest thread,
because that thread may itself wait for something the caller holds. Every joint of a region begins with a `nop`, one of
the few instructions that may be replaced while another thread runs it. `Invalidate` turns it into a branch that
leaves for the runner, points the links from other regions back at the dispatcher, and clears the dispatch table. A
thread inside the old code notices when it next calls, returns, jumps or leaves the region, which is no later than x86
promises. Old code is not freed: a thread or a return stack may still refer to it.

The emulator reports changed code through `HostMemory.CodeChanged`: when a page is given an executable protection, when
executable memory is unmapped, and when the emulator itself writes code. **Not detected:** a guest that writes to code
that stays writable and executable, or through a second mapping of the same memory (`sceKernelJitCreateSharedMemory`).
It would go on running the old translation.

### Links and returns

A direct jump or call out of a region is a single branch. It first goes to a stub for the dispatcher, and is patched to
go straight to its target once that is translated, if a branch reaches that far (128 MiB). Indirect jumps and calls go
through the dispatcher, a hash table with sets of four entries that all threads share.

A call also pushes the guest and the host return address on a ring of 1,024 entries that x25 points into
(`ReturnStack`), and branches with link. A return compares the guest address with the newest entry and, if they agree,
is a host `ret`, which the CPU predicts. Otherwise it looks through eight older entries, for a guest that unwound, and
then falls back to the dispatcher. The ring is only a prediction, so a guest may switch stacks or return in any order.

### Memory faults

`Native/guest-faults.c` handles SIGSEGV and SIGBUS for threads that run translated code. .NET gets the access faults of
its threads through a Mach port instead, and has no signal handler to fall back on, so a guest thread has that port
taken away. The first fault that is not the guest's puts it back and lets the instruction fault again, which gives the
usual `NullReferenceException`; the next entry into guest code takes it away once more.

`GuestRunner.FaultResolver` is asked first. If it says the access is possible now, the same host instruction runs again.
The emulator sets none, because its own resolvers may take locks and allocate, which a signal handler must not. Otherwise `Run` returns `GuestExit.MemoryFault` with the address,
and the general registers are those from before the instruction. So a read-modify-write sets its flags only after its
store, and its fault is reported as a write, as x86 does. A string instruction copies 32 bytes at a time; when that
faults, it goes on element by element, so its registers name the element that x86 would stop at. In every case the
instruction can run again and then gives the usual result. Until then, this differs from x86:

- a flag that the following code sets before reading it may be stale;
- a store in several parts that faults on its second page may already have written the first, and writes it again when
  the instruction runs again: vectors but for `movaps` and its like, masked stores, `fstp` of ten bytes, and an integer
  store of 8 bytes that is made in halves because it crosses;
- the vector register that a faulting 32-byte load was to fill may have changed;
- `vcvtps2ph` to memory has set its exception flags in MXCSR.

Managed code must not touch guest memory that can fault, on either build: .NET cannot call the resolver from a fault in
managed code and ends the process. Where the emulator acts in place of guest code, as for the return address and the
stack arguments of an import, it uses `GuestRunner.TryRead` and `TryWrite`. They copy in native code and report a fault.

An atomic that crosses a 16-byte boundary raises an alignment fault on ARM64, while x86 allows it at any address. The
handler then changes each half with an atomic of its own, one such instruction at a time. Another thread can briefly see
the new low half next to the old high half. No addition, exchange or change of bits is lost, whoever else is at work.
Only a `cmpxchg` that fails because an ordinary atomic has just changed the high half alone, while another one changes
the low half alone, leaves its own change of the low half behind.

### Moved addresses

macOS lets no process map a part of the address space that the console has (`GuestAddressWindow`). What the guest maps
there is really at a twin address. An access through the guest's address faults, and translated code then handles it by
itself: `GuestCode.Note` notes the instruction and drops the region it is in, and the next translation of the region
gives each memory access six more instructions, which move an address inside the window to its twin and leave the flags
alone. It is the whole region because code that works on an object there does so in many places: a game whose heap is
in the window would otherwise have each function translated once per access, and fill the code memory with what it
drops. Accesses through the stack or frame pointer, to the program's own data and to thread-local storage are left out
until one of them faults too. Once 512 instructions have met the window, it is clear that the game keeps its objects
there, and all new regions look from the start, which saves each of them the fault and the second translation. No guest
code is changed, and regions that never meet such an address stay as they are.
Implicit stack accesses and an access across one of the window's ends are refused. Guest stacks are at their twin from
the start. This works only because every such access faults: nothing of the host may ever be mapped inside the window.

Code inside the window is read from its twin and translated under its own address (`GuestTranslation.Read`). Its return
addresses and its constants are where the guest expects them, and going there costs nothing extra. A change of code
drops the translations under both addresses.

### Floating point

Code runs with FPCR.AH and FPCR.NEP set where the CPU has them (FEAT_AFP, `GuestRunner.AlternateFloat`). The CPU then
follows x86 by itself: NaN results are negative, the first operand's NaN wins, `minps` and `maxps` return the second
operand when in doubt, and scalar instructions keep the rest of the register. Without FEAT_AFP the last two are
spelled out in instructions, and the sign and payload of a NaN result can differ from x86.

`rcpps` and `rsqrtps` return the correctly rounded value. x86 only bounds their error, and a PS5's exact bits are not
known here. Setting MXCSR to raise exceptions is refused, because Apple's cores cannot trap on them.

The exception flags that MXCSR collects are those of x86, except after these:

- comparisons (`cmpps` and its relatives) whose predicate is quiet where ARM64's comparison is not, or the reverse;
- `addsubps`, `vfmaddsub...ps`, `dpps` and scalar comparisons, which also look at elements that do not count;
- `rcpps` and `rsqrtps`, which set none on x86;
- `roundps` with a rounding mode of its own, which does not report an inexact result;
- without FEAT_AFP also `minps` and `maxps`; denormal operands, which leave no flag while nothing is flushed; results
  that round up to the smallest normal number, which report an underflow; and fused multiply-adds of zero, infinity and
  a NaN, which report an invalid operation.

Without FEAT_AFP (M1 to M3) two more things are not possible at full speed. MXCSR can flush only denormal operands (DAZ)
or only denormal results (FTZ), and ARM64 then flushes both. With both set, a result that rounds up to the smallest
normal number becomes zero, because ARM64 looks before it rounds.

### Instructions in managed code

Some instructions are too long for a translation and too rare for that to matter. The runner carries them out in managed
code (`ManagedCode`), a whole run of them at a time.

- x87 (`X87Unit`, with exact arithmetic in `ExtendedMath`). Compilers use it only for `long double`, so games reach it
  through their C library, and ARM64 has no 80-bit numbers. Values, status word, tags and the register stack follow the
  manuals bit for bit. The transcendental functions, packed decimals and unmasked exceptions are refused.
- The string comparisons of SSE4.2 (`TextCompare`).
- `fxsave` and `fxrstor` (`FxState`).

### Cache control

The host keeps its caches coherent, for the GPU too. `clflush`, `clflushopt` and `clwb` therefore only read their
address, so that a bad one still faults. `monitorx` does the same, and `mwaitx` yields: it may end for any reason.

### Memory ordering

x86 promises an order between memory accesses that ARM64 does not. `MemoryOrdering.Hardware` emits plain loads and
stores and is only correct on a thread that called `thread_set_x86_64_compat(1)`. macOS allows that call only with the
`com.apple.developer.cross-architecture-support` entitlement from a provisioning profile; without it the call returns
`KERN_FAILURE`, and an ad-hoc signature that claims the entitlement is killed at launch. `MemoryOrdering.Barriers` is
correct everywhere. `HardwareOrdering.TryEnable` switches the calling thread and says whether it worked.
The emulator asks for it when a session starts, uses it on every guest thread if macOS agrees, and logs which of the two
is in use. No build has had the entitlement yet, so `Hardware` is untested with a game.

`Barriers` keeps the order in software. In spite of its name it avoids barriers wherever it can. A `dmb` in front of a
store often stalls an M4's performance core for 15 to 30 ns, for milliseconds on end, and at other times costs almost
nothing. A game that did this for every vector store lost most of a core to it.

- Accesses of 1 to 8 bytes use `ldapur` and `stlur` (FEAT_LRCPC2, every M-series CPU), which come with exactly the x86
  order. That includes the scalar `movss` and `movsd`, by way of a general register.
- There is no such load of 16 bytes. A plain one is followed by an `ldapur` of each half whose value is thrown away.
  What comes later waits for those, and since a CPU never sees one address go back in time, the plain load cannot have
  seen anything newer.
- `movaps`, `movapd` and `movdqa` store 16 bytes at once with `ldxp` and `stlxp`, because lock-free code swaps a pointer
  and its counter like that. The forms for any address, and 32 bytes, are one `stlur` for every 8 bytes. That is what
  Intel promises for them. AMD also promises 16 bytes at once for these forms if the address is aligned; a program that
  counts on that could see half a store.
- `movntps` and its relatives promise no order and are plain stores.
- A repeated `movs` or `stos` has one barrier before and one behind all of it, because x86 orders its accesses only
  against others. The emulator's own `memcpy` and `memset` stubs are such an instruction in this build.
- Atomics use the forms with acquire and release. A `cmpxchg` that finds another value stores nothing on ARM64 and then
  orders nothing before it, so a `stlur` to an unused place of the thread's own goes in front of it. Masked moves, gathers and `clzero` use barriers.

`ldapur` and `stlur` fault where an access crosses a 16-byte boundary, which x86 code does all the time and nobody can
tell beforehand. The fault handler then sends the thread through a detour (`GuestCode.DetourAround`): the same access
with a barrier and a branch back. After 16 such faults the region is dropped, and its next translation looks at the
address in the places that were found: where the access would cross, it is made in parts that do not if the address is a
multiple of 4, and only otherwise with a barrier. The thread still finishes its access by a detour, because a store in
several parts must not make any of them twice, and leaves the old region at its next jump back. `SHARPEMU_LOG_TRANSLATION=1` shows how many there are; one game had 17,000 of them, and
translating again for each one had taken a third more work than all the rest.

On an M4, a cached load and store take 0.22 ns without any order and 0.31 ns this way. Eight vector accesses take
0.7 ns and 3.6 ns; with barriers they took 80 to 126 ns on average. Loads that miss the cache lose more, because each
holds back later ones: a loop over scattered objects takes 6 ns for each with the hardware's order and 10 to 15 ns this
way. That is what the entitlement is still worth.

The emulator's own C# code needs the same care, because under Rosetta it had the x86 order for free. A `Volatile.Write`
holds back what was written before it, not what is written after it: code that clears a flag and then reuses the record
behind it needs `Volatile.Write` or `Volatile.WriteBarrier` for the reuse, and code that tests plain fields before it
reads guest memory needs `Volatile.ReadBarrier` in between. An import is a point in the guest's order: `CallImport` has
a full barrier before it and a load barrier behind it.

### Threads that wait in a loop

Under Rosetta the loader patches `pause` in short loops, so that a guest thread that spins for long gives its core away
(`SpinNapRuntime`). Here nothing is patched. The translator looks at the time at every `pause` that a jump back follows
within 96 bytes, and a thread that has spun for too long leaves `Run` with `GuestExit.Spinning`; the emulator lets it
sleep and it goes on. The times and the settings are the same in both builds (`SHARPEMU_SPIN_NAP*` in
`configuration.md`).

### Executable memory

`HostCodeMemory` reserves one MAP_JIT region of 1 GiB, whose pages cost nothing until they are used, and needs only
`allow-jit`. When it is full, translating fails with an error. The write goes through `Native/jit-memory.c`, which
explains why C# cannot do it.

## The native build

`dotnet publish src/SharpEmu.CLI -c Release -r osx-arm64 -p:SharpEmuNativeArm64=true` builds it. It goes to
`artifacts/profiles/native-arm64` and defines `SHARPEMU_NATIVE_ARM64`. `SHARPEMU_MAC_NATIVE_ARM64=1
scripts/macos/build-app.sh` makes an app bundle of it, in `artifacts/macos-arm64`. Three things differ from the x64 build:

- **Pages are 16 KiB**, for macOS and so for page protection (`HostPage`). The guest still sees its own page size.
  Data that is apart on 4 KiB pages can share one here: a store beside an image the GPU wrote faults on the image's
  watch. Everything that answers for a watched page therefore has to count in `HostPage.Bytes` or
  `TrackerLayout.PageBytes`. A filter that still counted in 4 KiB pages called such stores unrelated.
  The reverse also holds: what a store did not write must not be taken as written. A write that names its bytes changes
  nothing beside them, and the image cache keeps what it knows about fast-clear keys in 4 KiB units
  (`MetalImageCache.MetadataPages.cs`). One gap is left. A store that faults opens all 16 KiB until the next lookup of the
  surface. If the CPU writes the same clear key over the neighbouring keys in that time, their clear is not made. Doing
  the store exactly, with the page still watched, would close it, and would also save uploads.
- **There is no separate GPU process.** It exists to get the GPU work out of Rosetta. The one process therefore uses
  the garbage collector's server mode with four heaps, as the GPU process does. With the workstation mode, collections
  stopped the guest twice as often and nearly three times as long. Full collections run in the background. The Rosetta
  build cannot do that; here, doing them all at once stopped Demon's Souls for 140 to 160 ms every 40 s.
- **The address space is another one,** and `MacSharedRegion` settles it at start-up. On macOS 27 an arm64 process has
  0x1_8000_0000 to 0xF_C000_0000 reserved for the system's libraries, while the console loads programs at 0x8_0000_0000.
  The unused part is given back, and guest memory then lies as in the x64 process. The .NET heaps and malloc start at
  random addresses from 0x70_0000_0000 up, right behind the window of moved addresses. So the kernel places nothing
  there by itself; its choices above the window start at 0x80_0000_0000 (`GuestMemoryLayout.HostPlacementStart`). A
  title that insists on an address in between gets it if the process has nothing there, and is refused otherwise.
- **On macOS 26 programs are loaded somewhere else.** The reservation ends at 0x3_0000_0000 there, and malloc takes
  24 GiB behind it at a random address before any of our code runs. In about 70% of all starts that covers
  0x8_0000_0000. PS5 programs are position independent, so they always go to 0x7E_0000_0000 instead
  (`GuestMemoryLayout.ImageBase`), and the kernel's choices start at 0x80_0000_0000. The stacks of guest threads, at
  0xB_6000_0000 to 0xF_8000_0000 otherwise, go right below the programs (`GuestMemoryLayout.StackAreaStart`): titles
  rely on a stack being at an address the console could return. A title that insists on an address below 0xF_C000_0000
  gets it only if macOS has nothing there. `SHARPEMU_GUEST_LOW_ADDRESSES=0` gives a process on macOS 27 this layout.

MMX instructions are not implemented.

## Tests

`tests/SharpEmu.Cpu.Translation.Tests` runs random programs through the translator and through Rosetta
(`x86-oracle.c`) and compares registers, defined flags and memory. The tests skip where there is no Rosetta or no
arm64 process; `SHARPEMU_TEST_REQUIRE_ORACLE=1` makes that a failure. `SHARPEMU_TEST_ALTERNATE_FLOAT=0` runs them as on
an M1 to M3, without FEAT_AFP. GitHub's runners are M1.

Rosetta is a reference, not the definition. Where it differs from the manuals and real CPUs, the tests follow those:

| Instruction | What Rosetta does (macOS 27.2.1) |
| --- | --- |
| `movsxd` without REX.W | extends to 64 bits instead of moving 32 |
| `ptest`, `vtestps`, `vtestpd` | leave SF, OF, PF and AF alone instead of clearing them |
| `cmpxchg` | sets the flags of `cmp destination, accumulator`, the wrong way round; also clears the upper half of a 32-bit register it should not write |
| `vpsllvq`, `vpsrlvq` | look at 32 bits of the count instead of 64 |
| `vcvtps2ph` | rounds as MXCSR says when a reserved bit of the immediate is set |
| `mulx` | can miss what a 16-bit `mul` or `imul` before it wrote to `dx` |
| `vsqrtss/sd`, `vroundss/sd`, `vcvtsd2ss`, `vcvtss2sd` | keep bits 64-127 of the destination when it is known that those of the first source are zero, as after `vmovss`, `movd` or `xorps` |
| x87 aliases (`DC D0`, `DD C8`, `DE D0`, `DF C0`-`DF DF`), `fnsetpm` | not implemented |
| `fild`, `fld st(i)` | leave C1 alone instead of clearing it |
| `fprem1` | in rare cases leaves more than half of the divisor, with a quotient that is one too small |
| x87 stack underflow | gives back a NaN operand instead of the indefinite value |

`GuestElfTests` does the same with the code of a real program, for both kinds of memory ordering. It cuts straight
pieces out of a decrypted ELF, points their memory operands at test data and names the first instruction whose result
differs. The 670,000 different pieces of Demon's Souls give no difference. It runs only when told which
file: `SHARPEMU_TEST_GUEST_ELF=<path>`, and `SHARPEMU_TEST_GUEST_RANGE=<start>-<end>` (hexadecimal) for a part of it.
Pieces with SSE4A instructions are left out, because Rosetta cannot run them.

`MemoryOrderTests` runs two guest threads through patterns whose outcome x86 forbids and ARM64 allows. With `Barriers`
none may occur. With `Hardware` none may occur either once the test host has the entitlement; without it the test only
reports how often this Mac reorders.

`SHARPEMU_GUEST_PROFILE=<seconds>` samples the guest threads of a running game and logs which guest instructions they
spend their time at (`GuestProfile`). Other profilers see only addresses in the code memory.

## Status

The native build plays every game at hand as fast as the Rosetta build, with the same picture, and starts them faster.
Measured on 2026-12-24 on an M4 with 24 GB, three runs of each build in turn, memory ordered in software:

| Game | Native | Rosetta | First frame, native | First frame, Rosetta |
| --- | --- | --- | --- | --- |
| Demon's Souls, median frame | 63.4 / 64.2 / 68.5 ms | 63.1 / 63.0 / 63.9 ms | 7.5-9.4 s | 12.2-15.1 s |
| A Game About Digging A Hole | 55.1 / 55.6 / 54.6 fps | 55.4 / 53.8 / 55.2 fps | 8.0-13.8 s | 18.5-28.0 s |
| Hades, Superliminal, Void Terrarium, Dreaming Sarah | 60 fps | 60 fps | 0.8-8.9 s | 2.3-11.6 s |

The 68.5 ms run is a short one: it reached the 18 GB at which `run-game.sh` was told to stop after 23 s in the world.
Demon's Souls streams more textures in some boots, in both builds, and slows down with them. The limit counts all of the
native build, which is one process, but only the emulator's half of the Rosetta build.

Quake and Oregon, the rest of the smoke set, have not been tried.

What the translator covers was measured by decoding every function that
`tools/re/funcstarts.py` finds in the modules at hand: the executables of Demon's Souls, Superliminal, A Game About
Digging A Hole, Void Terrarium and Dreaming Sarah, and `libc` and `libSceNpCppWebApi` from Demon's Souls. Of those
6,936,489 instructions in 242,206 functions, it refuses five: `hlt` in `libc`, which is there to trap.

`InstructionSetTests` goes through every instruction that a PS5's CPU can run outside the kernel and pins the ones that
are refused. A program that reaches one stops there and says so:

- MMX, and `xsave` with its relatives;
- x87's transcendental functions, packed decimals and 16-bit environment;
- far transfers, segment registers and descriptor tables;
- branches and stack frames with an operand-size prefix, and the 16-bit `bswap`, whose result is undefined.

Single-thread kernels on an M4 (microseconds, best of 400; "native" is the same C code compiled for ARM64):

| Kernel | Native | Rosetta | Translator, hardware's order | Translator, software's order |
| --- | --- | --- | --- | --- |
| hash loop | 21 | 21 | 25 | 25 |
| shell sort | 121-136 | 129-146 | 105-109 | 79-113 |
| recursive tree insert | 29-33 | 33 | 34 | 41 |
| FFT butterfly of a game (vectors) | - | 18.9 | 11.6 | 25.4 |
| its transpose (vectors) | - | 6.8 | 4.8 | 10.3 |

The hardware's order needs the entitlement. The vectors show what it is worth.

## What is left

1. The entitlement: switch guest threads to the hardware's order, prove it with `MemoryOrderTests`, and measure a game.
2. The remaining smoke set (Quake and Oregon).
3. Guest code that writes to code which stays writable.
4. The refused instructions, when something needs them.
5. Release assets. CI builds the native bundle, but no release carries it yet, so its updater finds nothing newer.

The emulator's own suite runs in the native build too:
`dotnet test tests/SharpEmu.Libs.Tests -c Release -p:SharpEmuNativeArm64=true`. Tests that execute guest code carry
`[GuestExecutionFact]` and run in both builds. Those that check how the x64 build does something, such as the bytes of
an emitted stub or the signal bridge, carry `[NativeX64Fact]`.
