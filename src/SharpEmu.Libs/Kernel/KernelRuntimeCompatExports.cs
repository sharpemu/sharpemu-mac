// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.DsTrace;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Fiber;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace SharpEmu.Libs.Kernel;

public static partial class KernelRuntimeCompatExports
{
    private const ulong TlsErrnoOffset = 0x40;

    /// <summary>
    /// The guest's pid. A console title runs as a small fixed pid in its own
    /// process namespace, not the host's; getpid, sysctl kern.proc.* and kill
    /// all agree on this value (an intentional deviation).
    /// </summary>
    internal const int GuestProcessId = 74;

    /// <summary>The guest's parent pid (the console's SceSysCore-style launcher).</summary>
    internal const int GuestParentProcessId = 1;
    private const ulong TlsStackChkGuardBaseOffset = 0x800;
    private const ulong StackChkGuardFieldOffset = 0x10;
    private const ulong TlsProcParamOffset = 0x100;
    private const ulong TlsMallocReplaceOffset = 0x200;
    private const ulong TlsNewReplaceOffset = 0x300;
    private const int MallocReplaceSize = 0x70;
    private const int NewReplaceSize = 0x68;
    private const int OrbisTimesecSize = sizeof(long) + sizeof(uint) + sizeof(uint);
    // PS4/PS5 libkernel module-info ABI. The extended form is consumed by
    // sceKernelGetModuleInfoFromAddr and ends at byte 0x1A8; libc commonly
    // places its stack canary immediately after that caller-owned buffer.
    private const int ModuleInfoNameMaxBytes = 256;
    private const int ModuleInfoSize = 0x160;
    private const int ModuleInfoExSize = 0x1A8;
    private const ulong ModuleInfoNameOffset = 0x08;
    private const ulong ModuleInfoExHandleOffset = 0x108;
    private const ulong ModuleInfoExInitProcOffset = 0x128;
    private const ulong ModuleInfoExSegmentsOffset = 0x160;
    private const ulong ModuleInfoExSegmentCountOffset = 0x1A0;
    private const int ModuleInfoSegmentSize = 16;
    private const ulong GuestExecutableAddressFloor = 0x0000000800000000UL;
    private const ulong GuestExecutableAddressCeiling = 0x0000000880000000UL;
    private const ulong HostUnwindBoundarySize = 0x10_0000UL;
    private const ulong DefaultKernelTscFrequency = 10_000_000UL;
    internal const ulong GuestTscFrequency = 1_594_023_850UL;
    private const ulong PrtAreaStartAddress = 0x0000001000000000UL;
    private const ulong PrtAreaSize = 0x000000EC00000000UL;
    private const int AioInitParamSize = 0x3C;
    private const uint MemCommit = 0x1000;
    private const uint MemReserve = 0x2000;
    private const uint PageExecuteReadWrite = 0x40;
    private static readonly object _stateGate = new();
    private static readonly long _processStartCounter = Stopwatch.GetTimestamp();

    /// <summary>The Stopwatch reading the process-relative clocks count from (native clock stubs subtract it).</summary>
    public static long ProcessStartCounter => _processStartCounter;

    // The monotonic clocks' origin, under the name the shared fast-path stubs and wait deadlines use.
    internal static long MonotonicClockOrigin => _processStartCounter;
    private static readonly RdtscDelegate? _rdtscReader = CreateRdtscReader();
    private static readonly ulong _hostTscFrequency = ResolveKernelTscFrequency();
    private static readonly (bool Bmi2, bool TscAuxIsCpuNumber, string Evidence) _tscInstructions = ResolveTscInstructionSupport();
    private static readonly ulong _guestTscMultiplier = ResolveGuestTscMultiplier(_hostTscFrequency);
    private static readonly ulong _kernelTscFrequency = SelectGuestVisibleTscFrequency(_hostTscFrequency, _guestTscMultiplier);
    // The guest clock hold reads the same counter as ReadTscCounter (GuestClockHold).
    internal static readonly bool ClockHoldSourceRegistered = RegisterClockHoldSource();
    private static readonly ulong _stackChkGuardValue = 0xC0DEC0DECAFEBA00UL;
    private static readonly nint _stackChkGuardObjectAddress =
        HleDataSymbols.TryGetAddress("f7uOxY9mM1U", out var stackChkGuardAddress)
            ? unchecked((nint)stackChkGuardAddress)
            : AllocateStackChkGuardObject();
    private static ulong _applicationHeapApiAddress;
    private static ulong _processProcParamAddress;
    private static uint _gpoStateBits;
    // sceSysmodule load counts by module id (Load increments, Unload
    // decrements; IsLoaded is "count > 0").
    private static readonly Dictionary<uint, int> _sysmoduleLoadCounts = new();

    // SDK error_table.csv: 0x805A1000 "tried to load an unknown PRX",
    // 0x805A1001 "unloaded a PRX already unloaded, or the module is not loaded".
    internal const int SceSysmoduleErrorInvalidValue = unchecked((int)0x805A1000);
    internal const int SceSysmoduleErrorUnloaded = unchecked((int)0x805A1001);
    private static readonly object _prtApertureGate = new();
    // Base is where the aperture's memory really is; GuestBase is what the guest set, which differs
    // only for an aperture inside macOS 27's blocked window (GuestVaHole: the kernel keeps it Shift
    // higher, as it keeps the fixed mappings made into it).
    private static readonly (ulong Base, ulong Size, ulong GuestBase)[] _prtApertures =
        new (ulong Base, ulong Size, ulong GuestBase)[3];
    private static int _stackChkFailCount;
    private static long _usleepTraceCount;
    // A nap at most this long never takes the audio producer's precise spin (upstream's spin limit).
    private const ulong UsleepSpinLimitMicroseconds = 50;
    // SHARPEMU_USLEEP_SHORT_PUMP=1 restores the old behaviour of pumping the guest
    // scheduler on every sceKernelUsleep, including sub-millisecond ones.
    private static readonly bool _usleepShortPump =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_USLEEP_SHORT_PUMP"), "1", StringComparison.Ordinal);
    private static readonly bool _traceUsleep =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_USLEEP"), "1", StringComparison.Ordinal);
    private static long _usleepOneCalls;

    /// <summary>Set by the spin-nap runtime when it counts pause-probe activity
    /// (<c>SHARPEMU_PAUSE_DELAY_STATS</c>): sceKernelUsleep(1) is how spin backoffs that run out of
    /// pauses give up, so its rate is the A/B metric for the pause delay.</summary>
    internal static bool CountUsleepOneCalls;

    internal static long UsleepOneCalls => Volatile.Read(ref _usleepOneCalls);
    private static readonly bool _traceGuestThreads =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_GUEST_THREADS"), "1", StringComparison.Ordinal);

    // Adaptive nap for usleep(<1 ms) polling loops (a worker pool waiting for jobs). The
    // first short sleeps of a streak sleep exactly what they ask for, so a wait that ends
    // quickly stays fast. Once one thread has been polling for SHARPEMU_USLEEP_NAP_AFTER_US
    // (default 500 us) its short sleeps start to nap, but the nap escalates instead of
    // jumping to its ceiling: it starts at SHARPEMU_USLEEP_NAP_FLOOR_US (default 50 us) and
    // rises linearly to SHARPEMU_USLEEP_NAP_US (default 250 us; 0 turns naps off) over the
    // next SHARPEMU_USLEEP_NAP_RAMP_US (default 4000 us), so a short wait stays responsive
    // and only a long idle spin settles at the cheap ceiling. A request at or above the
    // floor is never stretched: usleep(100) sleeps ~100 us (a guest's GPU-label poll used to
    // pay 285 us per iteration). A streak ends when the thread spends more than 2 ms between
    // short sleeps or sleeps for 1 ms or more. Per thread, not per title.
    // SHARPEMU_USLEEP_NAP_LEGACY=1 restores the old fixed policy: after the streak window
    // every short sleep sleeps max(requested, SHARPEMU_USLEEP_NAP_US).
    internal static readonly long UsleepNapMicroseconds =
        ReadNonNegativeEnvironmentInteger("SHARPEMU_USLEEP_NAP_US", 250);
    internal static readonly long UsleepNapFloorMicroseconds =
        Math.Min(ReadNonNegativeEnvironmentInteger("SHARPEMU_USLEEP_NAP_FLOOR_US", 50), UsleepNapMicroseconds);
    internal static readonly long UsleepNapRampMicroseconds =
        ReadNonNegativeEnvironmentInteger("SHARPEMU_USLEEP_NAP_RAMP_US", 4000);
    internal static readonly bool UsleepNapLegacy =
        string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_USLEEP_NAP_LEGACY"), "1", StringComparison.Ordinal);
    internal static readonly long _usleepNapAfterTicks =
        ReadNonNegativeEnvironmentInteger("SHARPEMU_USLEEP_NAP_AFTER_US", 500) * Stopwatch.Frequency / 1_000_000;
    internal static readonly long _usleepStreakGapTicks = Stopwatch.Frequency * 2 / 1000;

    [ThreadStatic]
    private static long _shortUsleepStreakStart;

    [ThreadStatic]
    private static long _lastShortUsleep;

    private static long ReadNonNegativeEnvironmentInteger(string name, long fallback) =>
        long.TryParse(Environment.GetEnvironmentVariable(name), out var value) && value >= 0
            ? value
            : fallback;

    /// <summary>
    /// How long a short sleep (or a yield, <paramref name="requestedMicroseconds"/> 0) that
    /// belongs to a streak of <paramref name="streakAgeTicks"/> should really sleep. Returns
    /// <paramref name="requestedMicroseconds"/> and sets <paramref name="napped"/> false
    /// while no nap applies; the arguments are the policy's tunables so tests can pin them.
    /// </summary>
    internal static long NapPolicyMicroseconds(
        long streakAgeTicks,
        long requestedMicroseconds,
        long napMicroseconds,
        long floorMicroseconds,
        long rampMicroseconds,
        long afterTicks,
        bool legacy,
        out bool napped)
    {
        napped = false;
        if (napMicroseconds <= 0 || streakAgeTicks < afterTicks)
        {
            return requestedMicroseconds;
        }

        if (legacy)
        {
            napped = true;
            return Math.Max(requestedMicroseconds, napMicroseconds);
        }

        // A request the guest made on purpose is honoured; only tiny requests and yields,
        // which carry no duration, are the busy-poll backoff the nap exists for.
        if (requestedMicroseconds >= floorMicroseconds && requestedMicroseconds > 0)
        {
            return requestedMicroseconds;
        }

        var floor = Math.Min(floorMicroseconds, napMicroseconds);
        var nap = napMicroseconds;
        if (rampMicroseconds > 0 && napMicroseconds > floor)
        {
            var rampTicks = rampMicroseconds * Stopwatch.Frequency / 1_000_000;
            var progress = Math.Min(1.0, (double)(streakAgeTicks - afterTicks) / rampTicks);
            nap = floor + (long)((napMicroseconds - floor) * progress);
        }

        napped = true;
        return Math.Max(requestedMicroseconds, nap);
    }

    /// <summary>
    /// The sub-millisecond usleep policy (see <see cref="UsleepNapMicroseconds"/>): returns
    /// true when this call napped, false when it slept just the requested time.
    /// </summary>
    internal static bool ShortUsleep(ulong micros)
    {
        var now = Stopwatch.GetTimestamp();
        if (_lastShortUsleep == 0 || now - _lastShortUsleep > _usleepStreakGapTicks)
        {
            _shortUsleepStreakStart = now;
        }

        _lastShortUsleep = now;
        // Like the FreeBSD kernel (kern_clock_nanosleep always blocks for a nonzero
        // interval), a short sleep never returns before its requested time. A bare yield
        // returned in well under a microsecond, so a guest that counts usleep(1) calls as
        // its timeout ("GPU hang after N polls") gave up long before real hardware would,
        // and before the streak above was old enough to nap. The wait is an
        // absolute-deadline host wait (mach_wait_until on macOS), never a millisecond
        // round-up.
        var sleepMicros = NapPolicyMicroseconds(
            now - _shortUsleepStreakStart, (long)micros, UsleepNapMicroseconds, UsleepNapFloorMicroseconds,
            UsleepNapRampMicroseconds, _usleepNapAfterTicks, UsleepNapLegacy, out var napped);
        HostTiming.SleepMicroseconds(sleepMicros);
        if (napped)
        {
            _lastShortUsleep = Stopwatch.GetTimestamp();
        }

        return napped;
    }

    private static readonly bool _stopwatchTicksAreNanoseconds =
        Stopwatch.Frequency == 1_000_000_000L;


    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate ulong RdtscDelegate();

    [SysAbiExport(
        Nid = "uvT2iYBBnkY",
        ExportName = "sceKernelSync",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSync(CpuContext ctx) => ctx.SetReturn(0);

    [SysAbiExport(
        Nid = "1jfXLRVzisc",
        ExportName = "sceKernelUsleep",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelUsleep(CpuContext ctx)
    {
        var micros = ctx[CpuRegister.Rdi];
        if (micros == 1 && CountUsleepOneCalls)
        {
            Interlocked.Increment(ref _usleepOneCalls);
        }

        var dsUsleep = DsTrace.Sched && DsTrace.Armed;
        var dsEnter = dsUsleep ? Stopwatch.GetTimestamp() : 0;
        var requested = TimeSpan.FromMicroseconds(micros);
        TraceUsleepSpin(ctx, micros);
        if (micros == 0)
        {
            ctx[CpuRegister.Rax] = 0;
            if (dsUsleep)
            {
                DsSched.Usleep(ctx, 0, dsEnter, 0, 0);
            }
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        // Sub-millisecond usleep is a worker polling backoff. Pump takes the global
        // guest-thread gate and scans every thread, so many workers spinning on
        // usleep(1) contend on it; the 1 ms dispatcher still pumps. The short sleep
        // below still blocks. SHARPEMU_USLEEP_SHORT_PUMP=1 restores the old always-Pump path.
        long dsPump = 0;
        if (micros >= 1000 || _usleepShortPump)
        {
            dsPump = dsUsleep ? Stopwatch.GetTimestamp() : 0;
            GuestThreadExecution.Scheduler?.Pump(ctx, "sceKernelUsleep");
            if (dsUsleep)
            {
                dsPump = Stopwatch.GetTimestamp() - dsPump;
            }
        }

        var traced = FrameTrace.Begin();

        // The sleep lasts in guest time: one the guest clock hold overlaps continues until that much guest time has passed.
        var sleepStart = GuestClockHold.GuestStopwatchTicks();
        var sleepGeneration = GuestClockHold.Generation;

        // An audio producer that runs behind the device naps for the time it asks (a timer wait takes about 0.5 ms).
        if (micros > UsleepSpinLimitMicroseconds && Audio.AudioOut2Exports.TryBeginPreciseNap(micros))
        {
            try
            {
                HostHighResolutionSleep.SpinMicroseconds(micros);
            }
            finally
            {
                Audio.AudioOut2Exports.EndPreciseNap();
            }

            GuestClockHold.FinishSleep(HostCompileStall.Shared, requested, sleepStart, sleepGeneration, StopwatchTicks(micros));
            FrameTrace.Wait(FrameTraceWait.GuestSleep, traced, micros);
            ctx[CpuRegister.Rax] = 0;
            if (dsUsleep)
            {
                DsSched.Usleep(ctx, micros, dsEnter, dsPump, 3);
            }
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var sleepDuration = StopwatchTicks(micros);
        var dsBranch = 2;
        if (micros < 1000)
        {
            dsBranch = ShortUsleep(micros) ? 1 : 0;
        }
        else
        {
            _lastShortUsleep = 0;
            // Precise sleep: rounding microseconds up to Thread.Sleep
            // milliseconds (which itself overshoots by a scheduler quantum)
            // hard-caps games that pace their frame loop with usleep.
            micros = Audio.AudioOut2Exports.ProducerSleepMicroseconds(micros);
            HostTiming.SleepMicroseconds((long)Math.Min(micros, long.MaxValue));
        }

        // The compile stall's hold of a long sleep, then the guest clock hold's: the later of the two, never their sum.
        GuestClockHold.FinishSleep(HostCompileStall.Shared, requested, sleepStart, sleepGeneration, sleepDuration);
        FrameTrace.Wait(FrameTraceWait.GuestSleep, traced, micros);
        ctx[CpuRegister.Rax] = 0;
        if (dsUsleep)
        {
            DsSched.Usleep(ctx, micros, dsEnter, dsPump, dsBranch);
        }
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // A usleep's microseconds in Stopwatch ticks, saturating.
    private static long StopwatchTicks(ulong micros) => SleepTicks(micros, 1_000_000, Stopwatch.Frequency);

    // count units (unitsPerSecond to the second) in ticks of a counter at frequency: a wide product, clamped only at the
    // end, so a sleep whose ticks fit is never cut short.
    internal static long SleepTicks(ulong count, ulong unitsPerSecond, long frequency) =>
        (long)UInt128.Min((UInt128)count * (ulong)frequency / unitsPerSecond, (ulong)long.MaxValue);

    private static void TraceUsleepSpin(CpuContext ctx, ulong micros)
    {
        if (!_traceUsleep)
        {
            return;
        }

        var count = Interlocked.Increment(ref _usleepTraceCount);
        if (count > 32 && count % 10000 != 0)
        {
            return;
        }

        var rbx = ctx[CpuRegister.Rbx];
        var r12 = ctx[CpuRegister.R12];
        var r13 = ctx[CpuRegister.R13];
        var lockAddress = rbx == 0 ? 0 : rbx + 0xF78;
        var lockText = "unreadable";
        if (lockAddress != 0 && ctx.TryReadUInt64(lockAddress, out var lockValue))
        {
            lockText = $"0x{lockValue:X16}";
        }

        var schedulerText = "unreadable";
        if (r12 != 0 && ctx.TryReadUInt64(r12 + 8, out var schedulerAddress))
        {
            schedulerText = $"0x{schedulerAddress:X16}";
        }

        var waitValueText = "unreadable";
        if (r13 != 0 && ctx.TryReadUInt64(r13, out var waitValue))
        {
            waitValueText = $"0x{waitValue:X16}";
        }

        var callerReturnText = "unreadable";
        var rbp = ctx[CpuRegister.Rbp];
        if (rbp != 0 && ctx.TryReadUInt64(rbp + 8, out var callerReturn))
        {
            callerReturnText = $"0x{callerReturn:X16}";
        }

        var returnRip = GuestThreadExecution.TryGetCurrentImportCallFrame(out var frame)
            ? frame.ReturnRip
            : 0UL;
        var thread = GuestThreadExecution.CurrentGuestThreadHandle;
        var fiber = FiberExports.GetCurrentFiberAddressForDiagnostics(ctx);

        Console.Error.WriteLine(
            $"[LOADER][TRACE] usleep#{count}: usec={micros} ret=0x{returnRip:X16} caller={callerReturnText} thread=0x{thread:X16} fiber=0x{fiber:X16} rbx=0x{rbx:X16} lock@+F78=0x{lockAddress:X16}:{lockText} r12=0x{r12:X16} scheduler@+8={schedulerText} r13=0x{r13:X16}:{waitValueText} r14=0x{ctx[CpuRegister.R14]:X16} r15=0x{ctx[CpuRegister.R15]:X16}");

        if (count % 100000 == 0 &&
            _traceGuestThreads &&
            GuestThreadExecution.Scheduler is { } scheduler)
        {
            foreach (var snapshot in scheduler.SnapshotThreads())
            {
                Console.Error.WriteLine(
                    $"[LOADER][TRACE] guest_thread.snapshot handle=0x{snapshot.ThreadHandle:X16} name='{snapshot.Name}' " +
                    $"state={snapshot.State} imports={snapshot.ImportCount} nid={snapshot.LastImportNid ?? "none"} " +
                    $"ret=0x{snapshot.LastReturnRip:X16} block={snapshot.BlockReason ?? "none"}");
            }
        }
    }

    [SysAbiExport(
        Nid = "QBi7HCK03hw",
        ExportName = "sceKernelClockGettime",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelClockGettime(CpuContext ctx)
    {
        var clockId = unchecked((int)ctx[CpuRegister.Rdi]);
        var timeAddress = ctx[CpuRegister.Rsi];
        if (timeAddress == 0)
        {
            return KernelErrno.Sce(OrbisErrno.EFAULT);
        }

        var errno = KernelClocks.TryGetTime(clockId, out var seconds, out var nanoseconds);
        if (errno != 0)
        {
            return KernelErrno.Sce(errno);
        }

        if (!KernelClocks.TryWriteTimespec(ctx, timeAddress, seconds, nanoseconds))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "wRYVA5Zolso",
        ExportName = "sceKernelClockGetres",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelClockGetres(CpuContext ctx)
    {
        var clockId = unchecked((int)ctx[CpuRegister.Rdi]);
        var resolutionAddress = ctx[CpuRegister.Rsi];
        var errno = KernelClocks.TryGetResolution(clockId, out var seconds, out var nanoseconds);
        if (errno != 0)
        {
            return KernelErrno.Sce(errno);
        }

        if (resolutionAddress != 0 &&
            !KernelClocks.TryWriteTimespec(ctx, resolutionAddress, seconds, nanoseconds))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// Reads a clock for an internal deadline computation (condvar timed
    /// waits). An id the guest could not have validated falls back to the
    /// monotonic clock instead of failing the wait.
    /// </summary>
    internal static void GetClockTime(int clockId, out long seconds, out long nanoseconds)
    {
        if (KernelClocks.TryGetTime(clockId, out seconds, out nanoseconds) != 0)
        {
            ReadMonotonicSinceStart(out seconds, out nanoseconds);
        }
    }

    // The monotonic clocks run on the guest clock: they stand still while GuestClockHold holds it.
    internal static void ReadMonotonicSinceStart(out long seconds, out long nanoseconds)
    {
        var processStartCounter = _processStartCounter;
        var elapsedTicks = GuestClockHold.GuestStopwatchTicks() - processStartCounter;
        if (_stopwatchTicksAreNanoseconds)
        {
            // Constant divisors let the JIT strength-reduce the division;
            // games call this thousands of times per second.
            seconds = elapsedTicks / 1_000_000_000L;
            nanoseconds = elapsedTicks - seconds * 1_000_000_000L;
        }
        else
        {
            seconds = elapsedTicks / Stopwatch.Frequency;
            nanoseconds = (elapsedTicks % Stopwatch.Frequency) * 1_000_000_000L / Stopwatch.Frequency;
        }
    }

    [SysAbiExport(
        Nid = "ejekcaNQNq0",
        ExportName = "sceKernelGettimeofday",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGettimeofday(CpuContext ctx)
    {
        var timeAddress = ctx[CpuRegister.Rdi];
        if (timeAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var now = DateTimeOffset.UtcNow;
        var seconds = now.ToUnixTimeSeconds();
        var microseconds = (now.Ticks % TimeSpan.TicksPerSecond) / 10;
        if (!ctx.TryWriteUInt64(timeAddress, unchecked((ulong)seconds)) ||
            !ctx.TryWriteUInt64(timeAddress + sizeof(long), unchecked((ulong)microseconds)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "n88vx3C5nW8",
        ExportName = "gettimeofday",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixGettimeofday(CpuContext ctx)
    {
        var timeAddress = ctx[CpuRegister.Rdi];
        var timezoneAddress = ctx[CpuRegister.Rsi];
        var now = DateTimeOffset.UtcNow;
        var seconds = now.ToUnixTimeSeconds();
        var microseconds = (now.Ticks % TimeSpan.TicksPerSecond) / 10;

        if (timeAddress != 0 &&
            (!ctx.TryWriteUInt64(timeAddress, unchecked((ulong)seconds)) ||
             !ctx.TryWriteUInt64(timeAddress + sizeof(long), unchecked((ulong)microseconds))))
        {
            return KernelErrno.Posix(ctx, OrbisErrno.EFAULT);
        }

        if (timezoneAddress != 0 &&
            (!TryWriteInt32(ctx, timezoneAddress, 0) ||
             !TryWriteInt32(ctx, timezoneAddress + sizeof(int), 0)))
        {
            return KernelErrno.Posix(ctx, OrbisErrno.EFAULT);
        }

        ctx[CpuRegister.Rax] = 0;
        return 0;
    }

    [SysAbiExport(
        Nid = "-2IRUCO--PM",
        ExportName = "sceKernelReadTsc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelReadTsc(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = ReadTscCounter();
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// The rate of the guest-visible TSC: what <c>sceKernelGetTscFrequency</c> and <c>machdep.tsc_freq</c> report, and
    /// what <see cref="ReadTscCounter"/>, the rewritten guest RDTSC/RDTSCP and the UD2 trap path count at. The console
    /// rate (<see cref="GuestTscFrequency"/>) while the guest TSC multiplier is on, else <see cref="HostTscFrequency"/>.
    /// Pair it only with a guest-visible counter value, never with a raw host <c>rdtsc</c>.
    /// </summary>
    internal static ulong TscFrequency => _kernelTscFrequency;

    /// <summary>
    /// The rate of the unscaled host counter: what <see cref="TryReadHostTsc"/> returns and what any <c>rdtsc</c> the
    /// emulator emits for itself counts at (the spin-nap probes, host-side stubs; the red-zone patcher never rewrites
    /// those). Under Rosetta 2 this is the translated RDTSC, about 1 GHz.
    /// </summary>
    internal static ulong HostTscFrequency => _hostTscFrequency;

    /// <summary>
    /// Whether the host executes the rewrite's BMI2 instructions (MULX, RORX): CPUID when it reports BMI2, else what
    /// the host package established by running them (Rosetta 2 executes them without reporting them).
    /// </summary>
    internal static bool HostExecutesTscScaling => _tscInstructions.Bmi2;

    /// <summary>How <see cref="HostExecutesTscScaling"/> was established, for logs and tests.</summary>
    internal static string TscScalingEvidence => _tscInstructions.Evidence;

    /// <summary>
    /// Whether the host RDTSCP's TSC_AUX is a CPU number, as the console's is (FreeBSD keeps the CPU id there) and as
    /// upstream passes it through. False under Rosetta 2, whose TSC_AUX is a constant 0xAAAAAAAB.
    /// </summary>
    internal static bool HostTscAuxIsCpuNumber => _tscInstructions.TscAuxIsCpuNumber;

    private static (bool Bmi2, bool TscAuxIsCpuNumber, string Evidence) ResolveTscInstructionSupport()
    {
        HostTscInstructionFacts facts;
        try
        {
            facts = HostPlatform.IsInitialized
                ? HostPlatform.Current.ProbeTscInstructions()
                : HostTscInstructionFacts.CpuidOnly with { Evidence = "no host platform registered to probe" };
        }
        catch (Exception exception) when (exception is InvalidOperationException or PlatformNotSupportedException)
        {
            facts = HostTscInstructionFacts.CpuidOnly with { Evidence = "host platform unavailable: " + exception.Message };
        }

        if (Bmi2.X64.IsSupported)
        {
            return (true, facts.TscAuxIsCpuNumber, "reported by CPUID");
        }

        return (facts.ExecutesBmi2, facts.TscAuxIsCpuNumber, "not reported by CPUID; " + facts.Evidence);
    }

    /// <summary>The guest-visible TSC rate for a host counter rate and a guest TSC multiplier (0 = off).</summary>
    internal static ulong SelectGuestVisibleTscFrequency(ulong hostFrequency, ulong multiplier) =>
        multiplier != 0 ? GuestTscFrequency : hostFrequency;

    internal static ulong GuestTscMultiplier => _guestTscMultiplier;

    internal static bool HostTscIsRdtsc => _rdtscReader is not null;

    // The host counter at the console rate. It keeps running while the guest clock is held: guest code reads it natively
    // too (GuestClockHold).
    internal static ulong ReadTscCounter() => ScaleTsc(
        TryReadHostTsc(out var counter) ? counter : unchecked((ulong)Math.Max(0, Stopwatch.GetTimestamp())),
        _guestTscMultiplier);

    internal static ulong ScaleTsc(ulong hostCounter, ulong multiplier) =>
        multiplier == 0 ? hostCounter : unchecked((ulong)(((UInt128)hostCounter * multiplier) >> 32));

    internal static ulong SelectGuestTscMultiplier(string? setting, bool hostHasBmi2, ulong hostFrequency, ulong guestFrequency)
    {
        if (string.Equals(setting, "0", StringComparison.Ordinal) || !hostHasBmi2 || hostFrequency == 0 || guestFrequency == 0)
        {
            return 0;
        }

        var multiplier = (((UInt128)guestFrequency << 32) + hostFrequency / 2) / hostFrequency;
        return multiplier == UInt128.Zero || multiplier > ulong.MaxValue ? 0 : (ulong)multiplier;
    }

    private static ulong ResolveGuestTscMultiplier(ulong hostFrequency)
    {
        var setting = Environment.GetEnvironmentVariable("SHARPEMU_GUEST_TSC");
        var multiplier = SelectGuestTscMultiplier(setting, _tscInstructions.Bmi2, hostFrequency, GuestTscFrequency);
        Console.Error.WriteLine(DescribeGuestTsc(setting, multiplier, HostTscIsRdtsc, hostFrequency, _tscInstructions.Evidence));
        return multiplier;
    }

    /// <summary>
    /// The line that says which counter rate titles get. A process with no RDTSC to read (the native GPU host: it is not
    /// an x86-64 process, so it runs no guest code) has no guest counter to scale, and says that instead of warning
    /// that titles get the wrong rate.
    /// </summary>
    internal static string DescribeGuestTsc(string? setting, ulong multiplier, bool hostTscIsRdtsc, ulong hostFrequency, string evidence)
    {
        if (!hostTscIsRdtsc)
        {
            return $"[LOADER][INFO] Guest TSC: not applicable here, this process has no RDTSC and runs no guest code; " +
                $"its own clock reads count at {hostFrequency} Hz.";
        }

        if (multiplier != 0)
        {
            return $"[LOADER][INFO] Guest TSC: {GuestTscFrequency} Hz from the host counter at {hostFrequency} Hz (BMI2: {evidence}).";
        }

        return string.Equals(setting, "0", StringComparison.Ordinal)
            ? $"[LOADER][INFO] Guest TSC off (SHARPEMU_GUEST_TSC=0): titles read the host counter at {hostFrequency} Hz."
            : $"[LOADER][WARN] Guest TSC unavailable (BMI2: {evidence}): titles read the host counter at {hostFrequency} Hz " +
              "and sceKernelGetTscFrequency reports that rate, not the console's (the SHARPEMU_GUEST_TSC=0 behaviour).";
    }

    private static bool RegisterClockHoldSource()
    {
        GuestClockHold.SetTscSource(ReadTscCounter);
        return true;
    }

    [SysAbiExport(
        Nid = "1j3S3n-tTW4",
        ExportName = "sceKernelGetTscFrequency",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetTscFrequency(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = _kernelTscFrequency;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "4J2sUJmuHZQ",
        ExportName = "sceKernelGetProcessTime",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetProcessTime(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = ReadProcessTimeMicroseconds();
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// <c>int pthread_getcpuclockid(pthread_t, clockid_t *)</c>, the one thread-CPU-time API the
    /// SDK headers (pthread.h) declare. The clock id of the calling thread is
    /// CLOCK_THREAD_CPUTIME_ID (14), which clock_gettime reads; another thread's CPU clock has
    /// no id the emulator's clock_gettime could serve, so that reports ENOTSUP.
    /// </summary>
    [SysAbiExport(
        Nid = "nnoxZUHK+SA",
        ExportName = "pthread_getcpuclockid",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PthreadGetCpuClockId(CpuContext ctx)
    {
        var thread = ctx[CpuRegister.Rdi];
        var clockIdAddress = ctx[CpuRegister.Rsi];
        if (clockIdAddress == 0)
        {
            return Threading.GuestErrno.EINVAL;
        }

        if (thread != KernelPthreadState.GetCurrentThreadHandle())
        {
            return Threading.GuestErrno.ENOTSUP;
        }

        return TryWriteInt32(ctx, clockIdAddress, KernelClocks.ThreadCputime)
            ? 0
            : Threading.GuestErrno.EFAULT;
    }

    // Microseconds straight from the elapsed guest stopwatch ticks, as the native process-time stub
    // computes them from the host counter (HostCounterTicksInNanoseconds).
    internal static ulong ReadProcessTimeMicroseconds()
    {
        var elapsedTicks = Math.Max(0, GuestClockHold.GuestStopwatchTicks() - _processStartCounter);
        return (ulong)((UInt128)(ulong)elapsedTicks * 1_000_000 / (ulong)Stopwatch.Frequency);
    }

    [SysAbiExport(
        Nid = "fgxnMeTNUtY",
        ExportName = "sceKernelGetProcessTimeCounter",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetProcessTimeCounter(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = ReadProcessTimeCounterForGuest();
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // The last value a guest read took ahead of the clock (ReadProcessTimeCounterForGuest); 0 before the first.
    private static long _processTimeCounterFloor;

    // The process time counts on the guest clock: it stands still while GuestClockHold holds it. It is never behind a
    // value the guest has read.
    internal static ulong ReadProcessTimeCounter() => Math.Max(
        ReadProcessTimeCounterAt(GuestClockHold.GuestStopwatchTicks()),
        unchecked((ulong)Volatile.Read(ref _processTimeCounterFloor)));

    // The same reading for a guest call. A console never returns one counter value twice: a title that divides by the
    // difference of two reads faults on it, and one that spins until the counter moves never leaves a held clock. So each
    // guest read in a hold takes the value after the last one, and reads after the hold go on from there until the clock
    // has passed it.
    private static ulong ReadProcessTimeCounterForGuest()
    {
        // Paused first: a hold that begins after it leaves this read the value the clock stops at, and the first read in
        // the hold takes the one after it.
        var paused = GuestClockHold.Paused;
        var counter = ReadProcessTimeCounterAt(GuestClockHold.GuestStopwatchTicks());
        var floor = Volatile.Read(ref _processTimeCounterFloor);
        if (!paused && counter > unchecked((ulong)floor))
        {
            return counter;
        }

        while (true)
        {
            var next = Math.Max(counter, unchecked((ulong)floor)) + 1;
            var seen = Interlocked.CompareExchange(ref _processTimeCounterFloor, unchecked((long)next), floor);
            if (seen == floor)
            {
                return next;
            }

            floor = seen;
        }
    }

    internal static ulong ReadProcessTimeCounterAt(long timestamp)
    {
        var elapsedTicks = Math.Max(0, timestamp - _processStartCounter);
        return unchecked((ulong)((UInt128)(ulong)elapsedTicks * ProcessTimeCounterFrequency / (ulong)Stopwatch.Frequency));
    }

    /// <summary>
    /// <c>sceKernelGetProcessTimeCounterFrequency</c>: the kernel's TSC frequency, as the console
    /// reports it (the process time counter is a TSC count from process start; upstream
    /// KernelGetProcessTimeCounterFrequency returns TscFrequency too). The counter is scaled to it, so
    /// counter / frequency stays real seconds and its rate agrees with sceKernelReadTsc. The fork's
    /// earlier fixed 1 GHz had no recorded reason; on hosts whose calibrated TSC is not 1 GHz a guest
    /// pacing on sceKernelReadTsc against this counter saw the two clocks disagree.
    /// </summary>
    internal static ulong ProcessTimeCounterFrequency => TscFrequency;

    /// <summary>
    /// True when the host Stopwatch ticks in nanoseconds, so the native sceKernelGetProcessTime stub
    /// can derive microseconds from the raw host counter as <see cref="ReadProcessTimeMicroseconds"/> does.
    /// </summary>
    public static bool HostCounterMatchesProcessTimeFrequency => _stopwatchTicksAreNanoseconds;

    [SysAbiExport(
        Nid = "BNowx2l588E",
        ExportName = "sceKernelGetProcessTimeCounterFrequency",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetProcessTimeCounterFrequency(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = ProcessTimeCounterFrequency;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "6xVpy0Fdq+I",
        ExportName = "_sigprocmask",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int Sigprocmask(CpuContext ctx)
    {
        _ = ctx;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "959qrazPIrg",
        ExportName = "sceKernelGetProcParam",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetProcParam(CpuContext ctx)
    {
        ulong address;
        lock (_stateGate)
        {
            address = _processProcParamAddress;
        }

        if (address == 0)
        {
            address = GetTlsScratchAddress(ctx, TlsProcParamOffset);
        }

        if (address != 0)
        {
            if (address == GetTlsScratchAddress(ctx, TlsProcParamOffset))
            {
                _ = ctx.Memory.TryWrite(address, new byte[0x80]);
            }
        }

        TraceProcParam(ctx, address);

        ctx[CpuRegister.Rax] = address;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // SceProcParam header: u64 size, u32 magic, u32 entry count, u64 SDK
    // version (0xMMmmppxx, e.g. 0x04000031 for SDK 4.00).
    private const ulong ProcParamSdkVersionOffset = 0x10;
    private const ulong ProcParamMinimumSizeWithSdkVersion = 0x18;

    /// <summary>
    /// The SDK version the title was built with, from its PT_SCE_PROCPARAM
    /// segment. False when the title has no proc param or it is too short.
    /// </summary>
    internal static bool TryGetProcessSdkVersion(CpuContext ctx, out uint sdkVersion)
    {
        sdkVersion = 0;
        ulong address;
        lock (_stateGate)
        {
            address = _processProcParamAddress;
        }

        if (address == 0 ||
            !ctx.TryReadUInt64(address, out var size) ||
            size < ProcParamMinimumSizeWithSdkVersion ||
            !ctx.TryReadUInt64(address + ProcParamSdkVersionOffset, out var version) ||
            version == 0)
        {
            return false;
        }

        sdkVersion = unchecked((uint)version);
        return true;
    }

    // The address of the size, a u32 (Superliminal keeps it 4-aligned with other data right behind it).
    private const ulong ProcParamMainThreadStackSizeOffset = 0x30;

    /// <summary>The stack size the title's process parameters ask for its main thread; false when they name none.</summary>
    internal static bool TryGetMainThreadStackSize(ICpuMemory memory, out uint stackSize)
    {
        stackSize = 0;
        ulong address;
        lock (_stateGate)
        {
            address = _processProcParamAddress;
        }

        Span<byte> value = stackalloc byte[sizeof(ulong)];
        if (address == 0 ||
            !memory.TryRead(address, value) ||
            BinaryPrimitives.ReadUInt64LittleEndian(value) < ProcParamMainThreadStackSizeOffset + sizeof(ulong) ||
            !memory.TryRead(address + ProcParamMainThreadStackSizeOffset, value))
        {
            return false;
        }

        var sizeAddress = BinaryPrimitives.ReadUInt64LittleEndian(value);
        if (sizeAddress == 0 || !memory.TryRead(sizeAddress, value[..sizeof(uint)]))
        {
            return false;
        }

        stackSize = BinaryPrimitives.ReadUInt32LittleEndian(value);
        return stackSize != 0;
    }

    public static void ConfigureProcessProcParamAddress(ulong procParamAddress)
    {
        lock (_stateGate)
        {
            _processProcParamAddress = procParamAddress;
        }
    }

    private static void TraceProcParam(CpuContext ctx, ulong address)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_PROC_PARAM"), "1", StringComparison.Ordinal))
        {
            return;
        }

        if (address == 0)
        {
            Console.Error.WriteLine("[LOADER][TRACE] proc_param: address=0");
            return;
        }

        const int dumpSize = 0x200;
        var buffer = GC.AllocateUninitializedArray<byte>(dumpSize);
        if (!ctx.Memory.TryRead(address, buffer))
        {
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param: address=0x{address:X16} unreadable");
            return;
        }

        Console.Error.WriteLine($"[LOADER][TRACE] proc_param: address=0x{address:X16} size=0x{dumpSize:X}");
        for (var offset = 0; offset < dumpSize; offset += 16)
        {
            var slice = buffer.AsSpan(offset, 16);
            var hex = Convert.ToHexString(slice);
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param[{offset:X3}]: {hex}");
        }

        TraceProcParamPointers(ctx, address, buffer);
    }

    private static void TraceProcParamPointers(CpuContext ctx, ulong baseAddress, ReadOnlySpan<byte> buffer)
    {
        if (!string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_PROC_PARAM_PTRS"), "1", StringComparison.Ordinal))
        {
            return;
        }

        if (buffer.Length < 0x50)
        {
            return;
        }

        for (var offset = 0x20; offset <= 0x48; offset += 8)
        {
            var ptr = BinaryPrimitives.ReadUInt64LittleEndian(buffer.Slice(offset, 8));
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr@{offset:X2}: 0x{ptr:X16}");
            if (ptr == 0)
            {
                continue;
            }

            TraceProcParamPointerTarget(ctx, ptr);
        }
    }

    private static void TraceProcParamPointerTarget(CpuContext ctx, ulong address)
    {
        const int maxAsciiBytes = 256;
        const int maxWideChars = 128;

        if (TryReadUtf8CString(ctx, address, maxAsciiBytes, out var asciiValue))
        {
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.target ascii@0x{address:X16}: \"{asciiValue}\"");
            return;
        }

        if (TryReadUtf16CString(ctx, address, maxWideChars, out var wideValue))
        {
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.target wide@0x{address:X16}: \"{wideValue}\"");
            return;
        }

        var preview = GC.AllocateUninitializedArray<byte>(64);
        if (ctx.Memory.TryRead(address, preview))
        {
            var hex = Convert.ToHexString(preview);
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.target hex@0x{address:X16}: {hex}");
            TraceProcParamEmbeddedPointers(ctx, address, preview);
        }
        else
        {
            Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.target unreadable@0x{address:X16}");
        }
    }

    private static bool TryReadUtf8CString(CpuContext ctx, ulong address, int maxBytes, out string value)
    {
        value = string.Empty;
        var buffer = GC.AllocateUninitializedArray<byte>(maxBytes);
        if (!ctx.Memory.TryRead(address, buffer))
        {
            return false;
        }

        var length = Array.IndexOf(buffer, (byte)0);
        if (length < 0)
        {
            length = maxBytes;
        }

        if (length == 0)
        {
            return false;
        }

        var text = Encoding.UTF8.GetString(buffer, 0, length);
        if (!IsMostlyPrintable(text))
        {
            return false;
        }

        value = text;
        return true;
    }

    private static bool TryReadUtf16CString(CpuContext ctx, ulong address, int maxChars, out string value)
    {
        value = string.Empty;
        var maxBytes = maxChars * 2;
        var buffer = GC.AllocateUninitializedArray<byte>(maxBytes);
        if (!ctx.Memory.TryRead(address, buffer))
        {
            return false;
        }

        var lengthBytes = -1;
        for (var i = 0; i + 1 < buffer.Length; i += 2)
        {
            if (buffer[i] == 0 && buffer[i + 1] == 0)
            {
                lengthBytes = i;
                break;
            }
        }

        if (lengthBytes <= 0)
        {
            return false;
        }

        var text = Encoding.Unicode.GetString(buffer, 0, lengthBytes);
        if (!IsMostlyPrintable(text))
        {
            return false;
        }

        value = text;
        return true;
    }

    private static bool IsMostlyPrintable(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        var printable = 0;
        for (var i = 0; i < text.Length; i++)
        {
            var ch = text[i];
            if (ch == '\0')
            {
                continue;
            }

            if (!char.IsControl(ch) || ch == '\r' || ch == '\n' || ch == '\t')
            {
                printable++;
            }
        }

        return printable >= Math.Max(4, text.Length * 3 / 4);
    }

    private static void TraceProcParamEmbeddedPointers(CpuContext ctx, ulong baseAddress, ReadOnlySpan<byte> data)
    {
        const int maxCandidates = 12;
        var found = 0;
        Span<byte> probe = stackalloc byte[2];

        for (var offset = 0; offset + 8 <= data.Length; offset += 8)
        {
            var candidate = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(offset, 8));
            if (candidate == 0)
            {
                continue;
            }

            if (!ctx.Memory.TryRead(candidate, probe))
            {
                continue;
            }

            if (TryReadUtf8CString(ctx, candidate, 256, out var ascii))
            {
                Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.embed@0x{baseAddress:X16}+0x{offset:X2} -> 0x{candidate:X16} ascii \"{ascii}\"");
                if (++found >= maxCandidates)
                {
                    return;
                }
                continue;
            }

            if (TryReadUtf16CString(ctx, candidate, 128, out var wide))
            {
                Console.Error.WriteLine($"[LOADER][TRACE] proc_param.ptr.embed@0x{baseAddress:X16}+0x{offset:X2} -> 0x{candidate:X16} wide \"{wide}\"");
                if (++found >= maxCandidates)
                {
                    return;
                }
            }
        }
    }

    [SysAbiExport(
        Nid = "9BcDykPmo1I",
        ExportName = "__error",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int ErrorAddress(CpuContext ctx)
    {
        var address = GetTlsScratchAddress(ctx, TlsErrnoOffset);
        ctx[CpuRegister.Rax] = address;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    internal static bool TrySetErrno(CpuContext ctx, int value)
    {
        var address = GetTlsScratchAddress(ctx, TlsErrnoOffset);
        return address != 0 && TryWriteInt32(ctx, address, value);
    }

    internal static bool TryGetErrno(CpuContext ctx, out int value)
    {
        value = 0;
        var address = GetTlsScratchAddress(ctx, TlsErrnoOffset);
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        if (address == 0 || !ctx.Memory.TryRead(address, bytes))
        {
            return false;
        }

        value = BinaryPrimitives.ReadInt32LittleEndian(bytes);
        return true;
    }

    [SysAbiExport(
        Nid = "bnZxYgAFeA0",
        ExportName = "sceKernelGetSanitizerNewReplaceExternal",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetSanitizerNewReplaceExternal(CpuContext ctx)
    {
        var address = GetTlsScratchAddress(ctx, TlsNewReplaceOffset);
        if (address != 0)
        {
            if (!ctx.Memory.TryWrite(address, new byte[NewReplaceSize]) ||
                !ctx.TryWriteUInt64(address, NewReplaceSize))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = address;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "py6L8jiVAN8",
        ExportName = "sceKernelGetSanitizerMallocReplaceExternal",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetSanitizerMallocReplaceExternal(CpuContext ctx)
    {
        var address = GetTlsScratchAddress(ctx, TlsMallocReplaceOffset);
        if (address != 0)
        {
            if (!ctx.Memory.TryWrite(address, new byte[MallocReplaceSize]) ||
                !ctx.TryWriteUInt64(address, MallocReplaceSize))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        ctx[CpuRegister.Rax] = address;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "jh+8XiK4LeE",
        ExportName = "sceKernelIsAddressSanitizerEnabled",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelIsAddressSanitizerEnabled(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "ca7v6Cxulzs",
        ExportName = "sceKernelSetGPO",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSetGpo(CpuContext ctx)
    {
        _gpoStateBits = unchecked((uint)ctx[CpuRegister.Rdi]);
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "4oXYe9Xmk0Q",
        ExportName = "sceKernelGetGPI",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetGpi(CpuContext ctx)
    {
        var bitMask = _gpoStateBits;
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_ALLOC_IMPORTS"), "1", StringComparison.Ordinal))
        {
            Console.Error.WriteLine(
                $"[LOADER][TRACE] get_gpi: mask=0x{bitMask:X8}");
        }
        ctx[CpuRegister.Rax] = bitMask;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "7oxv3PPCumo",
        ExportName = "sceKernelReserveVirtualRange",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelReserveVirtualRange(CpuContext ctx) =>
        KernelMemoryCompatExports.ReserveBackingRange(ctx, ctx[CpuRegister.Rdi], ctx[CpuRegister.Rsi],
            ctx[CpuRegister.Rdx], ctx[CpuRegister.Rcx]);

    [SysAbiExport(
        Nid = "BohYr-F7-is",
        ExportName = "sceKernelSetPrtAperture",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelSetPrtAperture(CpuContext ctx)
    {
        var rawId = ctx[CpuRegister.Rdi];
        var apertureBase = ctx[CpuRegister.Rsi];
        var apertureSize = ctx[CpuRegister.Rdx];
        var apertureId = unchecked((int)rawId);

        if (apertureId < 0 || apertureId >= _prtApertures.Length)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if ((apertureBase & 0xFFFUL) != 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (apertureBase < PrtAreaStartAddress)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (apertureSize > PrtAreaSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        // The area is the application area. It ends higher for a title whose reservation was placed
        // past the console's end (KernelMemoryCompatExports.ApplicationAreaEnd), and the aperture
        // such a title derives from its base lies up there too.
        if (apertureBase - PrtAreaStartAddress > KernelMemoryCompatExports.ApplicationAreaEnd - PrtAreaStartAddress - apertureSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        // The PRT area starts at the window, so an aperture can lie inside it; the tiles mapped into
        // it are relocated by the kernel, and the aperture moves with them.
        var residentBase = GuestVaHole.TranslateRange(apertureBase, apertureSize);
        lock (_prtApertureGate)
        {
            _prtApertures[apertureId] = (residentBase, apertureSize, apertureBase);
        }

        SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.NoteLazyRange(apertureId, residentBase, apertureSize);
        // The GPU process of the split has no kernel to ask (ContainsPrtRange): it is told instead.
        SharpEmu.HLE.GpuMemory.PartiallyResidentRanges.Publish(apertureId, residentBase, apertureSize, lazilyBacked: true);
        Console.Error.WriteLine(
            $"[LOADER][TRACE] set_prt_aperture: id={apertureId} base=0x{apertureBase:X16} size=0x{apertureSize:X16}" +
            (residentBase != apertureBase ? $" relocated=0x{residentBase:X16}" : string.Empty));
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_ALLOC_IMPORTS"), "1", StringComparison.Ordinal))
        {
            Console.Error.WriteLine(
                $"[LOADER][TRACE] set_prt_aperture raw: rdi=0x{rawId:X16} rsi=0x{apertureBase:X16} rdx=0x{apertureSize:X16} rcx=0x{ctx[CpuRegister.Rcx]:X16} r8=0x{ctx[CpuRegister.R8]:X16} r9=0x{ctx[CpuRegister.R9]:X16}");
        }
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    // sceKernelGetPrtAperture(id, *base, *size): the aperture SetPrtAperture stored, zero when unset.
    [SysAbiExport(
        Nid = "L0v2Go5jOuM",
        ExportName = "sceKernelGetPrtAperture",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetPrtAperture(CpuContext ctx)
    {
        var apertureId = unchecked((int)ctx[CpuRegister.Rdi]);
        var baseAddress = ctx[CpuRegister.Rsi];
        var sizeAddress = ctx[CpuRegister.Rdx];
        if (apertureId < 0 || apertureId >= _prtApertures.Length)
            return unchecked((int)0x80020016);
        if (baseAddress == 0 || sizeAddress == 0)
            return unchecked((int)0x8002000E);
        (ulong Base, ulong Size, ulong GuestBase) aperture;
        lock (_prtApertureGate)
            aperture = _prtApertures[apertureId];
        // The guest gets back the base it set; every address it derives from it is translated again.
        return ctx.TryWriteUInt64(baseAddress, aperture.GuestBase) && ctx.TryWriteUInt64(sizeAddress, aperture.Size)
            ? 0
            : unchecked((int)0x8002000E);
    }

    // Both take guest addresses as the guest or its GPU commands hold them: one inside the blocked
    // window is translated first, so it finds an aperture the kernel moved above the window.
    internal static bool OverlapsPrtAperture(ulong address, ulong size)
    {
        if (size == 0)
            return false;
        address = GuestVaHole.TranslateRange(address, size);
        var end = address > ulong.MaxValue - size ? ulong.MaxValue : address + size;
        lock (_prtApertureGate)
        {
            return _prtApertures.Any(aperture => aperture.Size != 0 &&
                aperture.Base < end && address < aperture.Base + aperture.Size);
        }
    }

    internal static bool ContainsPrtRange(ulong address, ulong size)
        => Ampr.AmprExports.ContainsAmmRange(address, size) || ContainsConfiguredPrtRange(address, size);

    internal static bool ContainsConfiguredPrtRange(ulong address, ulong size)
    {
        if (size == 0 || address > ulong.MaxValue - size)
            return false;
        address = GuestVaHole.TranslateRange(address, size);
        lock (_prtApertureGate)
        {
            return _prtApertures.Any(aperture => address >= aperture.Base &&
                size <= aperture.Size && address - aperture.Base <= aperture.Size - size);
        }
    }

    [SysAbiExport(
        Nid = "f7KBOafysXo",
        ExportName = "sceKernelGetModuleInfoFromAddr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleInfoFromAddr(CpuContext ctx)
    {
        var queriedAddress = ctx[CpuRegister.Rdi];
        var flags = unchecked((int)ctx[CpuRegister.Rsi]);
        var outInfoAddress = ctx[CpuRegister.Rdx];
        if (outInfoAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (flags is < 0 or >= 3)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.TryReadUInt64(outInfoAddress, out var callerSize))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (callerSize != ModuleInfoExSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!KernelModuleRegistry.TryGetModuleByAddress(queriedAddress, out var module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!TryWriteModuleInfoEx(ctx, outInfoAddress, module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "RpQJJVKTiFM",
        ExportName = "sceKernelGetModuleInfoForUnwind",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleInfoForUnwind(CpuContext ctx)
    {
        var queriedAddress = ctx[CpuRegister.Rdi];
        var flags = unchecked((int)ctx[CpuRegister.Rsi]);
        var outInfoAddress = ctx[CpuRegister.Rdx];
        if (outInfoAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (flags is < 0 or >= 3)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!ctx.TryReadUInt64(outInfoAddress, out var callerSize))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (callerSize < 0x130)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!KernelModuleRegistry.TryGetModuleByAddress(queriedAddress, out var module))
        {
            if (queriedAddress >= GuestExecutableAddressFloor &&
                queriedAddress < GuestExecutableAddressCeiling)
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
            }

            if (!TryWriteHostBoundaryModuleInfoForUnwind(ctx, outInfoAddress, queriedAddress))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }
        else if (!TryWriteModuleInfoForUnwind(ctx, outInfoAddress, module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "crb5j7mkk1c",
        ExportName = "_is_signal_return",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelIsSignalReturn(CpuContext ctx)
    {
        // SharpEmu calls guest exception handlers without a signal-return frame.
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "kUpgrXIrz7Q",
        ExportName = "sceKernelGetModuleInfo",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleInfo(CpuContext ctx)
    {
        return KernelGetModuleInfoByHandleCore(
            ctx,
            unchecked((int)ctx[CpuRegister.Rdi]),
            ctx[CpuRegister.Rsi]);
    }

    [SysAbiExport(
        Nid = "QgsKEUfkqMA",
        ExportName = "sceKernelGetModuleInfo2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleInfo2(CpuContext ctx)
    {
        return KernelGetModuleInfoByHandleCore(
            ctx,
            unchecked((int)ctx[CpuRegister.Rdi]),
            ctx[CpuRegister.Rsi]);
    }

    [SysAbiExport(
        Nid = "HZO7xOos4xc",
        ExportName = "sceKernelGetModuleInfoInternal",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleInfoInternal(CpuContext ctx)
    {
        return KernelGetModuleInfoExByHandleCore(
            ctx,
            unchecked((int)ctx[CpuRegister.Rdi]),
            ctx[CpuRegister.Rsi]);
    }

    [SysAbiExport(
        Nid = "IuxnUuXk6Bg",
        ExportName = "sceKernelGetModuleList",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleList(CpuContext ctx)
    {
        return KernelGetModuleListCore(
            ctx,
            handlesAddress: ctx[CpuRegister.Rdi],
            capacity: ctx[CpuRegister.Rsi],
            outCountAddress: ctx[CpuRegister.Rdx],
            includeSystemModules: true);
    }

    [SysAbiExport(
        Nid = "ZzzC3ZGVAkc",
        ExportName = "sceKernelGetModuleList2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelGetModuleList2(CpuContext ctx)
    {
        return KernelGetModuleListCore(
            ctx,
            handlesAddress: ctx[CpuRegister.Rdi],
            capacity: ctx[CpuRegister.Rsi],
            outCountAddress: ctx[CpuRegister.Rdx],
            includeSystemModules: false);
    }

    [SysAbiExport(
        Nid = "Fjc4-n1+y2g",
        ExportName = "__elf_phdr_match_addr",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int ElfPhdrMatchAddr(CpuContext ctx)
    {
        var moduleInfoAddress = ctx[CpuRegister.Rdi];
        _ = ctx[CpuRegister.Rsi]; // dtor virtual address
        if (moduleInfoAddress == 0)
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        ctx[CpuRegister.Rax] = 1;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "OMDRKKAZ8I4",
        ExportName = "sceKernelDebugRaiseException",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDebugRaiseException(CpuContext ctx)
    {
        return KernelDebugRaiseExceptionCore(ctx, "sceKernelDebugRaiseException");
    }

    [SysAbiExport(
        Nid = "zE-wXIZjLoM",
        ExportName = "sceKernelDebugRaiseExceptionOnReleaseMode",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDebugRaiseExceptionOnReleaseMode(CpuContext ctx)
    {
        return KernelDebugRaiseExceptionCore(ctx, "sceKernelDebugRaiseExceptionOnReleaseMode");
    }

    private static int KernelDebugRaiseExceptionCore(CpuContext ctx, string exportName)
    {
        var error = unchecked((uint)ctx[CpuRegister.Rdi]);
        var unknown = unchecked((long)ctx[CpuRegister.Rsi]);
        if (unknown != 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        // libkernel treats this as a fatal debug exception. Callers commonly place
        // UD2 immediately after the noreturn call, so returning normally turns the
        // guest's intended termination into a host illegal-instruction fault.
        KernelExports.EndTitleWithError(exportName, $"{exportName}(0x{error:X8})", error, -1);
        ctx[CpuRegister.Rax] = error;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "cfwBSQyr5Ys",
        ExportName = "sceKernelDebugWriteCppExceptionInfo",
        Target = Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDebugWriteCppExceptionInfo(CpuContext ctx)
    {
        _ = ctx;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "f7uOxY9mM1U",
        ExportName = "__stack_chk_guard",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int StackCheckGuard(CpuContext ctx)
    {
        var baseAddress = _stackChkGuardObjectAddress != 0
            ? unchecked((ulong)_stackChkGuardObjectAddress)
            : GetTlsScratchAddress(ctx, TlsStackChkGuardBaseOffset);
        if (baseAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (_stackChkGuardObjectAddress != 0)
        {
            try
            {
                Marshal.WriteInt64(_stackChkGuardObjectAddress, unchecked((long)_stackChkGuardValue));
                Marshal.WriteInt64(IntPtr.Add(_stackChkGuardObjectAddress, (int)sizeof(ulong)), unchecked((long)_stackChkGuardValue));
            }
            catch
            {
            }
        }

        if (ctx.FsBase != 0)
        {
            _ = ctx.TryWriteUInt64(ctx.FsBase + 0x28, _stackChkGuardValue);
            _ = ctx.TryWriteUInt64(ctx.FsBase + TlsStackChkGuardBaseOffset, _stackChkGuardValue);
            _ = ctx.TryWriteUInt64(ctx.FsBase + TlsStackChkGuardBaseOffset + StackChkGuardFieldOffset, _stackChkGuardValue);
        }

        ctx[CpuRegister.Rax] = baseAddress;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Ou3iL1abvng",
        ExportName = "__stack_chk_fail",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int StackCheckFail(CpuContext ctx)
    {
        var count = Interlocked.Increment(ref _stackChkFailCount);
        Console.Error.WriteLine(
            $"[LOADER][ERROR] __stack_chk_fail#{count}: rip=0x{ctx.Rip:X16} rdi=0x{ctx[CpuRegister.Rdi]:X16}");
        var result = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_CPU_TRAP;
        KernelExports.EndTitleWithError("__stack_chk_fail", "__stack_chk_fail (a function overwrote its stack frame)",
            unchecked((ulong)result), -1);
        ctx[CpuRegister.Rax] = unchecked((ulong)result);
        return result;
    }

    [SysAbiExport(
        Nid = "p5EcQeEeJAE",
        ExportName = "_sceKernelRtldSetApplicationHeapAPI",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelRtldSetApplicationHeapApi(CpuContext ctx)
    {
        lock (_stateGate)
        {
            _applicationHeapApiAddress = ctx[CpuRegister.Rdi];
        }

        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "QKd0qM58Qes",
        ExportName = "sceKernelStopUnloadModule",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelStopUnloadModule(CpuContext ctx)
    {
        var resultAddress = ctx[CpuRegister.R9];
        if (resultAddress != 0 && !TryWriteInt32(ctx, resultAddress, 0))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    /// <summary>
    /// sceKernelDlclose(handle): 0 for a handle the registry knows, ESRCH
    /// otherwise. Modules stay mapped: nothing is unloaded (deviations.md).
    /// The NID is not in the PS5 catalog; it is exported for titles built
    /// against older SDKs.
    /// </summary>
    [SysAbiExport(
        Nid = "cuC7gViUT4Q",
        ExportName = "sceKernelDlclose",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelDlclose(CpuContext ctx)
    {
        var handle = unchecked((int)ctx[CpuRegister.Rdi]);
        var result = KernelModuleRegistry.TryGetModuleByHandle(handle, out _)
            ? 0
            : OrbisErrno.ToSceKernelError(OrbisErrno.ESRCH);
        ctx[CpuRegister.Rax] = unchecked((ulong)(long)result);
        return result;
    }

    [SysAbiExport(
        Nid = "wzvqT4UqKX8",
        ExportName = "sceKernelLoadStartModule",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelLoadStartModule(CpuContext ctx)
    {
        var modulePathAddress = ctx[CpuRegister.Rdi];
        var argumentSize = ctx[CpuRegister.Rsi];
        var argumentAddress = ctx[CpuRegister.Rdx];
        var resultAddress = ctx[CpuRegister.R9];
        if (resultAddress != 0 && !TryWriteInt32(ctx, resultAddress, 0))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (!TryReadUtf8Z(ctx, modulePathAddress, 512, out var modulePath) ||
            string.IsNullOrWhiteSpace(modulePath))
        {
            return ReturnModuleLoadError(
                ctx,
                (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        int handle;
        var hasDirectory = modulePath.Contains('/') || modulePath.Contains('\\');
        var isApp0Path = modulePath.StartsWith("/app0/", StringComparison.OrdinalIgnoreCase) ||
            modulePath.StartsWith("app0/", StringComparison.OrdinalIgnoreCase);
        var loadResult = hasDirectory
            ? KernelModuleRegistry.LoadModule(modulePath)
            : default;
        if (loadResult.Succeeded)
        {
            handle = loadResult.Handle;
        }
        else if (!isApp0Path &&
            KernelModuleRegistry.TryFindByPathOrName(modulePath, out var moduleByPath))
        {
            handle = moduleByPath.Handle;
        }
        else
        {
            loadResult = hasDirectory
                ? loadResult
                : KernelModuleRegistry.LoadModule(modulePath);
            if (!loadResult.Succeeded)
            {
                return ReturnModuleLoadError(ctx, loadResult.Error);
            }

            handle = loadResult.Handle;
        }

        if (KernelModuleRegistry.TryBeginModuleStart(handle, out var moduleToStart))
        {
            var scheduler = GuestThreadExecution.Scheduler;
            string? startError = null;
            ulong startResult = 0;
            var started = scheduler is not null && scheduler.TryCallGuestFunction(
                ctx,
                moduleToStart.InitEntryPoint,
                argumentSize,
                argumentAddress,
                0,
                0,
                0,
                $"sceKernelLoadStartModule:{moduleToStart.Name}",
                out startResult,
                out startError);
            KernelModuleRegistry.CompleteModuleStart(handle, started);
            if (!started)
            {
                Console.Error.WriteLine(
                    $"[LOADER][ERROR] sceKernelLoadStartModule failed to start '{moduleToStart.Name}' " +
                    $"at 0x{moduleToStart.InitEntryPoint:X16}: {startError ?? "guest scheduler unavailable"}");
                return ReturnModuleLoadError(
                    ctx,
                    (int)OrbisGen2Result.ORBIS_GEN2_ERROR_CPU_TRAP);
            }

            if (resultAddress != 0 && !TryWriteInt32(ctx, resultAddress, unchecked((int)startResult)))
            {
                return ReturnModuleLoadError(
                    ctx,
                    (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            Console.Error.WriteLine(
                $"[LOADER][INFO] sceKernelLoadStartModule started '{moduleToStart.Name}' " +
                $"at 0x{moduleToStart.InitEntryPoint:X16}");
        }

        ctx[CpuRegister.Rax] = unchecked((uint)handle);
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int ReturnModuleLoadError(CpuContext ctx, int error)
    {
        ctx[CpuRegister.Rax] = unchecked((ulong)(long)error);
        return error;
    }

    [SysAbiExport(
        Nid = "g8cM39EUZ6o",
        ExportName = "sceSysmoduleLoadModule",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSysmodule")]
    public static int SysmoduleLoadModule(CpuContext ctx) =>
        SysmoduleResult(ctx, LoadSysmodule(unchecked((ushort)ctx[CpuRegister.Rdi])));

    /// <summary>
    /// One load of a system module: 0, or INVALID_VALUE for id 0. Ids are
    /// not otherwise validated: no id table is available here, so an unknown
    /// id loads as an HLE module (deviations.md).
    /// </summary>
    internal static int LoadSysmodule(uint moduleId)
    {
        if ((moduleId & 0x7FFFFFFF) == 0)
        {
            return SceSysmoduleErrorInvalidValue;
        }

        // A module already mapped from the title's sce_module keeps its real
        // handle (KernelModuleRegistry.MarkSysmoduleLoaded); otherwise the
        // HLE library stands in under a synthetic handle.
        _ = KernelModuleRegistry.MarkSysmoduleLoaded(unchecked((int)moduleId));
        lock (_stateGate)
        {
            _sysmoduleLoadCounts[moduleId] = _sysmoduleLoadCounts.GetValueOrDefault(moduleId) + 1;
        }

        return 0;
    }

    /// <summary>One unload: 0, INVALID_VALUE for id 0, UNLOADED when not loaded.</summary>
    internal static int UnloadSysmodule(uint moduleId)
    {
        if ((moduleId & 0x7FFFFFFF) == 0)
        {
            return SceSysmoduleErrorInvalidValue;
        }

        lock (_stateGate)
        {
            if (!_sysmoduleLoadCounts.TryGetValue(moduleId, out var count) || count < 1)
            {
                return SceSysmoduleErrorUnloaded;
            }

            if (count == 1)
            {
                _sysmoduleLoadCounts.Remove(moduleId);
                KernelModuleRegistry.MarkSysmoduleUnloaded(unchecked((int)moduleId));
            }
            else
            {
                _sysmoduleLoadCounts[moduleId] = count - 1;
            }
        }

        return 0;
    }

    /// <summary>0 when loaded, INVALID_VALUE for id 0, otherwise UNLOADED.</summary>
    internal static int QuerySysmodule(uint moduleId)
    {
        if ((moduleId & 0x7FFFFFFF) == 0)
        {
            return SceSysmoduleErrorInvalidValue;
        }

        lock (_stateGate)
        {
            return _sysmoduleLoadCounts.GetValueOrDefault(moduleId) > 0 ? 0 : SceSysmoduleErrorUnloaded;
        }
    }

    private static int SysmoduleResult(CpuContext ctx, int result)
    {
        ctx[CpuRegister.Rax] = unchecked((ulong)(long)result);
        return result;
    }

    [SysAbiExport(
        Nid = "nu4a0-arQis",
        ExportName = "sceKernelAioInitializeParam",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAioInitializeParam(CpuContext ctx)
    {
        var paramAddress = ctx[CpuRegister.Rdi];
        if (paramAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        Span<byte> zero = stackalloc byte[AioInitParamSize];
        zero.Clear();
        if (!ctx.Memory.TryWrite(paramAddress, zero))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "-o5uEDpN+oY",
        ExportName = "sceKernelConvertUtcToLocaltime",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelConvertUtcToLocaltime(CpuContext ctx)
    {
        var utcSeconds = unchecked((long)ctx[CpuRegister.Rdi]);
        var localTimeAddress = ctx[CpuRegister.Rsi];
        var timesecAddress = ctx[CpuRegister.Rdx];
        var dstSecondsAddress = ctx[CpuRegister.Rcx];

        var timezone = GetStandardTimezone();
        var localSeconds = ConvertUtcToLocaltimeSeconds(
            utcSeconds,
            timezone.MinutesWest,
            timezone.DstSeconds);
        var westSeconds = unchecked((uint)(-timezone.MinutesWest * 60));

        if (localTimeAddress != 0 &&
            !ctx.TryWriteUInt64(localTimeAddress, unchecked((ulong)localSeconds)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (timesecAddress != 0)
        {
            Span<byte> timesec = stackalloc byte[OrbisTimesecSize];
            BinaryPrimitives.WriteInt64LittleEndian(timesec, utcSeconds);
            BinaryPrimitives.WriteUInt32LittleEndian(timesec.Slice(sizeof(long), sizeof(uint)), westSeconds);
            BinaryPrimitives.WriteUInt32LittleEndian(
                timesec.Slice(sizeof(long) + sizeof(uint), sizeof(uint)),
                unchecked((uint)timezone.DstSeconds));
            if (!ctx.Memory.TryWrite(timesecAddress, timesec))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        if (dstSecondsAddress != 0 &&
            !ctx.TryWriteUInt64(dstSecondsAddress, unchecked((ulong)timezone.DstSeconds)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "0NTHN1NKONI",
        ExportName = "sceKernelConvertLocaltimeToUtc",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelConvertLocaltimeToUtc(CpuContext ctx)
    {
        var localSeconds = unchecked((long)ctx[CpuRegister.Rdi]);
        var utcTimeAddress = ctx[CpuRegister.Rdx];
        var timeResultAddress = ctx[CpuRegister.Rcx];
        var dstSecondsAddress = ctx[CpuRegister.R8];

        if (timeResultAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var timezone = GetStandardTimezone();
        var utcSeconds = ConvertLocaltimeToUtcSeconds(
            localSeconds,
            timezone.MinutesWest,
            timezone.DstSeconds);
        // Both conversion directions return seconds and UTC offsets in the same layout.
        Span<byte> timeResult = stackalloc byte[OrbisTimesecSize];
        BinaryPrimitives.WriteInt64LittleEndian(timeResult, utcSeconds);
        BinaryPrimitives.WriteInt32LittleEndian(timeResult.Slice(sizeof(long), sizeof(int)), -timezone.MinutesWest * 60);
        BinaryPrimitives.WriteInt32LittleEndian(
            timeResult.Slice(sizeof(long) + sizeof(int), sizeof(int)),
            timezone.DstSeconds);
        if (!ctx.Memory.TryWrite(timeResultAddress, timeResult))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (utcTimeAddress != 0 && !ctx.TryWriteUInt64(utcTimeAddress, unchecked((ulong)utcSeconds)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (dstSecondsAddress != 0 && !TryWriteInt32(ctx, dstSecondsAddress, timezone.DstSeconds))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    internal static long ConvertLocaltimeToUtcSeconds(long localSeconds, int minutesWest, int dstSeconds) =>
        unchecked(localSeconds + (long)minutesWest * 60 - dstSeconds);

    internal static long ConvertUtcToLocaltimeSeconds(long utcSeconds, int minutesWest, int dstSeconds) =>
        unchecked(utcSeconds - (long)minutesWest * 60 + dstSeconds);

    private static (int MinutesWest, int DstSeconds) GetStandardTimezone()
    {
        // Use the standard UTC offset; daylight-saving settings are not modeled.
        var timezone = TimeZoneInfo.Local;
        var baseOffset = timezone.BaseUtcOffset;
        return (unchecked((int)-baseOffset.TotalMinutes), 0);
    }

    [SysAbiExport(
        Nid = "vYU8P9Td2Zo",
        ExportName = "sceKernelAioInitializeImpl",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelAioInitializeImpl(CpuContext ctx)
    {
        var paramAddress = ctx[CpuRegister.Rdi];
        var size = unchecked((int)ctx[CpuRegister.Rsi]);
        if (paramAddress == 0 || size < AioInitParamSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "eR2bZFAAU0Q",
        ExportName = "sceSysmoduleUnloadModule",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSysmodule")]
    public static int SysmoduleUnloadModule(CpuContext ctx) =>
        SysmoduleResult(ctx, UnloadSysmodule(unchecked((ushort)ctx[CpuRegister.Rdi])));

    [SysAbiExport(
        Nid = "hHrGoGoNf+s",
        ExportName = "sceSysmoduleLoadModuleInternalWithArg",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSysmodule")]
    public static int SysmoduleLoadModuleInternalWithArg(CpuContext ctx)
    {
        // Internal ids are 32-bit (0x80000000 | id).
        var moduleId = unchecked((uint)ctx[CpuRegister.Rdi]);
        var resultAddress = ctx[CpuRegister.R8];
        var result = LoadSysmodule(moduleId);
        if (result != 0)
        {
            return SysmoduleResult(ctx, result);
        }

        if (resultAddress != 0 && !TryWriteInt32(ctx, resultAddress, 0))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "4fU5yvOkVG4",
        ExportName = "sceSysmoduleGetModuleInfoForUnwind",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSysmodule")]
    public static int SysmoduleGetModuleInfoForUnwind(CpuContext ctx) =>
        KernelGetModuleInfoForUnwind(ctx);

    [SysAbiExport(
        Nid = "fMP5NHUOaMk",
        ExportName = "sceSysmoduleIsLoaded",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSysmodule")]
    public static int SysmoduleIsLoaded(CpuContext ctx)
    {
        return SysmoduleResult(ctx, QuerySysmodule(unchecked((ushort)ctx[CpuRegister.Rdi])));
    }

    [SysAbiExport(
        Nid = "WslcK1FQcGI",
        ExportName = "sceKernelIsNeoMode",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelIsNeoMode(CpuContext ctx)
    {
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    [SysAbiExport(
        Nid = "Xjoosiw+XPI",
        ExportName = "sceKernelUuidCreate",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelUuidCreate(CpuContext ctx)
    {
        var uuidAddress = ctx[CpuRegister.Rdi];
        if (uuidAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        Span<byte> uuid = stackalloc byte[16];
        RandomNumberGenerator.Fill(uuid);
        if (!ctx.Memory.TryWrite(uuidAddress, uuid))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int KernelGetModuleInfoByHandleCore(CpuContext ctx, int handle, ulong outInfoAddress)
    {
        if (outInfoAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!KernelModuleRegistry.TryGetModuleByHandle(handle, out var module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!ctx.TryReadUInt64(outInfoAddress, out var callerSize))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (callerSize != ModuleInfoSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryWriteModuleInfo(ctx, outInfoAddress, module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int KernelGetModuleInfoExByHandleCore(CpuContext ctx, int handle, ulong outInfoAddress)
    {
        if (outInfoAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!KernelModuleRegistry.TryGetModuleByHandle(handle, out var module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_NOT_FOUND;
        }

        if (!ctx.TryReadUInt64(outInfoAddress, out var callerSize))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (callerSize != ModuleInfoExSize)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        if (!TryWriteModuleInfoEx(ctx, outInfoAddress, module))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int KernelGetModuleListCore(
        CpuContext ctx,
        ulong handlesAddress,
        ulong capacity,
        ulong outCountAddress,
        bool includeSystemModules)
    {
        if (outCountAddress == 0)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        var handles = KernelModuleRegistry.GetModuleHandles(includeSystemModules);
        if (!ctx.TryWriteUInt64(outCountAddress, unchecked((ulong)handles.Length)))
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
        }

        if (handlesAddress == 0 || capacity == 0 || handles.Length == 0)
        {
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var writableCount = (int)Math.Min(Math.Min(capacity, (ulong)int.MaxValue), (ulong)handles.Length);
        for (var i = 0; i < writableCount; i++)
        {
            if (!TryWriteInt32(ctx, handlesAddress + (ulong)(i * sizeof(int)), handles[i]))
            {
                return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
            }
        }

        if ((ulong)handles.Length > capacity)
        {
            return (int)OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT;
        }

        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static bool TryWriteModuleInfo(
        CpuContext ctx,
        ulong outInfoAddress,
        KernelModuleRegistry.ModuleEntry module)
    {
        var payload = new byte[ModuleInfoSize];
        BinaryPrimitives.WriteUInt64LittleEndian(payload, ModuleInfoSize);
        WriteModuleName(payload, module.Name);
        // segments[4] at 0x108, segment_count at 0x148; the 20-byte
        // fingerprint at 0x14C stays zero (not read from the SELF).
        WriteModuleSegments(payload, 0x108, 0x148, module);
        return ctx.Memory.TryWrite(outInfoAddress, payload);
    }

    private static bool TryWriteModuleInfoEx(
        CpuContext ctx,
        ulong outInfoAddress,
        KernelModuleRegistry.ModuleEntry module)
    {
        var payload = new byte[ModuleInfoExSize];
        BinaryPrimitives.WriteUInt64LittleEndian(payload, ModuleInfoExSize);
        WriteModuleName(payload, module.Name);
        BinaryPrimitives.WriteInt32LittleEndian(
            payload.AsSpan((int)ModuleInfoExHandleOffset),
            module.Handle);
        BinaryPrimitives.WriteUInt64LittleEndian(
            payload.AsSpan((int)ModuleInfoExInitProcOffset),
            module.EntryPoint);
        // eh_frame_hdr_addr 0x148, eh_frame_addr 0x150, eh_frame_hdr_size
        // 0x158 (unknown, 0), eh_frame_size 0x15C.
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x148), module.EhFrameHeaderAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x150), module.EhFrameAddress);
        BinaryPrimitives.WriteUInt32LittleEndian(
            payload.AsSpan(0x15C),
            (uint)Math.Min(module.EhFrameSize, uint.MaxValue));
        WriteModuleSegments(
            payload,
            (int)ModuleInfoExSegmentsOffset,
            (int)ModuleInfoExSegmentCountOffset,
            module);
        // ref_count: every module the registry reports is loaded once.
        BinaryPrimitives.WriteUInt32LittleEndian(payload.AsSpan(0x1A4), 1);
        return ctx.Memory.TryWrite(outInfoAddress, payload);
    }

    private static bool TryWriteModuleInfoForUnwind(
        CpuContext ctx,
        ulong outInfoAddress,
        KernelModuleRegistry.ModuleEntry module)
    {
        const int unwindInfoSize = 0x130;
        var payload = new byte[unwindInfoSize];
        BinaryPrimitives.WriteUInt64LittleEndian(payload, unwindInfoSize);
        WriteModuleName(payload, module.Name);
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x108), module.EhFrameHeaderAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x110), module.EhFrameAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x118), module.EhFrameSize);
        BinaryPrimitives.WriteUInt64LittleEndian(payload.AsSpan(0x120), module.BaseAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(
            payload.AsSpan(0x128),
            module.EndAddress - module.BaseAddress);
        return ctx.Memory.TryWrite(outInfoAddress, payload);
    }

    private static bool TryWriteHostBoundaryModuleInfoForUnwind(
        CpuContext ctx,
        ulong outInfoAddress,
        ulong queriedAddress)
    {
        var boundaryBase = queriedAddress & ~(HostUnwindBoundarySize - 1);
        var module = new KernelModuleRegistry.ModuleEntry(
            Handle: 0,
            Name: "SharpEmuHostBoundary",
            Path: string.Empty,
            BaseAddress: boundaryBase,
            EndAddress: boundaryBase + HostUnwindBoundarySize,
            EntryPoint: 0,
            InitEntryPoint: 0,
            EhFrameHeaderAddress: 0,
            EhFrameAddress: 0,
            EhFrameSize: 0,
            StartState: KernelModuleRegistry.ModuleStartState.Started,
            IsMain: false,
            IsSystemModule: false);
        return TryWriteModuleInfoForUnwind(ctx, outInfoAddress, module);
    }

    private static void WriteModuleName(Span<byte> payload, string moduleName)
    {
        if (string.IsNullOrWhiteSpace(moduleName))
        {
            return;
        }

        var encoded = Encoding.UTF8.GetBytes(moduleName);
        var payloadLength = Math.Min(encoded.Length, ModuleInfoNameMaxBytes - 1);
        if (payloadLength > 0)
        {
            encoded.AsSpan(0, payloadLength).CopyTo(
                payload.Slice((int)ModuleInfoNameOffset, payloadLength));
        }
    }

    // SceKernelModuleSegmentInfo[4]: { u64 address; u32 size; i32 prot; }.
    internal const int ModuleInfoMaxSegments = 4;

    private static void WriteModuleSegments(
        Span<byte> payload,
        int offset,
        int countOffset,
        KernelModuleRegistry.ModuleEntry module)
    {
        var segments = KernelModuleRegistry.GetModuleSegments(module.Handle);
        if (segments.Length == 0)
        {
            // No program headers known (synthetic or host modules): one
            // aggregate readable and executable range.
            segments =
            [
                new KernelModuleRegistry.ModuleSegment(module.BaseAddress, module.EndAddress - module.BaseAddress, 5),
            ];
        }

        var count = Math.Min(segments.Length, ModuleInfoMaxSegments);
        for (var i = 0; i < count; i++)
        {
            var slot = offset + i * ModuleInfoSegmentSize;
            Debug.Assert(slot >= 0 && slot + ModuleInfoSegmentSize <= payload.Length);
            BinaryPrimitives.WriteUInt64LittleEndian(payload.Slice(slot), segments[i].Address);
            BinaryPrimitives.WriteUInt32LittleEndian(
                payload.Slice(slot + sizeof(ulong)),
                (uint)Math.Min(segments[i].Size, uint.MaxValue));
            BinaryPrimitives.WriteInt32LittleEndian(payload.Slice(slot + 12), segments[i].Protection);
        }

        BinaryPrimitives.WriteUInt32LittleEndian(payload.Slice(countOffset), (uint)count);
    }

    private static bool TryReadUtf8Z(CpuContext ctx, ulong address, int maxLength, out string value)
    {
        value = string.Empty;
        if (address == 0 || maxLength <= 0)
        {
            return false;
        }

        var bytes = new List<byte>(Math.Min(maxLength, 64));
        Span<byte> one = stackalloc byte[1];
        for (var i = 0; i < maxLength; i++)
        {
            if (!ctx.Memory.TryRead(address + (ulong)i, one))
            {
                return false;
            }

            if (one[0] == 0)
            {
                value = Encoding.UTF8.GetString(bytes.ToArray());
                return true;
            }

            bytes.Add(one[0]);
        }

        value = Encoding.UTF8.GetString(bytes.ToArray());
        return true;
    }

    private static ulong GetTlsScratchAddress(CpuContext ctx, ulong offset)
    {
        if (ctx.FsBase == 0)
        {
            return 0;
        }

        return unchecked(ctx.FsBase + offset);
    }

    private static bool TryWriteInt32(CpuContext ctx, ulong address, int value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
        return ctx.Memory.TryWrite(address, bytes);
    }

    private static nint AllocateStackChkGuardObject()
    {
        try
        {
            var memory = Marshal.AllocHGlobal(sizeof(ulong) * 2);
            Marshal.WriteInt64(memory, unchecked((long)_stackChkGuardValue));
            Marshal.WriteInt64(IntPtr.Add(memory, sizeof(ulong)), unchecked((long)_stackChkGuardValue));
            return memory;
        }
        catch
        {
            return 0;
        }
    }

    private static ulong ResolveKernelTscFrequency()
    {
        var (frequencyHz, source) = SelectKernelTscFrequency(
            _rdtscReader is not null,
            Environment.GetEnvironmentVariable("SHARPEMU_TSC_FREQ_HZ"),
            TryCalibrateHostTscFrequency,
            TryResolveCpuidTscFrequency,
            Stopwatch.Frequency);
        TraceKernelTscFrequency(source, frequencyHz);
        return frequencyHz;
    }

    internal delegate bool TryGetFrequency(out ulong frequencyHz);

    // sceKernelReadTsc only returns the CPU's RDTSC when the host RDTSC reader is available
    // (currently 64-bit Windows); otherwise it falls back to the QPC-based Stopwatch. The
    // calibrated and CPUID frequencies both describe RDTSC, so reporting either while ReadTsc is
    // actually returning Stopwatch ticks makes sceKernelGetTscFrequency disagree with the counter,
    // and a guest computing elapsed = readTscDelta / frequency gets the wrong time on Linux and
    // macOS. Gate those on rdtscAvailable; otherwise report Stopwatch's own frequency so the pair
    // stays consistent.
    internal static (ulong FrequencyHz, string Source) SelectKernelTscFrequency(
        bool rdtscAvailable,
        string? overrideHzText,
        TryGetFrequency tryCalibrate,
        TryGetFrequency tryResolveCpuid,
        long stopwatchFrequency)
    {
        const ulong minSane = 1_000_000UL;

        if (!string.IsNullOrWhiteSpace(overrideHzText) &&
            ulong.TryParse(overrideHzText, out var overrideHz) &&
            overrideHz >= minSane)
        {
            return (overrideHz, "env");
        }

        if (rdtscAvailable)
        {
            if (tryCalibrate(out ulong calibratedHz) && calibratedHz >= minSane)
            {
                return (calibratedHz, "calibrated-rdtsc");
            }

            if (tryResolveCpuid(out ulong cpuidHz) && cpuidHz >= minSane)
            {
                return (cpuidHz, "cpuid");
            }
        }

        var hostQpc = stopwatchFrequency > 0
            ? unchecked((ulong)stopwatchFrequency)
            : DefaultKernelTscFrequency;
        return hostQpc >= minSane ? (hostQpc, "qpc") : (DefaultKernelTscFrequency, "default");
    }

    private static void TraceKernelTscFrequency(string source, ulong frequencyHz)
    {
        Console.Error.WriteLine($"[LOADER][INFO] Kernel TSC frequency: {frequencyHz} Hz ({source})");
    }

    private static bool TryResolveCpuidTscFrequency(out ulong frequencyHz)
    {
        frequencyHz = 0;
        if (!X86Base.IsSupported)
        {
            return false;
        }

        try
        {
            var leaf15 = X86Base.CpuId(unchecked((int)0x15), 0);
            uint denominator = unchecked((uint)leaf15.Eax);
            uint numerator = unchecked((uint)leaf15.Ebx);
            uint crystalHz = unchecked((uint)leaf15.Ecx);
            if (denominator != 0 && numerator != 0 && crystalHz != 0)
            {
                frequencyHz = ((ulong)crystalHz * numerator) / denominator;
                if (frequencyHz != 0)
                {
                    return true;
                }
            }

            var leaf16 = X86Base.CpuId(unchecked((int)0x16), 0);
            uint baseMHz = unchecked((uint)leaf16.Eax);
            if (baseMHz != 0)
            {
                frequencyHz = (ulong)baseMHz * 1_000_000UL;
                return true;
            }
        }
        catch
        {
        }

        return false;
    }

    private static bool TryCalibrateHostTscFrequency(out ulong frequencyHz)
    {
        frequencyHz = 0;
        if (!TryReadHostTsc(out _))
        {
            return false;
        }

        const int sampleCount = 3;
        Span<ulong> estimates = stackalloc ulong[sampleCount];
        int validSamples = 0;
        for (int i = 0; i < sampleCount; i++)
        {
            if (!TryCalibrateHostTscFrequencySample(out ulong estimate))
            {
                continue;
            }

            estimates[validSamples++] = estimate;
        }

        if (validSamples == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][WARN] The host TSC could not be calibrated: no counter read could be paired with the clock " +
                "within 20 microseconds in any sample. The frequency comes from the next source.");
            return false;
        }

        estimates[..validSamples].Sort();
        frequencyHz = estimates[validSamples / 2];
        return frequencyHz != 0;
    }

    private static bool TryCalibrateHostTscFrequencySample(out ulong frequencyHz) =>
        TryCalibrateCounterFrequencySample(
            TryReadHostTsc, Stopwatch.GetTimestamp, Stopwatch.Frequency, static () => Thread.SpinWait(256), out frequencyHz);

    /// <summary>
    /// One estimate of a counter's rate against a clock, over a twentieth of a second: both ends are a counter
    /// read with a clock read on each side of it (<see cref="TryReadCounterBracketed"/>).
    /// </summary>
    /// <remarks>
    /// A counter read paired with a single clock read is wrong by whatever passes between the two. The thread
    /// can be suspended there, for a garbage collection at the reader's return or because it was descheduled,
    /// and that time then goes into one delta and not the other. Read counter-then-clock at the start and
    /// clock-then-counter at the end, as this was, every such stall made the estimate too high: an x64 CI run
    /// under Rosetta 2 reported 1,027,148,613 Hz for a counter that ticks at 1 GHz, and the guest's clock was
    /// then 2.7% off for the life of the process.
    /// </remarks>
    internal static bool TryCalibrateCounterFrequencySample(
        TryGetFrequency readCounter, Func<long> readClock, long clockFrequency, Action spin, out ulong frequencyHz)
    {
        frequencyHz = 0;
        if (clockFrequency <= 0 || !TryReadCounterBracketed(readCounter, readClock, clockFrequency, out var startCounter, out var startClock))
        {
            return false;
        }

        var minimumClockDelta = Math.Max(clockFrequency / 20, 1);
        do
        {
            spin();
        }
        while (readClock() - startClock < minimumClockDelta);

        if (!TryReadCounterBracketed(readCounter, readClock, clockFrequency, out var endCounter, out var endClock))
        {
            return false;
        }

        var deltaCounter = endCounter - startCounter;
        var deltaClock = endClock - startClock;
        if (deltaCounter == 0 || deltaClock <= 0)
        {
            return false;
        }

        frequencyHz = (ulong)((UInt128)deltaCounter * (ulong)clockFrequency / (ulong)deltaClock);
        return frequencyHz != 0;
    }

    /// <summary>
    /// The counter with the clock at the same moment: the clock is read before and after the counter, and the
    /// reading is the middle of the two. A pair further apart than 20 microseconds had a stall inside it and is
    /// read again, up to eight times; if none is that close the sample is refused (false) instead of being
    /// used, since its error would be the stall.
    /// </summary>
    internal static bool TryReadCounterBracketed(
        TryGetFrequency readCounter, Func<long> readClock, long clockFrequency, out ulong counter, out long clock)
    {
        counter = 0;
        clock = 0;
        var widest = Math.Max(clockFrequency / 50_000, 1);
        for (var attempt = 0; attempt < 8; attempt++)
        {
            var before = readClock();
            if (!readCounter(out var value))
            {
                return false;
            }

            var after = readClock();
            if (after - before <= widest)
            {
                counter = value;
                clock = before + ((after - before) / 2);
                return true;
            }
        }

        return false;
    }

    internal static bool TryReadHostTsc(out ulong counter)
    {
        counter = 0;
        if (_rdtscReader is null)
        {
            return false;
        }

        try
        {
            counter = _rdtscReader();
            return counter != 0;
        }
        catch
        {
            counter = 0;
            return false;
        }
    }

    private static RdtscDelegate? CreateRdtscReader()
    {
        if (!Environment.Is64BitProcess ||
            RuntimeInformation.ProcessArchitecture != Architecture.X64)
        {
            return null;
        }

        try
        {
            nint stubAddress = VirtualAlloc(nint.Zero, (nuint)16, MemCommit | MemReserve, PageExecuteReadWrite);
            if (stubAddress == 0)
            {
                return null;
            }

            Span<byte> stub = stackalloc byte[]
            {
                0x0F, 0x31,
                0x48, 0xC1, 0xE2, 0x20,
                0x48, 0x09, 0xD0,
                0xC3,
            };

            Marshal.Copy(stub.ToArray(), 0, stubAddress, stub.Length);
            return Marshal.GetDelegateForFunctionPointer<RdtscDelegate>(stubAddress);
        }
        catch
        {
            return null;
        }
    }

    private static unsafe nint VirtualAlloc(nint lpAddress, nuint dwSize, uint flAllocationType, uint flProtect) =>
        (nint)HostMemory.Alloc((void*)lpAddress, dwSize, flAllocationType, flProtect);


    private static ulong AlignUp(ulong value, ulong alignment)
    {
        if (alignment <= 1)
        {
            return value;
        }

        var mask = alignment - 1;
        return (value + mask) & ~mask;
    }

    [SysAbiExport(
        Nid = "QvsZxomvUHs",
        ExportName = "sceKernelNanosleep",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int KernelNanosleep(CpuContext ctx) => NanosleepCore(ctx, posix: false);

    [SysAbiExport(
        Nid = "NhpspxdjEKU",
        ExportName = "_nanosleep",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixNanosleepUnderscore(CpuContext ctx) => NanosleepCore(ctx, posix: true);

    [SysAbiExport(
        Nid = "yS8U2TGCe1A",
        ExportName = "nanosleep",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixNanosleep(CpuContext ctx) => NanosleepCore(ctx, posix: true);

    private static int NanosleepCore(CpuContext ctx, bool posix)
    {
        const int eFault = 14;
        const int eInvalid = 22;
        var requestAddress = ctx[CpuRegister.Rdi];
        var remainAddress = ctx[CpuRegister.Rsi];

        if (requestAddress == 0)
        {
            return NanosleepFailure(ctx, posix, eInvalid, OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        Span<byte> timespecBuffer = stackalloc byte[16];
        if (!ctx.Memory.TryRead(requestAddress, timespecBuffer))
        {
            return NanosleepFailure(ctx, posix, eFault, OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        var tvSec = BinaryPrimitives.ReadInt64LittleEndian(timespecBuffer);
        var tvNsec = BinaryPrimitives.ReadInt64LittleEndian(timespecBuffer[sizeof(long)..]);
        if (tvSec < 0 || tvNsec < 0 || tvNsec >= 1_000_000_000L)
        {
            return NanosleepFailure(ctx, posix, eInvalid, OrbisGen2Result.ORBIS_GEN2_ERROR_INVALID_ARGUMENT);
        }

        if (tvSec == 0 && tvNsec == 0)
        {
            WriteRemainingTime(ctx, remainAddress, 0, 0);
            ctx[CpuRegister.Rax] = 0;
            return (int)OrbisGen2Result.ORBIS_GEN2_OK;
        }

        var traced = FrameTrace.Begin();
        var totalTicks = tvSec * TimeSpan.TicksPerSecond + Math.Max(tvNsec / 100L, 1L);
        var sleepStart = GuestClockHold.GuestStopwatchTicks();
        var sleepGeneration = GuestClockHold.Generation;
        // Same policy as usleep: a sub-millisecond sleep neither pumps the scheduler (its
        // gate) nor rounds to a millisecond; longer sleeps wait for an absolute deadline
        // (mach_wait_until on macOS) instead of Thread.Sleep's millisecond granularity.
        if (tvSec == 0 && tvNsec < 1_000_000L)
        {
            _ = ShortUsleep((ulong)((tvNsec + 999) / 1000));
        }
        else
        {
            GuestThreadExecution.Scheduler?.Pump(ctx, posix ? "nanosleep" : "sceKernelNanosleep");
            HostTiming.SleepUntil(SharpEmu.Libs.Threading.GuestTime.DeadlineFromRelativeNanoseconds(tvSec, tvNsec));
        }
        // As for usleep: the compile stall's hold, then the guest clock hold's (a sleep a clock hold overlaps lasts that much
        // guest time). A sleep too long to count in Stopwatch ticks gets the stall's hold alone.
        var requested = TimeSpan.FromTicks(totalTicks);
        var duration = SleepTicks((ulong)totalTicks, TimeSpan.TicksPerSecond, Stopwatch.Frequency);
        if (duration < long.MaxValue)
            GuestClockHold.FinishSleep(HostCompileStall.Shared, requested, sleepStart, sleepGeneration, duration);
        else
            HostCompileStall.Shared.HoldLongSleep(requested);
        FrameTrace.Wait(FrameTraceWait.GuestSleep, traced, (ulong)totalTicks / TimeSpan.TicksPerMicrosecond);

        WriteRemainingTime(ctx, remainAddress, 0, 0);
        ctx[CpuRegister.Rax] = 0;
        return (int)OrbisGen2Result.ORBIS_GEN2_OK;
    }

    private static int NanosleepFailure(
        CpuContext ctx,
        bool posix,
        int errnoValue,
        OrbisGen2Result sceResult)
    {
        if (posix)
        {
            TrySetErrno(ctx, errnoValue);
            ctx[CpuRegister.Rax] = unchecked((ulong)(-1L));
        }
        else
        {
            // sceKernelNanosleep reports the sce code, not the bare errno.
            _ = sceResult;
            return SharpEmu.Libs.Threading.GuestErrno.ReturnSce(ctx, errnoValue);
        }

        return (int)sceResult;
    }

    private static void WriteRemainingTime(CpuContext ctx, ulong remainAddress, long seconds, long nanoseconds)
    {
        if (remainAddress == 0)
        {
            return;
        }

        Span<byte> remainBuffer = stackalloc byte[16];
        BinaryPrimitives.WriteInt64LittleEndian(remainBuffer, seconds);
        BinaryPrimitives.WriteInt64LittleEndian(remainBuffer[sizeof(long)..], nanoseconds);
        ctx.Memory.TryWrite(remainAddress, remainBuffer);
    }

    [SysAbiExport(
        Nid = "QcteRwbsnV0",
        ExportName = "usleep",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int PosixUsleep(CpuContext ctx) => KernelUsleep(ctx);

    [SysAbiExport(
        Nid = "HoLVWNanBBc",
        ExportName = "getpid",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libKernel")]
    public static int GetProcessId(CpuContext ctx)
    {
        var processId = GuestProcessId;
        ctx[CpuRegister.Rax] = unchecked((uint)processId);
        return processId;
    }
}
