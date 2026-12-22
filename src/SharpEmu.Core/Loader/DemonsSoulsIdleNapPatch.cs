// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.Core.Memory;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Loader;

/// <summary>
/// Lets Demon's Souls' idle job workers sleep. The title runs 13 job workers that look for work
/// in pure guest spins (ChooseJobToRun re-polling parked jobs, and WaitForJobs' pause loop),
/// with no kernel call on the way, so on a host every idle worker stays runnable and the
/// critical render job gets a fraction of a core. The patch puts three trampolines into
/// WaitForJobs' deadlock report, which is dead once its CheckForDeadlock result is ignored:
/// RunJob's wrapper stamps the worker's slot at [S+0xF00+8w] with the TSC at job end,
/// ChooseJobToRun's wrapper and WaitForJobs' TSC read then nap through
/// <see cref="IdleNapExports"/> when the worker has gone longer than the idle threshold since
/// then. Every byte is verified against v01.004.000 before anything is written; a different
/// build is left untouched.
/// <para>Wake-on-ready (default where <see cref="JobWakeRuntime.IsSupported"/>): the idle
/// worker blocks in <see cref="JobWakeExports"/> instead of sleeping a fixed nap, with the nap
/// length as its timeout, and the paths that make jobs ready wake it. Workers find work only by
/// polling: a job becomes visible to worker w when count[g][w] is raised, by Submit
/// (app+0x86E210, at 0x86E593/0x86E61A, for every worker in the batch's mask [batch+0xDA0]) or
/// by CounterChanged (app+0x86DCB0, at 0x86DF19, which re-queues jobs whose dependency counter
/// it was told changed). Jobs still waiting on dependencies are polled by ChooseJobToRun, and
/// those dependencies are job counters whose updates go through CounterChanged too. So Submit's
/// last call (the batch release at 0x86E7BD) and every CounterChanged call site get a
/// trampoline that bumps the wake generation and wakes sleepers with queued work: up to one per
/// submitted job when a worker in the batch's mask sleeps (Submit), or one when a worker sleeps
/// re-polling jobs that wait on dependencies (CounterChanged). The waits read the generation
/// before they look for work, so a wake cannot fall between the look and the sleep; work made
/// ready some other way (a GPU label a predicate polls) waits for the timeout, as it waited
/// for the nap. The trampolines live in a small code block the loader
/// allocates within rel32 reach; the guest's own control flow and data are unchanged.
/// SHARPEMU_DS_JOB_WAKE=0 restores the timed nap byte for byte.</para>
/// </summary>
internal static class DemonsSoulsIdleNapPatch
{
    public const string EnvironmentVariable = "SHARPEMU_DS_IDLE_NAP";
    public const string IdleEnvironmentVariable = "SHARPEMU_DS_IDLE_NAP_IDLE_US";
    public const string NapEnvironmentVariable = "SHARPEMU_DS_IDLE_NAP_US";
    public const string WakeEnvironmentVariable = "SHARPEMU_DS_JOB_WAKE";
    public const string TitleId = "PPSA01342";

    // The chip shares one power budget between its cores and the GPU: twelve idle workers that spin 500 us after each job
    // and poll between 250 us naps kept about 1.5 cores busy and held every performance core at 3.5 GHz. With a 50 us
    // spin and 1 ms naps the cores run at 3.8 GHz and a frame in the tutorial tunnel is 3.2 ms shorter (measured in one
    // run; either change alone gains nothing, and naps past 1 ms gain nothing more).
    internal const uint DefaultIdleMicroseconds = 50;
    internal const uint DefaultNapMicroseconds = 1000;

    // Callees, as image offsets.
    private const ulong ReadTsc = 0x863A20;
    private const ulong WorkerIndex = 0x864CF0;
    private const ulong ChooseJobToRun = 0x86ECD0;
    private const ulong RunJob = 0x86F5C0;
    private const ulong CounterChanged = 0x86DCB0;
    private const ulong ReleaseBatch = 0x8718C0;

    // Sites: the worker loop's RunJob and ChooseJobToRun calls, WaitForJobs' TSC read, the
    // branch around the deadlock report, the report itself and its 10-byte flag-and-join tail.
    internal const ulong RunJobCall = 0x86E936;
    internal const ulong ChooseJobCall = 0x86E963;
    internal const ulong WaitTscCall = 0x86EB49;
    internal const ulong DeadlockBranch = 0x86EBE2;
    internal const ulong ReportBlock = 0x86EBE8;
    internal const ulong ReportTail = 0x86EC76;
    private const ulong AfterReport = 0x86EC80;

    // Wake-on-ready sites: Submit's batch release (its last call, after every job of the batch
    // is queued) and the four calls of CounterChanged (worker loop on job start, RunJob's two
    // completion counters, and the public counter add at 0x869177).
    internal const ulong SubmitReleaseCall = 0x86E7BD;
    internal static readonly ulong[] CounterChangedCalls = [0x869177, 0x86E997, 0x86F8E7, 0x86F906];

    // Bytes the wake trampolines rely on without patching them, verified with the sites.
    internal static readonly (ulong Offset, byte[] Bytes)[] WakeContext =
    [
        // Submit: mov r12, rdi (S); mov [rbp-0x98], rsi (the batch); mov rbx, [rbp-0x98];
        // mov rcx, [rbx+8]; mov r15, [rbx] (jobs begin..end); add r15, 0x158 (job stride);
        // mov edx, [rbx+0xDA0] (worker mask); its tail from the loop exit through the release
        // call (lea rdi, [r12+0xDB8] keeps S in r12 there).
        (0x86E224, Convert.FromHexString("4989FC")),
        (0x86E2B7, Convert.FromHexString("4889B568FFFFFF")),
        (0x86E2CE, Convert.FromHexString("488B9D68FFFFFF488B4B084C8B3B")),
        (0x86E373, Convert.FromHexString("4981C758010000")),
        (0x86E56E, Convert.FromHexString("8B93A00D0000")),
        (0x86E77E, Convert.FromHexString(
            "498B8424480E0000498DBC24B80D0000BEFFFFFFFF4829C3722548C1FB0648B887B56F58FB86B56F" +
            "418B8C245C0E0000BEFFFFFFFF480FAFC34839C80F42F0")),

        // WaitForJobs: r14 = WorkerIndex(); its scan of [S+0xFF8] groups at [S+0x1000] +
        // g*0x9220 + 0x91E0 + 4w and of the mailbox [S+0xF80+8w] (GuestJobQueues reads the
        // same); r12 = [S+0xF00+8w] before the TSC call.
        (0x86EA60, Convert.FromHexString("E88B62FFFF803B000F852E020000488B55A84989C6")),
        (0x86EAAE, Convert.FromHexString(
            "8B83F80F00004885C07522EB620F1F44000041B7014489F824010A030F85CC0100008B83F80F0000" +
            "4885C07442488B8B00100000488B55A04869C020920000488D8C11E091000031D2660F1F84000000" +
            "0000833C11007FBA4A83BCF3800F000000751F")),
        (0x86EB41, Convert.FromHexString("4E8BA4F3000F0000")),
    ];

    private static readonly byte[] OriginalReportBlock = Convert.FromHexString(
        "488B0549F8880241FFC48038000F84820000004183FC02727C803D8801890200756CC5F96F4590488D056BD5" +
        "8601BF05000000BE01000000488D151BD586014C8D4DB031C94531C04889042431C0C5FA7F45B0C745C0D102" +
        "0000E8D95E000084C0742BCD41EB");

    // je AfterReport: taken when CheckForDeadlock reports no deadlock.
    private static readonly byte[] OriginalDeadlockBranch = Convert.FromHexString("0F8498000000");

    private static readonly byte[] OriginalReportTail = Convert.FromHexString("C60513018902014489");

    /// <summary>The register WaitForJobs holds the worker's last-job TSC in at its TSC read.</summary>
    internal enum SlotRegister
    {
        R12,
        R15,
    }

    /// <summary>One build's nap sites: the callees, the worker loop's RunJob and ChooseJobToRun
    /// calls, WaitForJobs' TSC read, the branch around its deadlock report and the report's dead
    /// bytes, the scheduler offset of the per-worker last-job TSC slots and the register WaitForJobs
    /// keeps the slot in. <see cref="ReportTail"/> (v01.004 only) is the report's flag-and-join tail
    /// that ends RunJob's wrapper; without it the wrapper ends in the block. Wake-on-ready has
    /// sites for <see cref="HasWakeSites"/> builds only.</summary>
    internal sealed record NapBuild(
        string Name,
        ulong ReadTsc,
        ulong WorkerIndex,
        ulong ChooseJobToRun,
        ulong RunJob,
        ulong RunJobCall,
        ulong ChooseJobCall,
        ulong WaitTscCall,
        ulong DeadlockBranch,
        byte[] OriginalDeadlockBranch,
        ulong ReportBlock,
        byte[] OriginalReportBlock,
        ulong AfterReport,
        ulong? ReportTail,
        byte[]? OriginalReportTail,
        int SlotOffset,
        SlotRegister SlotRegister,
        bool HasWakeSites);

    internal static readonly NapBuild V01004 = new(
        "v01.004.000",
        ReadTsc,
        WorkerIndex,
        ChooseJobToRun,
        RunJob,
        RunJobCall,
        ChooseJobCall,
        WaitTscCall,
        DeadlockBranch,
        OriginalDeadlockBranch,
        ReportBlock,
        OriginalReportBlock,
        AfterReport,
        ReportTail,
        OriginalReportTail,
        SlotOffset: 0xF00,
        SlotRegister.R12,
        HasWakeSites: true);

    // v01.005.000: the scheduler moved by -0x4DA50 and was rebuilt. WaitForJobs (0x820FE0, named
    // by its CheckForDeadlock assert) reads the worker's slot [S+0xE10+8w] into r15 before its TSC
    // read (0x8210D1, ReadTsc 0x816D10 = rdtsc), then, once idle past twice the deadlock timeout,
    // takes the lock at [S+0xE88] and calls CheckForDeadlock (0x821FD0); "je 0x821202" (0x821170)
    // skips the report when there is none and 0x821202 releases the lock. The report is
    // 0x821176..0x8211EE (the live idle path resumes at 0x8211EE; its flag set at 0x8211FB has no
    // room for the wrapper's tail). The worker loop (0x820EC0) calls RunJob (0x821B90, which
    // stamps the slot with the TSC at job start) at 0x820F16 and ChooseJobToRun (0x821220) at
    // 0x820F3B; WorkerIndex is 0x817F40. The scheduler's queue layout moved too, so wake-on-ready
    // (which reads it) has no sites here.
    internal static readonly NapBuild V01005 = new(
        "v01.005.000",
        ReadTsc: 0x816D10,
        WorkerIndex: 0x817F40,
        ChooseJobToRun: 0x821220,
        RunJob: 0x821B90,
        RunJobCall: 0x820F16,
        ChooseJobCall: 0x820F3B,
        WaitTscCall: 0x8210D1,
        DeadlockBranch: 0x821170,
        OriginalDeadlockBranch: Convert.FromHexString("0F848C000000"),
        ReportBlock: 0x821176,
        OriginalReportBlock: Convert.FromHexString(
            "4183FC020F8282000000488B05A92B79028038007476803DA5347902007566488D05C5E6CF01BF05000000BE01000000" +
            "488D158AE3D5014C8D4DB831C94531C0488945B8488D05F1E6CF01488945C0488D05274CD501C745C8D10200004889" +
            "042431C0E872680000488B7DA8488B75B084C07411CD41EB14"),
        AfterReport: 0x821202,
        ReportTail: null,
        OriginalReportTail: null,
        SlotOffset: 0xE10,
        SlotRegister.R15,
        HasWakeSites: false);

    /// <summary>The known builds, in the order they are tried.</summary>
    internal static readonly NapBuild[] Builds = [V01004, V01005];

    internal static bool IsEnabled =>
        !string.Equals(Environment.GetEnvironmentVariable(EnvironmentVariable), "0", StringComparison.Ordinal);

    internal static bool IsWakeEnabled =>
        !string.Equals(Environment.GetEnvironmentVariable(WakeEnvironmentVariable), "0", StringComparison.Ordinal);

    /// <summary>Where the wake trampolines went and what they call; null in nap mode.</summary>
    internal sealed record WakeLayout(ulong ImageBase, ulong CodeAddress, ulong WaitStub, ulong WakeStub, ulong StateAddress);

    // Offsets of the wake trampolines inside their code block.
    internal readonly record struct WakeEntries(int ChooseJob, int WaitTsc, int SubmitRelease, int CounterChanged);

    /// <summary>Installs the nap when <paramref name="titleId"/> is Demon's Souls and the
    /// executable is the known build. <paramref name="addImportStub"/> maps an import stub for
    /// a NID and returns its guest address (0 on failure); <paramref name="allocateCode"/>
    /// returns a writable, executable block of the given size within rel32 reach of the image
    /// (0 on failure, or null for no wake-on-ready). Returns true when installed.</summary>
    public static bool Apply(
        IVirtualMemory memory,
        IReadOnlyList<ProgramHeader> programHeaders,
        ulong imageBase,
        string? titleId,
        Func<string, ulong> addImportStub,
        Func<ulong, ulong>? allocateCode = null)
    {
        ArgumentNullException.ThrowIfNull(memory);
        ArgumentNullException.ThrowIfNull(programHeaders);
        ArgumentNullException.ThrowIfNull(addImportStub);
        if (!IsEnabled || !string.Equals(titleId, TitleId, StringComparison.Ordinal))
        {
            return false;
        }

        var idleMicroseconds = ReadMicroseconds(IdleEnvironmentVariable, DefaultIdleMicroseconds);
        var napMicroseconds = ReadMicroseconds(NapEnvironmentVariable, DefaultNapMicroseconds);
        // The guest-visible rate: the stamps come from the title's own ReadTsc, a guest TSC read the rewrite scales.
        var thresholdTicks = ThresholdTicks(idleMicroseconds, KernelRuntimeCompatExports.TscFrequency);

        // Verify a whole build before the stub is mapped; the patcher verifies again before writing.
        NapBuild? build = null;
        var mismatches = new List<string>();
        foreach (var candidate in Builds)
        {
            var mismatch = BuildPatches(candidate, thresholdTicks, napMicroseconds, napStub: 0)
                .FirstOrDefault(patch => !Matches(memory, imageBase + patch.Offset, patch.Old!));
            if (mismatch.Old is null)
            {
                build = candidate;
                break;
            }

            mismatches.Add($"{candidate.Name} at 0x{mismatch.Offset:X}");
        }

        if (build is null)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] {titleId}: idle job-worker nap skipped, the executable is none of the known builds " +
                $"(expected bytes missing: {string.Join(", ", mismatches)}).");
            return false;
        }

        var napStub = addImportStub(IdleNapExports.Nid);
        if (napStub == 0)
        {
            Console.Error.WriteLine($"[LOADER][WARN] {titleId}: idle job-worker nap skipped, no import stub for it.");
            return false;
        }

        var wake = PrepareWake(build, memory, imageBase, titleId, thresholdTicks, napMicroseconds, addImportStub, allocateCode);
        GuestBytePatcher.Apply(memory, programHeaders, imageBase, BuildPatches(build, thresholdTicks, napMicroseconds, napStub, wake));
        Console.Error.WriteLine(wake is null
            ? $"[LOADER][INFO] {titleId}: idle job workers nap {napMicroseconds} us once idle for {idleMicroseconds} us " +
              $"(build {build.Name}; {thresholdTicks} TSC ticks; set {EnvironmentVariable}=0 to keep them spinning)."
            : $"[LOADER][INFO] {titleId}: idle job workers wait for ready jobs (timeout {napMicroseconds} us) once idle " +
              $"for {idleMicroseconds} us (build {build.Name}; {thresholdTicks} TSC ticks; trampolines at " +
              $"0x{wake.CodeAddress:X}; set {WakeEnvironmentVariable}=0 for the timed nap, {EnvironmentVariable}=0 to " +
              "keep them spinning).");
        return true;
    }

    // Verifies the wake sites, maps the wait and wake stubs and writes the trampolines; null
    // (nap mode) when switched off or anything is missing.
    private static WakeLayout? PrepareWake(
        NapBuild build,
        IVirtualMemory memory,
        ulong imageBase,
        string? titleId,
        long thresholdTicks,
        uint timeoutMicroseconds,
        Func<string, ulong> addImportStub,
        Func<ulong, ulong>? allocateCode)
    {
        if (!IsWakeEnabled || allocateCode is null)
        {
            return null;
        }

        if (!build.HasWakeSites)
        {
            Console.Error.WriteLine(
                $"[LOADER][WARN] {titleId}: job-worker wake-on-ready skipped (no sites for build {build.Name}); " +
                "idle workers nap instead.");
            return null;
        }

        string? skipped = null;
        foreach (var (offset, bytes) in WakeContext)
        {
            if (!Matches(memory, imageBase + offset, bytes))
            {
                skipped = $"the executable does not carry the expected bytes at 0x{offset:X}";
                break;
            }
        }

        foreach (var (offset, old) in WakeSites())
        {
            if (skipped is null && !Matches(memory, imageBase + offset, old))
            {
                skipped = $"the executable does not carry the expected bytes at 0x{offset:X}";
            }
        }

        if (skipped is null && !JobWakeRuntime.IsSupported)
        {
            skipped = "this host has no wait with an early wake (Darwin ulock)";
        }

        ulong stateAddress = 0;
        if (skipped is null && !JobWakeRuntime.TryInitialize(out stateAddress))
        {
            skipped = "its shared state could not be allocated";
        }

        WakeLayout? layout = null;
        if (skipped is null)
        {
            var waitStub = addImportStub(JobWakeExports.WaitNid);
            var wakeStub = waitStub == 0 ? 0 : addImportStub(JobWakeExports.WakeNid);
            var codeAddress = wakeStub == 0 ? 0 : allocateCode(WakeCodeBytes);
            if (codeAddress == 0)
            {
                skipped = "no import stubs or code block for it";
            }
            else
            {
                layout = new WakeLayout(imageBase, codeAddress, waitStub, wakeStub, stateAddress);
                byte[]? code;
                try
                {
                    // Also encodes every call between the block and the image.
                    _ = BuildPatches(build, thresholdTicks, timeoutMicroseconds, napStub: 0, layout);
                    code = BuildWakeCode(layout, thresholdTicks, timeoutMicroseconds, out _);
                }
                catch (OverflowException)
                {
                    code = null;
                }

                if (code is null)
                {
                    skipped = $"its code block at 0x{codeAddress:X} is out of rel32 reach of the image";
                    layout = null;
                }
                else if (!memory.TryWrite(codeAddress, code))
                {
                    skipped = $"its trampolines could not be written at 0x{codeAddress:X}";
                    layout = null;
                }
            }
        }

        if (skipped is not null)
        {
            Console.Error.WriteLine($"[LOADER][WARN] {titleId}: job-worker wake-on-ready skipped ({skipped}); idle workers nap instead.");
        }

        return layout;
    }

    private static bool Matches(IVirtualMemory memory, ulong address, byte[] expected)
    {
        var current = new byte[expected.Length];
        return memory.TryRead(address, current) && current.AsSpan().SequenceEqual(expected);
    }

    // The original calls the wake sites carry (the nap's own sites are in BuildPatches).
    private static IEnumerable<(ulong Offset, byte[] Old)> WakeSites()
    {
        yield return (SubmitReleaseCall, Call(SubmitReleaseCall, ReleaseBatch));
        foreach (var site in CounterChangedCalls)
        {
            yield return (site, Call(site, CounterChanged));
        }
    }

    internal static long ThresholdTicks(uint idleMicroseconds, ulong tscFrequency) =>
        (long)UInt128.Min((UInt128)idleMicroseconds * StableFrequency(tscFrequency) / 1_000_000, int.MaxValue);

    /// <summary>The frequency rounded to four significant digits. It is measured at startup and comes out
    /// a few parts per million different each run, and the threshold derived from it is written into the
    /// image's code, which the red-zone plan cache keys on: unrounded, no two boots share a plan.</summary>
    internal static ulong StableFrequency(ulong measured)
    {
        var step = 1UL;
        for (var value = measured; value >= 10_000; value /= 10)
        {
            step *= 10;
        }

        return (measured + step / 2) / step * step;
    }

    internal static List<GuestBytePatcher.Patch> BuildPatches(
        long thresholdTicks,
        uint napMicroseconds,
        ulong napStub,
        WakeLayout? wake = null) =>
        BuildPatches(V01004, thresholdTicks, napMicroseconds, napStub, wake);

    internal static List<GuestBytePatcher.Patch> BuildPatches(
        NapBuild build,
        long thresholdTicks,
        uint napMicroseconds,
        ulong napStub,
        WakeLayout? wake = null)
    {
        if (wake is not null && !build.HasWakeSites)
        {
            throw new ArgumentException($"build {build.Name} has no wake-on-ready sites", nameof(wake));
        }

        var r15 = build.SlotRegister == SlotRegister.R15;
        var code = new Assembler(build.ReportBlock);

        // T3: replaces WaitForJobs' TSC read; also called by T1 with the slot in the slot
        // register. Naps when now - slot reaches the threshold and returns the pre-nap TSC either way.
        var t3 = code.Here;
        code.Call(build.ReadTsc);
        code.Emit(0x50);                                    // push rax
        code.Emit(0x4C, 0x29, r15 ? (byte)0xF8 : (byte)0xE0); // sub rax, r12 / r15
        code.Emit(0x48, 0x3D).Int32((int)thresholdTicks);  // cmp rax, threshold
        code.Emit(0x7C, 0x11);                              // jl  (past the nap)
        code.Emit(0xBF).Int32((int)napMicroseconds);       // mov edi, nap
        code.Emit(0x48, 0xB8).Int64((long)napStub);        // mov rax, stub
        code.Emit(0xFF, 0xD0);                              // call rax
        code.Emit(0x58, 0xC3);                              // pop rax; ret

        // T1: wraps ChooseJobToRun(S, ...); on no job, loads the worker's slot and calls T3.
        var t1 = code.Here;
        code.Emit(0x53, 0x41, r15 ? (byte)0x57 : (byte)0x54); // push rbx; push r12 / r15
        code.Emit(0x48, 0x89, 0xFB);                        // mov rbx, rdi
        code.Emit(0x50);                                    // push rax (alignment)
        code.Call(build.ChooseJobToRun);
        code.Emit(0x84, 0xC0);                              // test al, al
        code.Emit(0x75, 0x14);                              // jnz (to the epilogue)
        code.Call(build.WorkerIndex);
        code.Emit(0x4C, 0x8B, r15 ? (byte)0xBC : (byte)0xA4, 0xC3).Int32(build.SlotOffset); // mov r12 / r15, [rbx+rax*8+slots]
        code.Call(t3);
        code.Emit(0x31, 0xC0);                              // xor eax, eax
        code.Emit(0x59, 0x41, r15 ? (byte)0x5F : (byte)0x5C, 0x5B, 0xC3); // pop rcx; pop r12 / r15; pop rbx; ret

        // T2: wraps RunJob(S, job); stamps the worker's slot with the TSC at job end. With a
        // report tail its last instructions live there.
        var t2 = code.Here;
        code.Emit(0x53);                                    // push rbx
        code.Emit(0x48, 0x89, 0xFB);                        // mov rbx, rdi
        code.Call(build.RunJob);
        code.Call(build.WorkerIndex);
        code.Emit(0x48, 0x8D, 0x1C, 0xC3);                  // lea rbx, [rbx+rax*8]
        code.Call(build.ReadTsc);
        var stamp = build.ReportTail is { } tailAt ? new Assembler(tailAt) : code;
        if (build.ReportTail is { } jumpTo)
        {
            code.Emit(0xEB).Rel8(jumpTo);                   // jmp tail
        }

        stamp.Emit(0x48, 0x89, 0x83).Int32(build.SlotOffset); // mov [rbx+slots], rax
        stamp.Emit(0x5B, 0xC3);                             // pop rbx; ret
        var block = code.ToArray();
        if (block.Length > build.OriginalReportBlock.Length)
        {
            throw new InvalidOperationException($"idle nap trampolines need {block.Length} bytes, the report has {build.OriginalReportBlock.Length}");
        }

        List<GuestBytePatcher.Patch> patches =
        [
            Site(build.DeadlockBranch, new Assembler(build.DeadlockBranch).Jmp(build.AfterReport).Emit(0x90).ToArray(), build.OriginalDeadlockBranch),
            Site(build.ReportBlock, block, build.OriginalReportBlock.AsSpan(0, block.Length).ToArray()),
        ];
        if (build.ReportTail is { } tail)
        {
            patches.Add(Site(tail, stamp.ToArray(), build.OriginalReportTail!));
        }

        if (wake is null)
        {
            patches.Add(Site(build.WaitTscCall, Call(build.WaitTscCall, t3), Call(build.WaitTscCall, build.ReadTsc)));
            patches.Add(Site(build.ChooseJobCall, Call(build.ChooseJobCall, t1), Call(build.ChooseJobCall, build.ChooseJobToRun)));
            patches.Add(Site(build.RunJobCall, Call(build.RunJobCall, t2), Call(build.RunJobCall, build.RunJob)));
            return patches;
        }

        // Wake mode keeps the report block (RunJob's stamp still runs there; the nap's T1 and
        // T3 are left unreferenced) and points the two idle sites at the wait trampolines.
        _ = BuildWakeCode(wake, thresholdTicks, napMicroseconds, out var entries);
        var wakeBlock = wake.CodeAddress;
        patches.Add(Site(WaitTscCall, FarCall(wake, WaitTscCall, wakeBlock + (ulong)entries.WaitTsc), Call(WaitTscCall, ReadTsc)));
        patches.Add(Site(ChooseJobCall, FarCall(wake, ChooseJobCall, wakeBlock + (ulong)entries.ChooseJob), Call(ChooseJobCall, ChooseJobToRun)));
        patches.Add(Site(RunJobCall, Call(RunJobCall, t2), Call(RunJobCall, RunJob)));
        foreach (var (offset, old) in WakeSites())
        {
            var entry = offset == SubmitReleaseCall ? entries.SubmitRelease : entries.CounterChanged;
            patches.Add(Site(offset, FarCall(wake, offset, wakeBlock + (ulong)entry), old));
        }

        return patches;
    }

    internal const ulong WakeCodeBytes = 0x1000;

    /// <summary>
    /// The wake trampolines, assembled at <see cref="WakeLayout.CodeAddress"/> (absolute
    /// addresses throughout). Each keeps the System V ABI of the call it replaces.
    /// </summary>
    internal static byte[] BuildWakeCode(WakeLayout wake, long thresholdTicks, uint timeoutMicroseconds, out WakeEntries entries)
    {
        var image = wake.ImageBase;
        var code = new Assembler(wake.CodeAddress);

        // ChooseJobToRun(S, &job) wrapper: reads the generation before the poll; on no job,
        // and once idle past the threshold since the worker's last job ended, waits.
        var chooseJob = code.Here;
        code.Emit(0x53, 0x41, 0x54, 0x41, 0x55);            // push rbx; push r12; push r13
        code.Emit(0x48, 0x89, 0xFB);                        // mov rbx, rdi
        code.Emit(0x48, 0xB8).Int64((long)wake.StateAddress); // mov rax, state
        code.Emit(0x4C, 0x8B, 0x28);                        // mov r13, [rax] (generation)
        code.Call(image + ChooseJobToRun);
        code.Emit(0x84, 0xC0);                              // test al, al
        var toOut = code.Jcc8(0x75);                        // jnz out
        code.Call(image + WorkerIndex);
        code.Emit(0x49, 0x89, 0xC4);                        // mov r12, rax (worker)
        code.Call(image + ReadTsc);
        code.Emit(0x4A, 0x2B, 0x84, 0xE3).Int32(0xF00);    // sub rax, [rbx+r12*8+0xF00]
        code.Emit(0x48, 0x3D).Int32((int)thresholdTicks);  // cmp rax, threshold
        var toNoJob = code.Jcc8(0x7C);                      // jl no_job
        code.Emit(0x48, 0x89, 0xDF);                        // mov rdi, rbx
        code.Emit(0x44, 0x89, 0xE6);                        // mov esi, r12d
        code.Emit(0x4C, 0x89, 0xEA);                        // mov rdx, r13
        code.Emit(0xB9).Int32((int)timeoutMicroseconds);   // mov ecx, timeout
        code.Emit(0x45, 0x31, 0xC0);                        // xor r8d, r8d (no queue check)
        code.Emit(0x48, 0xB8).Int64((long)wake.WaitStub);  // mov rax, wait
        code.Emit(0xFF, 0xD0);                              // call rax
        code.Bind(toNoJob);
        code.Emit(0x31, 0xC0);                              // no_job: xor eax, eax
        code.Bind(toOut);
        code.Emit(0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3);      // out: pop r13; pop r12; pop rbx; ret

        // WaitForJobs' TSC read (rbx = S, r12 = the worker's last-job TSC, r14 = worker):
        // returns the TSC; once idle past the threshold, first waits, re-checking the queues
        // after it is published as asleep (its scan ran before the generation was read).
        var waitTsc = code.Align(16).Here;
        code.Call(image + ReadTsc);
        code.Emit(0x50);                                    // push rax
        code.Emit(0x4C, 0x29, 0xE0);                        // sub rax, r12
        code.Emit(0x48, 0x3D).Int32((int)thresholdTicks);  // cmp rax, threshold
        var toBusy = code.Jcc8(0x7C);                       // jl busy
        code.Emit(0x48, 0xB8).Int64((long)wake.StateAddress); // mov rax, state
        code.Emit(0x48, 0x8B, 0x10);                        // mov rdx, [rax] (generation)
        code.Emit(0x48, 0x89, 0xDF);                        // mov rdi, rbx
        code.Emit(0x44, 0x89, 0xF6);                        // mov esi, r14d
        code.Emit(0xB9).Int32((int)timeoutMicroseconds);   // mov ecx, timeout
        code.Emit(0x41, 0xB8).Int32(1);                    // mov r8d, 1 (check the queues)
        code.Emit(0x48, 0xB8).Int64((long)wake.WaitStub);  // mov rax, wait
        code.Emit(0xFF, 0xD0);                              // call rax
        code.Bind(toBusy);
        code.Emit(0x58, 0xC3);                              // busy: pop rax; ret

        // Submit's ReleaseBatch(S+0xDB8, index) call (rbp = Submit's frame, r12 = S): bumps
        // the generation and, when a worker in the batch's mask sleeps, wakes one per job.
        var submitRelease = code.Align(16).Here;
        code.Emit(0x57, 0x56, 0x50);                        // push rdi; push rsi; push rax
        code.Emit(0x48, 0x8B, 0x8D).Int32(-0x98);          // mov rcx, [rbp-0x98] (batch)
        code.Emit(0x8B, 0xB1).Int32(0xDA0);                // mov esi, [rcx+0xDA0] (mask)
        code.Emit(0x48, 0x8B, 0x41, 0x08);                  // mov rax, [rcx+8] (jobs end)
        code.Emit(0x48, 0x2B, 0x01);                        // sub rax, [rcx] (jobs begin)
        code.Emit(0x48, 0xB9).Int64((long)wake.StateAddress); // mov rcx, state
        code.Emit(0xF0, 0x48, 0xFF, 0x01);                  // lock inc qword [rcx]
        code.Emit(0x48, 0x85, 0x71, 0x08);                  // test [rcx+8], rsi
        var toRelease = code.Jcc8(0x74);                    // jz release
        code.Emit(0x31, 0xD2);                              // xor edx, edx
        code.Emit(0xB9).Int32(0x158);                      // mov ecx, job stride
        code.Emit(0x48, 0xF7, 0xF1);                        // div rcx
        code.Emit(0x48, 0x89, 0xC2);                        // mov rdx, rax (jobs)
        code.Emit(0x4C, 0x89, 0xE7);                        // mov rdi, r12
        code.Emit(0x48, 0xB8).Int64((long)wake.WakeStub);  // mov rax, wake
        code.Emit(0xFF, 0xD0);                              // call rax
        code.Bind(toRelease);
        code.Emit(0x58, 0x5E, 0x5F);                        // release: pop rax; pop rsi; pop rdi
        code.Jmp(image + ReleaseBatch);

        // CounterChanged(S, counter, value) wrapper: after it re-queued what the change
        // unblocked, bumps the generation and, when a worker sleeps re-polling jobs that wait
        // on dependencies, wakes one sleeper with queued work. (A change with only queue-empty
        // sleepers skips the call: the worker that made it polls next itself, and a second
        // ready job waits for a timeout as it waited for the nap.)
        var counterChanged = code.Align(16).Here;
        code.Emit(0x57);                                    // push rdi
        code.Call(image + CounterChanged);
        code.Emit(0x5F);                                    // pop rdi
        code.Emit(0x48, 0xB8).Int64((long)wake.StateAddress); // mov rax, state
        code.Emit(0xF0, 0x48, 0xFF, 0x00);                  // lock inc qword [rax]
        code.Emit(0x48, 0x83, 0x78, 0x10, 0x00);            // cmp qword [rax+16], 0 (pollers)
        code.Emit(0x75, 0x01, 0xC3);                        // jnz wake; ret
        code.Emit(0x48, 0x83, 0xEC, 0x08);                  // wake: sub rsp, 8
        code.Emit(0x48, 0xC7, 0xC6).Int32(-1);             // mov rsi, -1 (any worker)
        code.Emit(0xBA).Int32(1);                          // mov edx, 1
        code.Emit(0x48, 0xB8).Int64((long)wake.WakeStub);  // mov rax, wake
        code.Emit(0xFF, 0xD0);                              // call rax
        code.Emit(0x48, 0x83, 0xC4, 0x08, 0xC3);            // add rsp, 8; ret

        var bytes = code.ToArray();
        if ((ulong)bytes.Length > WakeCodeBytes)
        {
            throw new InvalidOperationException($"wake trampolines need {bytes.Length} bytes, the block has {WakeCodeBytes}");
        }

        var origin = wake.CodeAddress;
        entries = new WakeEntries(
            (int)(chooseJob - origin), (int)(waitTsc - origin), (int)(submitRelease - origin), (int)(counterChanged - origin));
        return bytes;
    }

    // A call from image offset `at` to an absolute address, encoded for the loaded image.
    private static byte[] FarCall(WakeLayout wake, ulong at, ulong target) =>
        new Assembler(wake.ImageBase + at).Call(target).ToArray();

    private static GuestBytePatcher.Patch Site(ulong offset, byte[] replacement, byte[] old) =>
        new(
            offset,
            replacement,
            old,
            $"{TitleId} idle nap 0x{offset:X}={Convert.ToHexString(replacement).ToLowerInvariant()}?{Convert.ToHexString(old).ToLowerInvariant()}");

    private static byte[] Call(ulong at, ulong target) => new Assembler(at).Call(target).ToArray();

    private static uint ReadMicroseconds(string variable, uint fallback) =>
        uint.TryParse(Environment.GetEnvironmentVariable(variable), out var value) && value is > 0 and <= 100_000
            ? value
            : fallback;

    private sealed class Assembler(ulong origin)
    {
        private readonly List<byte> _bytes = [];

        public ulong Here => origin + (ulong)_bytes.Count;

        public Assembler Emit(params byte[] bytes)
        {
            _bytes.AddRange(bytes);
            return this;
        }

        public Assembler Int32(int value)
        {
            Span<byte> bytes = stackalloc byte[4];
            BinaryPrimitives.WriteInt32LittleEndian(bytes, value);
            _bytes.AddRange(bytes);
            return this;
        }

        public Assembler Int64(long value)
        {
            Span<byte> bytes = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(bytes, value);
            _bytes.AddRange(bytes);
            return this;
        }

        public Assembler Call(ulong target) => Emit(0xE8).Rel32(target);

        public Assembler Jmp(ulong target) => Emit(0xE9).Rel32(target);

        public Assembler Rel32(ulong target) => Int32(checked((int)((long)target - (long)(Here + 4))));

        public Assembler Rel8(ulong target) => Emit(unchecked((byte)checked((sbyte)((long)target - (long)(Here + 1)))));

        // A short conditional jump forward whose target Bind fills in; returns its rel8 index.
        public int Jcc8(byte opcode)
        {
            Emit(opcode, 0);
            return _bytes.Count - 1;
        }

        public void Bind(int rel8) =>
            _bytes[rel8] = unchecked((byte)checked((sbyte)(_bytes.Count - (rel8 + 1))));

        public Assembler Align(int alignment)
        {
            while ((Here & (ulong)(alignment - 1)) != 0)
            {
                _bytes.Add(0xCC);
            }

            return this;
        }

        public byte[] ToArray() => [.. _bytes];
    }
}
