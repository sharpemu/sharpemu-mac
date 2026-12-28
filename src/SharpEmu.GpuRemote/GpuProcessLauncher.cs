// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Runtime.InteropServices;

namespace SharpEmu.GpuRemote;

/// <summary>
/// Starts the GPU host with <c>posix_spawn</c>, natively arm64 even from the x86-64 emulator.
/// </summary>
/// <remarks>
/// <para>Why not <see cref="System.Diagnostics.Process"/>: it cannot state an architecture
/// preference, and it would keep the child in its own SIGCHLD bookkeeping while
/// <see cref="ProcessExitWatch"/> reaps it.</para>
///
/// <para>Architecture: a process translated by Rosetta that spawns a universal binary gets the
/// x86-64 slice by default. <c>posix_spawnattr_setarchpref_np</c> (macOS 11) asks for arm64
/// first. The GPU host's apphost is a thin arm64 Mach-O, which runs natively whatever the
/// preference, so this only matters if it is ever built universal; the host reports
/// <c>sysctl.proc_translated</c> in its handshake and <see cref="GpuProcessHost"/> rejects a
/// translated one.</para>
///
/// <para>Hygiene: <c>POSIX_SPAWN_CLOEXEC_DEFAULT</c> closes every descriptor except stdin,
/// stdout and stderr (the guest-memory backing descriptors of the emulator must not leak into
/// the child), every signal this process handles starts at its default disposition while an
/// ignored one stays ignored, the child gets the calling thread's signal mask (as a
/// Process.Start child does; HostChildProcess.SpawnUnmanaged), and the child
/// stays in this process group so the GUI's Stop, which signals the group, takes it down too.
/// The environment is passed through, plus a gen0 budget for the host's GC (EnvironmentBlock).</para>
/// </remarks>
internal static unsafe class GpuProcessLauncher
{
    public static int Spawn(string executable, IReadOnlyList<string> arguments)
    {
        try
        {
            return HostChildProcess.SpawnUnmanaged(
                new HostChildProcessStartInfo(executable, arguments) { OwnProcessGroup = false, PreferArm64 = true },
                EnvironmentBlock());
        }
        catch (System.ComponentModel.Win32Exception exception)
        {
            throw new IOException(exception.Message, exception);
        }
    }

    // The GPU host allocates some 140-450 MB a second (Ghost of Tsushima's world), so with the
    // runtime's default gen0 budget it collected gen0 ~20 times a second and its threads stood in
    // GC pauses ~9% of the time; a 64 MB budget measured 4-6% and +5% frame rate. 256 MB was slower
    // (each collection scans more). A gen0 size the user set (DOTNET_GCgen0size, 0 = the runtime's
    // own) is kept. The runtimeconfig knob System.GC.Gen0Size is not read by the GC.
    private const string Gen0SizeVariable = "DOTNET_GCgen0size";
    private const string HostGen0Size = "0x4000000";

    // gen0size is the minimum budget; the runtime grows it from there, and a larger budget makes each collection
    // pause longer. Upstream caps it at the same 64 MB for its game processes (7a25bbea34, GcFootprint), which this
    // host does not go through. The runtime reads the cap as GCGen0MaxBudget, case-sensitively on macOS: the
    // GCgen0MaxBudget spelling used before was ignored, and the host's budget grew to 130-145 MB a heap in Demon's
    // Souls. Applied, the host collects ~2.4x as often for the same total pause (7.8 vs 7.3 ms/s), its worst pause
    // falls from 50 to 21 ms (gen1 median 35 -> 15 ms) and its GC commits ~410 MB less (runs gca-ctl, gca-cap).
    // A cap the user set (either spelling; 0 = none, the runtime's 200 MB) is kept.
    private const string Gen0MaxBudgetVariable = "DOTNET_GCGen0MaxBudget";
    internal const string LegacyGen0MaxBudgetVariable = "DOTNET_GCgen0MaxBudget";
    private const string HostGen0MaxBudget = "0x4000000";

    // The gen1 budget is capped at the same 64 MB a heap. The runtime's own cap for a server heap is half a segment, 512 MB
    // with more than 8 cores, and on macOS, where the GC has no regions, each heap keeps its gen0 and gen1 budgets committed
    // behind its last object: a compaction that closed 1.1 GB of holes gave 0.2 GB back without the cap and 0.8 to 0.9 GB
    // with it, for as many gen1 collections (bench with the plans of 2,580 programs). A cap the user set (0 = the runtime's
    // own) is kept.
    private const string Gen1MaxBudgetVariable = "DOTNET_GCGen1MaxBudget";
    private const string HostGen1MaxBudget = "0x4000000";

    // Server GC for the GPU host, 4 heaps: its gen0 collections (some 10 a second in Grand Theft Auto V's street,
    // ~650 MB/s allocated) stop every host thread, the render worker with them, and a workstation collection took
    // ~4.7 ms there (~4.5% of wall time paused). Server GC collects in parallel: 25-40 ms paused per 10 s instead of
    // 370-510, the worker 4.92 vs 5.12 us a draw, for ~210 MB more committed heap. The guest process keeps its own
    // GC. A DOTNET_gcServer the user set (0 = workstation) is kept, as is a heap count.
    private const string ServerGcVariable = "DOTNET_gcServer";
    private const string HeapCountVariable = "DOTNET_GCHeapCount";
    private const string HostHeapCount = "4";

    // SHARPEMU_GPU_HOST_DOTNET_<name>=<value> starts the GPU host with DOTNET_<name>=<value> in place of whatever this
    // process has, without changing this (x86-64) process's own runtime: the bundle's Info.plist and run-game.sh set
    // DOTNET_GCgen0size and DOTNET_GCGen0MaxBudget for the emulator, and plain DOTNET_ variables reach both processes.
    // An empty value drops the inherited DOTNET_<name>, which leaves the host's own default below.
    internal const string HostOverridePrefix = "SHARPEMU_GPU_HOST_DOTNET_";

    // Internal for tests: process B reads its switches (SHARPEMU_DRAW_REPLAY and the rest) from this block.
    internal static List<string> EnvironmentBlock(IDictionary? environment = null)
    {
        var block = new List<string>();
        var gen0Set = false;
        var gen0MaxSet = false;
        var gen1MaxSet = false;
        var serverSet = false;
        var heapCountSet = false;
        var variables = environment ?? Environment.GetEnvironmentVariables();
        var overrides = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (DictionaryEntry entry in variables)
        {
            if (entry.Key is string name && name.StartsWith(HostOverridePrefix, StringComparison.OrdinalIgnoreCase) &&
                name.Length > HostOverridePrefix.Length)
            {
                overrides["DOTNET_" + name[HostOverridePrefix.Length..]] = entry.Value as string ?? "";
            }
        }

        foreach (DictionaryEntry entry in variables)
        {
            if (entry.Key is string overridden && overrides.ContainsKey(overridden))
            {
                continue;
            }

            block.Add($"{entry.Key}={entry.Value}");
        }

        // An empty override only removes the inherited variable, so the host's own default below applies.
        foreach (var (name, value) in overrides)
        {
            if (value.Length != 0)
            {
                block.Add($"{name}={value}");
            }
        }

        // A cap set under the spelling the runtime ignores is passed on under the one it reads.
        string? legacyGen0Max = null;
        foreach (var entry in block)
        {
            var key = entry[..entry.IndexOf('=')];
            if (string.Equals(key, LegacyGen0MaxBudgetVariable, StringComparison.Ordinal))
            {
                legacyGen0Max = entry[(key.Length + 1)..];
            }

            gen0Set |= string.Equals(key, Gen0SizeVariable, StringComparison.OrdinalIgnoreCase);
            gen0MaxSet |= string.Equals(key, Gen0MaxBudgetVariable, StringComparison.Ordinal);
            gen1MaxSet |= string.Equals(key, Gen1MaxBudgetVariable, StringComparison.Ordinal);
            serverSet |= string.Equals(key, ServerGcVariable, StringComparison.OrdinalIgnoreCase);
            heapCountSet |= string.Equals(key, HeapCountVariable, StringComparison.OrdinalIgnoreCase);
        }

        if (!gen0Set)
        {
            block.Add($"{Gen0SizeVariable}={HostGen0Size}");
        }

        if (!gen0MaxSet)
        {
            block.Add($"{Gen0MaxBudgetVariable}={legacyGen0Max ?? HostGen0MaxBudget}");
        }

        if (!gen1MaxSet)
        {
            block.Add($"{Gen1MaxBudgetVariable}={HostGen1MaxBudget}");
        }

        if (!serverSet)
        {
            block.Add($"{ServerGcVariable}=1");
            if (!heapCountSet)
            {
                block.Add($"{HeapCountVariable}={HostHeapCount}");
            }
        }

        return block;
    }
}
