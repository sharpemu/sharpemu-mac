// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
#if SHARPEMU_HOST_MACOS
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using SharpEmu.HLE;
using SharpEmu.HLE.Host;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.Host.Memory.Tests;

// The real Mac provider in a fresh process: kernel-chosen placements made while a backing's
// alias unmap is in flight (another thread releasing a backing) wait for its outcome instead
// of failing, and none is made while the ledger still records the alias. Ordinary anonymous
// memory and shm backings only: no signals, guest code or permission probes.
[SupportedOSPlatform("macos")]
internal static partial class MacAliasReleasePlacementWorker
{
    private static readonly TimeSpan Deadlock = TimeSpan.FromSeconds(20);

    internal static int Run(string scenario)
    {
        if (!OperatingSystem.IsMacOS()) return 81;
        try
        {
            HostMemoryAuthority.Initialize(Composition.CreateMemory);
            var views = SharpEmu.Host.MacOS.MacOSHost.CreateViewMemory();
            var ledger = Ledger();
            switch (scenario)
            {
                case "held-release": HeldRelease(views, ledger); break;
                case "churn": Churn(views, ledger); break;
                case "nested-gate": NestedGate(views, ledger); break;
                case "gpu-alias-source-release": GpuAliasSourceRelease(views, ledger); break;
                default: return 82;
            }
            Console.WriteLine($"alias-placement-pass case={scenario} architecture={RuntimeInformation.ProcessArchitecture}");
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine(error); return 83; }
    }

    private static HostMappedCopyLedger Ledger()
    {
        var state = typeof(SharpEmu.Host.MacOS.MacOSHost).Assembly.GetType("SharpEmu.Host.MacOS.MacMappedCopyState", throwOnError: true)!;
        var ledger = state.GetProperty("Ledger", BindingFlags.Static | BindingFlags.NonPublic)!.GetValue(null);
        Assert.NotNull(ledger); // the Mac view provider initialized it
        return (HostMappedCopyLedger)ledger!;
    }

    // Deterministic: hold one real alias release between its ledger Begin and Complete, run
    // its real munmap (the range is now free to the kernel while the ledger still records the
    // alias), and start one placement of each kind. None may return until Complete.
    private static unsafe void HeldRelease(IHostViewMemory views, HostMappedCopyLedger ledger)
    {
        // A live chunked backing to make a GPU alias of (a kernel-chosen remap) during the release.
        Assert.True(views.TryCreateBacking(16UL << 20, out var gpuSource, out _));
        Assert.True(gpuSource!.ChunkBytes > 0 && gpuSource.CreateGpuAlias is not null, "the GPU alias needs a chunked backing");
        Assert.True(views.TryCreateBacking(64UL << 20, out var backing, out _));
        backing!.CloseAccess();
        lock (HostViewRegions.Gate) Assert.True(ledger.BeginBackingRelease(backing));
        Assert.Equal(0, munmap((nint)backing.AliasBase, (nuint)backing.NativeAliasSize)); // the provider's own step, outside Gate

        var page = (nuint)Environment.SystemPageSize;
        var alloc = StartWaiter("alloc", () => (ulong)HostMemory.Alloc(null, page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE));
        var reserve = StartWaiter("reserve", () => (ulong)HostMemory.Alloc(null, 4 * page, HostMemory.MEM_RESERVE, HostMemory.PAGE_NOACCESS));
        var create = StartWaiter("backing", () =>
        {
            Assert.True(views.TryCreateBacking(16UL << 20, out var created, out var failure), $"backing creation failed: {failure}");
            return created!.AliasBase;
        });
        var owned = StartWaiter("owned", () =>
        {
            object?[] args = [1, false, 4u, null, null];
            var factory = HostMemoryAuthority.Current.GetType().GetMethod("TryCreateOwnedAnonymousControl", BindingFlags.Instance | BindingFlags.NonPublic)!;
            Assert.True((bool)factory.Invoke(HostMemoryAuthority.Current, args)!, "owned allocation failed");
            return (ulong)args[3]!.GetType().GetProperty("Address", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(args[3])!;
        });
        var shared = StartWaiter("shared-region", () =>
        {
            Assert.True(((IHostGuestMirrorMemory)views).TryCreateSharedRegion(page, out var region), "shared region failed");
            return region!.Address;
        });
        var gpuAlias = StartWaiter("gpu-alias", () =>
        {
            var alias = gpuSource.CreateGpuAlias!(gpuSource);
            Assert.True(alias is not null, "GPU alias failed");
            return alias!.Base;
        });
        Waiter[] all = [alloc, reserve, create, owned, shared, gpuAlias];

        // Handshake: every placement observed inside the ledger's wait (or returned early).
        // Alloc, reserve and owned all wait holding Darwin.Gate, so one of them is in the ledger's
        // wait and the other two are blocked on Darwin.Gate behind it: 4 ledger waiters.
        AwaitWaitersOrReturns(ledger, all, inLedger: 4);
        var early = all.Where(static waiter => waiter.Done).Select(waiter =>
            $"{waiter.Name} returned 0x{waiter.Address:X} ({waiter.Error?.Message})" +
            (waiter.Address - backing.AliasBase < backing.NativeAliasSize ? " inside the alias still recorded" : "")).ToArray();
        Assert.True(early.Length == 0, "while the alias release was in flight: " + string.Join("; ", early));
        lock (HostViewRegions.Gate) Assert.Equal(4, ledger.AnonymousPlacementWaiters);
        lock (HostViewRegions.Gate)
        {
            Assert.True(ledger.IsInternalAliasAddress(backing.AliasBase));
            Volatile.Write(ref CompletedFlag, 1);
            ledger.CompleteBackingAliasRelease(backing, true);
        }
        foreach (var waiter in all)
        {
            if (!waiter.Thread.Join(Deadlock)) Assert.Fail($"{waiter.Name} placement deadlocked after the alias release completed");
            if (waiter.Error is not null) throw new InvalidOperationException($"{waiter.Name} placement failed", waiter.Error);
            Assert.NotEqual(0ul, waiter.Address);
            Assert.True(waiter.CompletedAtReturn, $"{waiter.Name} returned before the alias release completed");
        }
        lock (HostViewRegions.Gate) Assert.Equal(0, ledger.AnonymousPlacementRefusals);
        Assert.True(HostMemory.Free((void*)alloc.Address, 0, HostMemory.MEM_RELEASE));
        Assert.True(HostMemory.Free((void*)reserve.Address, 0, HostMemory.MEM_RELEASE));
        Console.WriteLine($"held-release alloc=0x{alloc.Address:X} reserve=0x{reserve.Address:X} backing=0x{create.Address:X} owned=0x{owned.Address:X} shared=0x{shared.Address:X} gpu_alias=0x{gpuAlias.Address:X} old_alias=0x{backing.AliasBase:X}");
    }

    // A caller already holding the provider gate cannot wait (Monitor.Wait would open its
    // critical section): during an in-flight release its placement is refused at once, counted
    // and logged, never made and never hung. Afterwards the same call succeeds.
    private static unsafe void NestedGate(IHostViewMemory views, HostMappedCopyLedger ledger)
    {
        Assert.True(views.TryCreateBacking(16UL << 20, out var backing, out _));
        backing!.CloseAccess();
        var page = (nuint)Environment.SystemPageSize;
        lock (HostViewRegions.Gate) Assert.True(ledger.BeginBackingRelease(backing));
        var started = Stopwatch.StartNew();
        lock (HostViewRegions.Gate)
        {
            Assert.True(HostMemory.Alloc(null, page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE) == null);
            Assert.False(views.TryCreateBacking(16UL << 20, out _, out _));
            Assert.Equal(2, ledger.AnonymousPlacementRefusals);
        }
        Assert.True(started.Elapsed < Deadlock, "a nested-gate placement waited");
        Assert.Equal(0, munmap((nint)backing.AliasBase, (nuint)backing.NativeAliasSize));
        lock (HostViewRegions.Gate) ledger.CompleteBackingAliasRelease(backing, true);
        lock (HostViewRegions.Gate)
        {
            var address = HostMemory.Alloc(null, page, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
            Assert.True(address != null);
            Assert.True(HostMemory.Free(address, 0, HostMemory.MEM_RELEASE));
            Assert.Equal(2, ledger.AnonymousPlacementRefusals);
        }
    }

    // The shape that found it: one thread creates and releases 1 GiB backings while another
    // makes small placements. Every placement succeeds and none lands in a recorded alias.
    private static unsafe void Churn(IHostViewMemory views, HostMappedCopyLedger ledger)
    {
        var page = (nuint)Environment.SystemPageSize;
        var stop = 0; var releases = 0; Exception? churnError = null;
        var churn = new Thread(() =>
        {
            try
            {
                while (Volatile.Read(ref stop) == 0)
                {
                    Assert.True(views.TryCreateBacking(1UL << 30, out var backing, out var failure), $"churn backing creation failed: {failure}");
                    backing!.Dispose();
                    Interlocked.Increment(ref releases);
                    GcSafePoint.Poll();
                }
            }
            catch (Exception error) { churnError = error; }
        }) { IsBackground = true, Name = "alias-churn" };
        churn.Start();
        var started = Stopwatch.StartNew();
        while (Volatile.Read(ref releases) == 0 && started.Elapsed < Deadlock) Thread.Sleep(1);
        // Overlap is required, not hoped for: run at least MinimumRounds and until at least
        // MinimumWaits placements really waited for an in-flight release (bounded, loud).
        var failures = 0; var sawInFlight = 0; const int MinimumRounds = 500; const long MinimumWaits = 10;
        long waits = 0; var rounds = 0;
        for (; rounds < MinimumRounds || waits < MinimumWaits; rounds++)
        {
            if (started.Elapsed > TimeSpan.FromSeconds(60))
                Assert.Fail($"churn: only {waits} placement(s) waited for an in-flight release in {rounds} rounds");
            lock (HostViewRegions.Gate) waits = ledger.AnonymousPlacementWaits;
            lock (HostViewRegions.Gate) if (!ledger.CanMakeAnonymousPlacement()) sawInFlight++;
            foreach (var size in (ReadOnlySpan<nuint>)[page, 4 * page])
            {
                var address = HostMemory.Alloc(null, size, HostMemory.MEM_COMMIT | HostMemory.MEM_RESERVE, HostMemory.PAGE_READWRITE);
                if (address == null) { failures++; continue; }
                lock (HostViewRegions.Gate) Assert.False(ledger.IsInternalAliasAddress((ulong)address), $"placement 0x{(ulong)address:X} is inside a recorded alias");
                Assert.True(HostMemory.Free(address, 0, HostMemory.MEM_RELEASE));
            }
        }
        Volatile.Write(ref stop, 1);
        if (!churn.Join(Deadlock)) Assert.Fail("churn thread deadlocked");
        if (churnError is not null) throw new InvalidOperationException("churn failed", churnError);
        Console.WriteLine($"churn rounds={rounds} waits={waits} failures={failures} releases={releases} in_flight_samples={sawInFlight} elapsed_ms={started.ElapsedMilliseconds}");
        Assert.Equal(0, failures);
        Assert.True(releases > 0);
        Assert.True(waits >= MinimumWaits);
        lock (HostViewRegions.Gate) Assert.Equal(0, ledger.AnonymousPlacementRefusals);
    }

    // Handshake, not a sleep: returns once any placement has returned (the caller reports it)
    // or `inLedger` are inside the ledger's wait and every other one is blocked (WaitSleepJoin)
    // behind a waiter's provider lock.
    private static void AwaitWaitersOrReturns(HostMappedCopyLedger ledger, Waiter[] all, int inLedger)
    {
        var started = Stopwatch.StartNew();
        while (true)
        {
            if (all.Any(static waiter => waiter.Done)) return;
            int waiting; lock (HostViewRegions.Gate) waiting = ledger.AnonymousPlacementWaiters;
            if (waiting >= inLedger && all.All(static waiter => (waiter.Thread.ThreadState & System.Threading.ThreadState.WaitSleepJoin) != 0))
                return;
            if (started.Elapsed > Deadlock)
                Assert.Fail($"after {Deadlock}: {waiting} placement(s) in the ledger's wait (expected {inLedger}), states: " +
                    string.Join(", ", all.Select(static waiter => $"{waiter.Name}={waiter.Thread.ThreadState}")));
            Thread.Sleep(1);
        }
    }

    // The source of a GPU alias is released while the alias creation waits for another release.
    // The creation must not remap the source's stale AliasBase: by then that range can belong to
    // someone else (here a fixed marker mapping put there as soon as the source alias is gone).
    private static unsafe void GpuAliasSourceRelease(IHostViewMemory views, HostMappedCopyLedger ledger)
    {
        Assert.True(views.TryCreateBacking(16UL << 20, out var source, out _));
        Assert.True(source!.ChunkBytes > 0 && source.CreateGpuAlias is not null, "the GPU alias needs a chunked backing");
        var sourceBase = source.AliasBase; var sourceSize = source.NativeAliasSize;
        Assert.True(views.TryCreateBacking(64UL << 20, out var held, out _));
        held!.CloseAccess();
        lock (HostViewRegions.Gate) Assert.True(ledger.BeginBackingRelease(held));
        Assert.Equal(0, munmap((nint)held.AliasBase, (nuint)held.NativeAliasSize));

        var gpuAlias = StartWaiter("gpu-alias", () => source.CreateGpuAlias!(source)?.Base ?? 0);
        AwaitWaitersOrReturns(ledger, [gpuAlias], inLedger: 1);
        Assert.False(gpuAlias.Done, $"gpu-alias returned 0x{gpuAlias.Address:X} while the other release was in flight");

        HostBackingReleaseResult released = default; Exception? disposeError = null;
        var dispose = new Thread(() =>
        {
            try { Assert.True(source.TryDispose(TimeSpan.FromSeconds(30), out released), $"source release: {released.Status}"); }
            catch (Exception error) { disposeError = error; }
        }) { IsBackground = true, Name = "source-release" };
        dispose.Start();
        // Handshake, not timing: the release has closed the source (bounded, loud).
        var closing = Stopwatch.StartNew();
        while (!source.IsClosing)
        {
            if (closing.Elapsed > Deadlock) Assert.Fail("the source release never closed the source");
            Thread.Sleep(1);
        }
        // Guarded, the waiting creation holds an access pin, so the release is stuck in its drain
        // until the creation returns. Unguarded (no pin), nothing holds it: it runs to the end and
        // the source alias range is free for someone else's memory.
        var sourceGone = source.ActiveAccesses == 0;
        nint marker = 0;
        if (sourceGone)
        {
            if (!dispose.Join(Deadlock)) Assert.Fail("an unpinned source release did not finish");
            marker = mmap((nint)sourceBase, (nuint)sourceSize, 3 /* RW */, 0x1012 /* MAP_ANON|MAP_FIXED|MAP_PRIVATE */, -1, 0);
            Assert.Equal((nint)sourceBase, marker);
            ((byte*)marker)[0] = 0x5A;
        }
        lock (HostViewRegions.Gate) ledger.CompleteBackingAliasRelease(held, true);
        if (!gpuAlias.Thread.Join(Deadlock)) Assert.Fail("gpu-alias creation deadlocked after the other release completed");
        if (!dispose.Join(Deadlock)) Assert.Fail("source release deadlocked behind the GPU alias creation");
        if (disposeError is not null) throw new InvalidOperationException("source release failed", disposeError);
        Assert.Equal(HostBackingReleaseStatus.Released, released.Status);
        if (gpuAlias.Error is not null) throw new InvalidOperationException("gpu-alias creation threw", gpuAlias.Error);
        var aliased = gpuAlias.Address != 0 && marker != 0 ? $" (aliasing the marker: byte 0x{((byte*)gpuAlias.Address)[0]:X2})" : "";
        Assert.True(gpuAlias.Address == 0, $"a GPU alias of a released source was created at 0x{gpuAlias.Address:X}{aliased}; source_gone_first={sourceGone}");
        Console.WriteLine($"gpu-alias-source-release refused; source_gone_first={sourceGone}");
    }

    [LibraryImport("libSystem.B.dylib", SetLastError = true)]
    private static partial nint mmap(nint address, nuint length, int protection, int flags, int descriptor, long offset);

    private sealed class Waiter
    {
        public required string Name;
        public required Thread Thread;
        public volatile bool Done;
        public ulong Address;
        public bool CompletedAtReturn;
        public Exception? Error;
    }

    private static int CompletedFlag;

    private static Waiter StartWaiter(string name, Func<ulong> place)
    {
        var waiter = new Waiter { Name = name, Thread = null! };
        waiter.Thread = new Thread(() =>
        {
            try { waiter.Address = place(); }
            catch (Exception error) { waiter.Error = error; }
            waiter.CompletedAtReturn = Volatile.Read(ref CompletedFlag) != 0;
            waiter.Done = true;
        }) { IsBackground = true, Name = "placement-" + name };
        waiter.Thread.Start();
        return waiter;
    }

    [LibraryImport("libSystem.B.dylib", SetLastError = true)]
    private static partial int munmap(nint address, nuint length);
}

[SupportedOSPlatform("macos")]
public sealed class MacAliasReleasePlacementTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData("held-release")]
    [InlineData("churn")]
    [InlineData("nested-gate")]
    [InlineData("gpu-alias-source-release")]
    public async Task PlacementDuringARealAliasReleaseWaitsForItsOutcome(string scenario)
    {
        var runtime = new DirectoryInfo(RuntimeEnvironment.GetRuntimeDirectory());
        var host = Path.Combine(runtime.Parent!.Parent!.Parent!.FullName, "dotnet");
        var start = new ProcessStartInfo(host) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true };
        start.ArgumentList.Add(typeof(MacAliasReleasePlacementTests).Assembly.Location); start.ArgumentList.Add("--mac-alias-release-placement=" + scenario);
        start.Environment.Remove("SHARPEMU_GUEST_BACKING"); // the default chunked backing (GPU alias case)
        using var worker = Process.Start(start)!;
        var stdout = worker.StandardOutput.ReadToEndAsync(); var stderr = worker.StandardError.ReadToEndAsync();
        try
        {
            await worker.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(90));
            var captured = await stdout.WaitAsync(TimeSpan.FromSeconds(10)); var errors = await stderr.WaitAsync(TimeSpan.FromSeconds(10));
            output.WriteLine(captured); if (errors.Length != 0) output.WriteLine(errors);
            Assert.True(worker.ExitCode == 0, $"worker exit {worker.ExitCode}\n{captured}\n{errors}");
            if (scenario == "nested-gate")
            {
                // Loud: the first refusal and the second (powers of two) are both logged.
                Assert.Contains("[HOSTMEM][ERROR] Kernel-chosen host placement refused: NestedGateDuringAliasRelease (refusal 1).", errors);
                Assert.Contains("[HOSTMEM][ERROR] Kernel-chosen host placement refused: NestedGateDuringAliasRelease (refusal 2).", errors);
            }
            else Assert.Empty(errors);
            Assert.Contains("alias-placement-pass case=" + scenario, captured);
        }
        finally
        {
            if (!worker.HasExited) { worker.Kill(entireProcessTree: true); await worker.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(10)); }
        }
    }
}
#endif
