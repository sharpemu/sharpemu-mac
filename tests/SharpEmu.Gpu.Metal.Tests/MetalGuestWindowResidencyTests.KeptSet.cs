// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

/// <summary>
/// The windows of device-address programs are named in one residency set that is kept from command buffer to command buffer
/// (MetalKeptResidency). Past what the machine wires at once, a set of its own for each command buffer has every window wired
/// again for each: 184 ms of kernel time a command buffer for 10 GB in 300 windows on an M4, against 0.01 ms in a set that
/// stays the same.
/// </summary>
public sealed unsafe partial class MetalGuestWindowResidencyTests
{
    // A window only the kept set names is resident and read through a pointer, as one in the command buffer's own set is.
    [Fact]
    public void AWindowNamedOnlyInTheKeptSetIsMadeResidentAndReadThroughAPointer()
    {
        if (!RequireDevice())
        {
            return;
        }

        var (value, resident) = ReadThroughCommandBufferSet(attach: true, kept: true);
        output.WriteLine($"kept set: read 0x{value:X8}, resident {resident / Mib} MiB of a {WindowGranule / Mib} MiB window");
        Assert.Equal(0x5EED1234u, value);
        Assert.True(resident >= WindowGranule * 3 / 4, $"resident only 0x{resident:X} with the window in the kept set");
    }

    // Every change of the windows makes another set, and Metal ends the process at the 33rd one of a command buffer. The sets
    // named first give their windows to the command buffer's own set, and what they hold is as resident as before.
    [Theory]
    [InlineData(MetalKeptResidency.MostSetsPerCommandBuffer - 1)]
    [InlineData(MetalKeptResidency.MostSetsPerCommandBuffer)]
    [InlineData(100)]
    public void WindowsThatChangeAllThroughACommandBufferStayWithinWhatMetalTakes(int changes)
    {
        if (!RequireDevice())
        {
            return;
        }

        var (value, resident) = ReadThroughCommandBufferSet(attach: true, kept: true, changes);
        Assert.Equal(0x5EED1234u, value);
        Assert.True(resident >= WindowGranule * 3 / 4, $"resident only 0x{resident:X} after {changes} changes");
    }

    private sealed class KeptRig : IDisposable
    {
        private readonly MappedBacking _backing = new();
        public readonly MetalGuestMemory Memory;
        public readonly MetalKeptResidency Kept;
        public long Now = 1_000_000;
        public MetalMemoryPressure Level = MetalMemoryPressure.Normal;

        public KeptRig()
        {
            Memory = new MetalGuestMemory(Device.Value, _backing, new NoCpu(), MetalGuestMemory.DefaultGranuleBytes, 1024 * Mib,
                residencyMode: MetalGuestMemory.ResidencyMode.Split, windowSetsPerCommandBuffer: true);
            Kept = Memory.SubmissionResidency!.Kept!;
            Kept.Clock = () => Now;
            Kept.RequestTime = static _ => 0;
            Kept.Pressure = () => Level;
        }

        // One command buffer that runs a device-address program reaching these windows; it is recorded, not submitted.
        public void Submission(ulong serial, ulong completed, params nint[] windows)
        {
            Memory.BeginSubmission(serial, completed);
            Memory.NameDeviceAddressWindowsForCommandBuffer(windows);
            foreach (var window in windows)
            {
                Assert.True(Memory.SubmissionResidency!.CurrentContains(window));
            }

            Memory.AttachSubmissionResidency(default);
        }

        public string Counters() => Memory.TakeResidencyCounters();

        public void Dispose()
        {
            Memory.Dispose();
            _backing.Dispose();
        }
    }

    // The point of it: command buffer after command buffer that names the same windows uses the same set, made resident once.
    [Fact]
    public void TheSameWindowsStayInOneSetFromCommandBufferToCommandBuffer()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        nint[] windows = [rig.Memory.WindowBuffer(1), rig.Memory.WindowBuffer(2)];
        for (var serial = 1UL; serial <= 5; serial++)
        {
            rig.Submission(serial, serial - 1, windows);
            Assert.Equal((true, 0), rig.Kept.State);
        }

        var counters = rig.Counters();
        Assert.Contains("kept_sets_made=1 ", counters);
        Assert.Contains("kept_requests=1 ", counters);
    }

    // Other windows are another set, resident before the first is let go. The first one retains its windows until the last
    // command buffer that used it has completed.
    [Fact]
    public void OtherWindowsMakeAnotherSetAndTheFirstOneGoesOnceItsCommandBufferCompleted()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        var (one, two, three) = (rig.Memory.WindowBuffer(1), rig.Memory.WindowBuffer(2), rig.Memory.WindowBuffer(3));
        rig.Submission(1, 0, one, two);
        rig.Submission(2, 0, one, two);
        rig.Submission(3, 0, one, two, three);
        Assert.Equal((true, 1), rig.Kept.State);

        rig.Memory.NoteCompleted(1);
        Assert.Equal((true, 1), rig.Kept.State);
        rig.Memory.NoteCompleted(2);
        Assert.Equal((true, 0), rig.Kept.State);
        Assert.Contains("kept_sets_made=2 ", rig.Counters());
    }

    // The windows may change while a command buffer is recorded (a range learned as a program is bound): what it named before
    // stays attached to it.
    [Fact]
    public void ACommandBufferKeepsWhatItNamedBeforeTheWindowsChanged()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        var (one, two) = (rig.Memory.WindowBuffer(1), rig.Memory.WindowBuffer(2));
        rig.Memory.BeginSubmission(1, 0);
        rig.Memory.NameDeviceAddressWindowsForCommandBuffer([one]);
        rig.Memory.NameDeviceAddressWindowsForCommandBuffer([two]);
        Assert.True(rig.Kept.CurrentContains(one));
        Assert.True(rig.Kept.CurrentContains(two));

        // Told that everything completed while it is still recorded: neither set goes.
        rig.Memory.NoteCompleted(1);
        Assert.Equal((true, 1), rig.Kept.State);
        rig.Memory.AttachSubmissionResidency(default);
        rig.Memory.NoteCompleted(1);
        Assert.Equal((true, 0), rig.Kept.State);
    }

    // Wired memory is memory nothing else can have: once nothing named the windows for a while they are let go, and the set,
    // which would keep replaced windows alive, goes with them. The next program makes it again.
    [Fact]
    public void WindowsNothingNamesAnyMoreAreLetGo()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        var window = rig.Memory.WindowBuffer(1);
        rig.Submission(1, 0, window);
        rig.Now += MetalKeptResidency.IdleMilliseconds - 1;
        rig.Kept.LetGoWhenIdle();
        Assert.Equal((true, 0), rig.Kept.State);

        rig.Now += 1;
        rig.Kept.LetGoWhenIdle();
        // Not before the command buffer that used it has completed.
        Assert.Equal((false, 1), rig.Kept.State);
        rig.Memory.NoteCompleted(1);
        Assert.Equal((false, 0), rig.Kept.State);

        rig.Submission(2, 1, window);
        Assert.Equal((true, 0), rig.Kept.State);
        Assert.Contains("kept_idle_releases=1 ", rig.Counters());
    }

    // The longer it took to make them resident, the longer they are held without use: bringing 10 GB back from swap took up to
    // 3 s, for a title that paused a second between its command buffers. What only a replaced set's difference took says nothing.
    [Theory]
    [InlineData(1, MetalKeptResidency.IdleMilliseconds)]
    [InlineData(1200, 4800)]
    [InlineData(60_000, MetalKeptResidency.MostIdleMilliseconds)]
    public void WindowsThatWereCostlyToMakeResidentAreHeldLonger(int took, long held)
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        var (one, two) = (rig.Memory.WindowBuffer(1), rig.Memory.WindowBuffer(2));
        rig.Kept.RequestTime = _ => took;
        rig.Submission(1, 0, one);
        rig.Kept.RequestTime = _ => 0;
        rig.Submission(2, 1, one, two);

        rig.Now += held - 1;
        rig.Kept.LetGoWhenIdle();
        Assert.True(rig.Kept.State.Held);
        Assert.Contains($"kept_idle_limit_ms={held} ", rig.Counters());

        rig.Now += 1;
        rig.Kept.LetGoWhenIdle();
        Assert.False(rig.Kept.State.Held);
    }

    // At critical memory pressure the windows are let go at once and not held again for a while; the programs that use them
    // still name them.
    [Fact]
    public void CriticalMemoryPressureLetsTheWindowsGo()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        var window = rig.Memory.WindowBuffer(1);
        rig.Submission(1, 0, window);
        rig.Level = MetalMemoryPressure.Critical;
        rig.Submission(2, 1, window);
        Assert.False(rig.Kept.State.Held);

        rig.Level = MetalMemoryPressure.Warn;
        rig.Now += MetalKeptResidency.PressureBackOffMilliseconds - 1;
        rig.Submission(3, 2, window);
        Assert.False(rig.Kept.State.Held);

        rig.Now += 1;
        rig.Submission(4, 3, window);
        Assert.True(rig.Kept.State.Held);

        // The timer sees the pressure too, for a title that has stopped submitting.
        rig.Level = MetalMemoryPressure.Critical;
        rig.Kept.LetGoWhenIdle();
        Assert.False(rig.Kept.State.Held);
        Assert.Contains("kept_pressure_releases=2 ", rig.Counters());
    }

    // More than the machine can spare is not held between command buffers, but still in one set.
    [Fact]
    public void MoreThanTheMachineCanSpareIsNotHeld()
    {
        if (!RequireDevice())
        {
            return;
        }

        using var rig = new KeptRig();
        rig.Kept.MostBytes = MetalGuestMemory.DefaultGranuleBytes;
        var (one, two) = (rig.Memory.WindowBuffer(1), rig.Memory.WindowBuffer(2));
        rig.Submission(1, 0, one, two);
        rig.Submission(2, 1, one, two);
        Assert.False(rig.Kept.State.Held);
        Assert.Contains("kept_sets_made=1 ", rig.Counters());

        rig.Submission(3, 2, one);
        Assert.True(rig.Kept.State.Held);
    }
}
