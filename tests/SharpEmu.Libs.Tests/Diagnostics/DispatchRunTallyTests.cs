// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.Libs.Diagnostics;
using Xunit;

namespace SharpEmu.Libs.Tests.Diagnostics;

// The tally is static and shared, and every recorder in the process notes into it while it is on: these tests run alone,
// after the parallel ones. (With only a collection of their own, a recorder test running beside them noted its dispatches
// into the enabled tally: two single-dispatch runs in a full run, runs_by_length 1:2 for 1:0.)
[CollectionDefinition(nameof(DispatchRunTallyTests), DisableParallelization = true)]
public sealed class DispatchRunTallyCollection;

[Collection(nameof(DispatchRunTallyTests))]
public sealed class DispatchRunTallyTests
{
    private static readonly uint[][] NoDescriptors = [];

    [Fact]
    public void OffItRecordsNothing()
    {
        var was = DispatchRunTally.Enabled;
        try
        {
            DispatchRunTally.Enabled = true;
            DispatchRunTally.TakeReport();
            DispatchRunTally.Enabled = false;
            var queue = new object();
            for (var index = 0; index < 100; index++)
            {
                DispatchRunTally.NoteDispatch(queue, 0x1000, 64, 1, 1, 0, [1u, 2u, (uint)index], 1, 1, 1, indirect: false);
                DispatchRunTally.NoteResolved(1, NoDescriptors, NoDescriptors, true, false, false, false);
                DispatchRunTally.NoteConsume(0x55, 8, consumed: false);
                DispatchRunTally.NoteDeferral(DispatchRunTally.Deferral.Issued);
                DispatchRunTally.NoteDraw();
            }

            var report = DispatchRunTally.TakeReport();
            Assert.Contains("dispatches=0 ", report, StringComparison.Ordinal);
            Assert.Contains("consume_programs=0 ", report, StringComparison.Ordinal);
            Assert.Contains("issued:0", report, StringComparison.Ordinal);
        }
        finally
        {
            DispatchRunTally.Enabled = was;
        }
    }

    // The command thread notes dispatches while the worker notes their resolutions: every dispatch noted ends in exactly
    // one closed run, and no run is counted twice or lost to a torn update of the shared run state.
    [Fact]
    public void DispatchesNotedOnTwoThreadsAreEachCountedInOneRun()
    {
        var was = DispatchRunTally.Enabled;
        try
        {
            DispatchRunTally.Enabled = true;
            DispatchRunTally.TakeReport();
            const int Runs = 20_000;
            const int Length = 3;
            var queue = new object();
            using var stop = new CancellationTokenSource();
            var worker = Task.Run(() =>
            {
                var images = new[] { new uint[] { 1, 2, 3, 4, 5, 6, 7, 8 } };
                while (!stop.IsCancellationRequested)
                {
                    DispatchRunTally.NoteResolved(7, images, NoDescriptors, true, false, false, false);
                    GcSafePoint.Poll();
                }
            });

            for (var run = 0; run < Runs; run++)
            {
                for (var member = 0; member < Length; member++)
                {
                    DispatchRunTally.NoteDispatch(queue, 0x1000 + (ulong)(run & 1) * 0x100, 64, 1, 1, 0, [(uint)member], 1, 1, 1, indirect: false);
                }
            }

            // A draw ends the last run, and the next dispatch closes it.
            DispatchRunTally.NoteDraw();
            DispatchRunTally.NoteDispatch(queue, 0x9000, 64, 1, 1, 0, [], 1, 1, 1, indirect: false);
            stop.Cancel();
            worker.Wait();

            var report = DispatchRunTally.TakeReport();
            Assert.Contains(FormattableString.Invariant($"dispatches={Runs * Length + 1} "), report, StringComparison.Ordinal);
            var runs = Regex.Match(report, @"runs_by_length\(runs/dispatches\)=1:(\d+)/(\d+),2-7:(\d+)/(\d+),");
            Assert.True(runs.Success, report);
            Assert.Equal("0", runs.Groups[1].Value);
            Assert.Equal(Runs.ToString(System.Globalization.CultureInfo.InvariantCulture), runs.Groups[3].Value);
            Assert.Equal((Runs * Length).ToString(System.Globalization.CultureInfo.InvariantCulture), runs.Groups[4].Value);
            Assert.Contains("ended=sync:0,wait:0,draw:1,program:19999,", report, StringComparison.Ordinal);
        }
        finally
        {
            DispatchRunTally.TakeReport();
            DispatchRunTally.Enabled = was;
        }
    }
}
