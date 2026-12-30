// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Text;
using SharpEmu.Libs.Tests.Cpu;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Logging;

public sealed class ConsoleLineQueueTests
{
    // A pipe whose reader has stopped: a write waits until the gate opens.
    private sealed class StuckConsole : TextWriter
    {
        private readonly StringBuilder _written = new();

        public StuckConsole() => CoreNewLine = ['\n'];

        public ManualResetEventSlim Gate { get; } = new(false);
        public ManualResetEventSlim Entered { get; } = new(false);
        public string Written { get { lock (_written) { return _written.ToString(); } } }
        public override Encoding Encoding => Encoding.UTF8;
        public override void Write(char value) => Write(value.ToString());

        public override void Write(string? value)
        {
            Entered.Set();
            Gate.Wait();
            lock (_written)
            {
                _written.Append(value);
            }
        }
    }

    // One Flush gives up on a write that takes longer than a second, which a busy machine can make of any.
    private static void Settle(ConsoleLineQueue queue, string expected, Func<string> written)
    {
        SpinWait.SpinUntil(() => { queue.Flush(); return written().Length >= expected.Length; }, TimeSpan.FromSeconds(30));
        Assert.Equal(expected, written());
    }

    [Fact]
    public void AThreadThatPrintsDoesNotWaitForTheConsole()
    {
        var console = new StuckConsole();
        var queue = new ConsoleLineQueue();
        var writer = queue.Wrap(console);
        writer.WriteLine("first");
        Assert.True(console.Entered.Wait(TimeSpan.FromSeconds(30)));

        // The console is stuck in the first line. Were one of these to wait for it, the test would never end.
        for (var line = 0; line < 1000; line++)
        {
            writer.WriteLine($"line {line}");
        }

        Assert.Empty(console.Written);
        console.Gate.Set();
        Settle(queue, "first\n" + string.Concat(Enumerable.Range(0, 1000).Select(static line => $"line {line}\n")), () => console.Written);
    }

    [Fact]
    public void LinesArriveWithoutAFlush()
    {
        var console = new StuckConsole();
        console.Gate.Set();
        var writer = new ConsoleLineQueue().Wrap(console);
        for (var round = 0; round < 20; round++)
        {
            // Some rounds meet the writing thread asleep, some on its way there.
            writer.WriteLine($"round {round}");
            Assert.True(SpinWait.SpinUntil(() => console.Written.EndsWith($"round {round}\n", StringComparison.Ordinal), TimeSpan.FromSeconds(30)));
        }
    }

    [Fact]
    public void TwoStreamsAndEveryOverloadKeepTheirOrderAndText()
    {
        static void Print(TextWriter writer)
        {
            writer.Write('a');
            writer.Write("b");
            writer.Write((string?)null);
            writer.Write("cd".ToCharArray());
            writer.Write("efg".AsSpan(1));
            writer.Write("{0}-{1}", 1, 2);
            writer.Write(3);
            writer.WriteLine();
            writer.WriteLine((string?)null);
            writer.WriteLine("line");
            writer.WriteLine("span".AsSpan());
            writer.WriteLine("{0}", 4);
            writer.WriteLine(5.5);
            writer.WriteLine(new StringBuilder("builder"));
        }

        var expected = new StringWriter { NewLine = "\n" };
        Print(expected);
        Print(expected);
        Print(expected);

        var shared = new StringWriter { NewLine = "\n" };
        var queue = new ConsoleLineQueue();
        // Both streams of a process often end in one file.
        var output = queue.Wrap(TextWriter.Synchronized(shared));
        var errors = queue.Wrap(TextWriter.Synchronized(shared));
        Print(output);
        Print(errors);
        Print(output);
        queue.Flush();
        Assert.Equal(expected.ToString(), shared.ToString());
    }

    [Fact]
    public void WhatDoesNotFitIsLeftOutAndCounted()
    {
        var console = new StuckConsole();
        var queue = new ConsoleLineQueue(limit: 100);
        var writer = queue.Wrap(console);
        writer.WriteLine("first");
        Assert.True(console.Entered.Wait(TimeSpan.FromSeconds(30)));
        for (var line = 0; line < 50; line++)
        {
            writer.WriteLine("123456789");
        }

        console.Gate.Set();
        var expected = "first\n123456789\n[LOG][WARN] 40 lines are missing here: they came faster than the log could be written.\n" +
            string.Concat(Enumerable.Repeat("123456789\n", 9));
        Settle(queue, expected, () => console.Written);
        writer.WriteLine("after");
        Settle(queue, expected + "after\n", () => console.Written);
    }

    [Fact]
    public void AStuckWriteDoesNotKeepADyingProcessAlive()
    {
        var console = new StuckConsole();
        var queue = new ConsoleLineQueue();
        var writer = queue.Wrap(console);
        writer.WriteLine("first");
        Assert.True(console.Entered.Wait(TimeSpan.FromSeconds(30)));

        var clock = Stopwatch.StartNew();
        writer.Flush();
        Assert.InRange(clock.Elapsed, TimeSpan.FromMilliseconds(500), TimeSpan.FromSeconds(30));
        console.Gate.Set();
    }

    [Fact]
    public void AStoppedQueueWritesOnTheThreadThatPrints()
    {
        var console = new StuckConsole();
        console.Gate.Set();
        var queue = new ConsoleLineQueue();
        var writer = queue.Wrap(console);
        writer.WriteLine("queued");
        queue.Stop();
        Assert.Equal("queued\n", console.Written);
        writer.WriteLine("at exit");
        Assert.Equal("queued\nat exit\n", console.Written);
    }

    [Fact]
    public void AConsoleThatIsGoneDoesNotEndTheWritingThread()
    {
        var gone = new StringWriter();
        gone.Dispose();
        var console = new StringWriter { NewLine = "\n" };
        var queue = new ConsoleLineQueue();
        queue.Wrap(gone).WriteLine("nowhere");
        queue.Wrap(console).WriteLine("here");
        queue.Flush();
        Assert.Equal("here\n", console.ToString());
    }

    // In a process of its own: the queue takes over the console.
    [Fact]
    public async Task AFatalStopLeavesEveryLineBeforeItInTheLogFile()
    {
        if (Environment.GetEnvironmentVariable(Gen5NativeReturnSmokeTests.WorkerEnvironmentVariable) != "1")
        {
            var result = await Gen5NativeReturnSmokeTests.RunIsolatedWorker(
                typeof(ConsoleLineQueueTests), nameof(AFatalStopLeavesEveryLineBeforeItInTheLogFile));
            Assert.True(result.Completed && result.ExitCode == 0, result.Output);
            return;
        }

        var path = Path.GetTempFileName();
        try
        {
            using var mirror = ConsoleFileMirror.Open(path, append: false);
            mirror.Install();
            ConsoleLineQueue.Install();
            ConsoleFileMirror.EndProcess = static (_, _) => { };
            for (var line = 0; line < 200; line++)
            {
                Console.Error.WriteLine($"line {line}");
            }

            Assert.Throws<InvalidOperationException>(() => ConsoleFileMirror.FailFast("the reason"));
            var written = File.ReadAllLines(path);
            Assert.Equal(Enumerable.Range(0, 200).Select(static line => $"line {line}"), written[..200]);
            Assert.Equal("Process terminated. the reason", written[200]);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
