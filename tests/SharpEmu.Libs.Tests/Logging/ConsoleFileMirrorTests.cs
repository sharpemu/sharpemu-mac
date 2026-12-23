// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Logging;
using Xunit;

namespace SharpEmu.Libs.Tests.Logging;

public sealed class ConsoleFileMirrorTests
{
    // Takes some characters, then fails like a file on a full disk, on closing too.
    private sealed class FullDisk(int room) : TextWriter
    {
        private readonly StringBuilder _written = new();

        public string Written => _written.ToString();
        public int Attempts { get; private set; }
        public override Encoding Encoding => Encoding.UTF8;
        public override void Write(char value) => Write(value.ToString());
        public override void WriteLine(string? value) => Write(value + "\n");

        public override void Write(string? value)
        {
            Attempts++;
            if (_written.Length + value!.Length > room)
            {
                throw new IOException("No space left on device");
            }

            _written.Append(value);
        }

        protected override void Dispose(bool disposing) => throw new IOException("No space left on device");
    }

    [Fact]
    public void AFullDiskEndsTheLogFileAndNotTheThreadThatPrints()
    {
        var file = new FullDisk(room: 8);
        using var mirror = new ConsoleFileMirror(file);
        var output = new StringWriter { NewLine = "\n" };
        var errors = new StringWriter { NewLine = "\n" };
        var consoleOut = mirror.Wrap(output);
        var consoleError = mirror.Wrap(errors);

        consoleOut.WriteLine("first");
        consoleError.WriteLine("second");
        consoleOut.Write('x');
        consoleError.Write("third");
        consoleOut.Flush();

        Assert.Equal("first\n", file.Written);
        Assert.Equal(2, file.Attempts);
        Assert.Equal("first\nx", output.ToString());
        Assert.StartsWith("second\n[LOG][WARN] The log file cannot be written any more", errors.ToString());
        Assert.EndsWith("No space left on device\nthird", errors.ToString());
    }

    [Fact]
    public void AThreadThatPrintsAfterTheFileWasClosedReachesTheConsole()
    {
        var path = Path.GetTempFileName();
        try
        {
            var console = new StringWriter { NewLine = "\n" };
            var mirror = ConsoleFileMirror.Open(path, append: false);
            var writer = mirror.Wrap(console);
            writer.WriteLine("while it runs");
            mirror.Dispose();
            writer.WriteLine("at exit");

            Assert.Equal("while it runs\nat exit\n", console.ToString());
            Assert.Equal("while it runs", File.ReadAllText(path).TrimEnd());
        }
        finally
        {
            File.Delete(path);
        }
    }

    private sealed class FullDiskStream : MemoryStream
    {
        private int _attempts;

        public int Attempts => Volatile.Read(ref _attempts);

        public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

        public override void Write(ReadOnlySpan<byte> buffer)
        {
            Interlocked.Increment(ref _attempts);
            throw new IOException("No space left on device");
        }
    }

    // An exception out of the timer's callback would end the test host as it ended the emulator.
    [Fact]
    public void AFullDiskEndsTheOptInLogFileAndNotTheTimerOrTheThreadThatLogs()
    {
        var fromTimer = new FullDiskStream();
        using (var sink = new FileLogSink(fromTimer, TimeSpan.FromMilliseconds(5)))
        {
            sink.Write(Entry(LogLevel.Info));
            Assert.True(SpinWait.SpinUntil(() => fromTimer.Attempts > 0, TimeSpan.FromSeconds(30)));
        }

        var fromLogger = new FullDiskStream();
        using (var sink = new FileLogSink(fromLogger, TimeSpan.FromHours(1)))
        {
            sink.Write(Entry(LogLevel.Error));
            var attempts = fromLogger.Attempts;
            sink.Write(Entry(LogLevel.Error));

            Assert.True(attempts > 0);
            Assert.Equal(attempts, fromLogger.Attempts);
        }
    }

    private static LogEntry Entry(LogLevel level) => new(DateTimeOffset.UnixEpoch, level, "Test", "line", "Test.cs", 1, "Test");
}
