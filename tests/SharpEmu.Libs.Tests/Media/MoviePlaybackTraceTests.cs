// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Diagnostics;
using SharpEmu.Libs.Media;
using Xunit;

namespace SharpEmu.Libs.Tests.Media;

// SHARPEMU_TRACE_MOVIES: what tells a late movie from an empty one.
public sealed class MoviePlaybackTraceTests
{
    private const ulong Base = 0x10000;
    private readonly List<string> _lines = [];
    private readonly byte[] _memory = new byte[4 * 1024 * 1024];
    private long _now = Stopwatch.Frequency;

    private MoviePlaybackTrace Trace(string value = "1") => MoviePlaybackTrace.Create(value, _lines.Add, () => _now)!;

    private bool Memory(ulong address, Span<byte> destination)
    {
        if (address < Base || address - Base + (ulong)destination.Length > (ulong)_memory.Length) return false;
        _memory.AsSpan((int)(address - Base), destination.Length).CopyTo(destination);
        return true;
    }

    private static long Ms(long milliseconds) => milliseconds * Stopwatch.Frequency / 1000;

    private void PutHeader(int at, uint size = 1_000_000, uint frames = 300, uint width = 1920, uint rate = 30)
    {
        var header = _memory.AsSpan(at, MoviePlaybackTrace.HeaderBytes);
        "KB2j"u8.CopyTo(header);
        BinaryPrimitives.WriteUInt32LittleEndian(header[4..], size - 8);
        BinaryPrimitives.WriteUInt32LittleEndian(header[8..], frames);
        BinaryPrimitives.WriteUInt32LittleEndian(header[0x14..], width);
        BinaryPrimitives.WriteUInt32LittleEndian(header[0x18..], 1080);
        BinaryPrimitives.WriteUInt32LittleEndian(header[0x1C..], rate);
        BinaryPrimitives.WriteUInt32LittleEndian(header[0x20..], 1);
    }

    [Theory]
    [InlineData("0")]
    [InlineData("")]
    [InlineData(null)]
    public void ItIsOffByDefault(string? value) => Assert.Null(MoviePlaybackTrace.Create(value, _lines.Add, () => _now));

    [Theory]
    [InlineData(0x2340)]
    // Over the end of the first piece the read is looked at in.
    [InlineData(1024 * 1024 - 20)]
    public void AMovieInsideAnArchiveIsFoundAndItsWaitReported(int at)
    {
        PutHeader(at);
        var submitted = _now;
        var started = submitted + Ms(5000);
        _now = started + Ms(12);
        Trace().Read("apr", "/games/a.rpf", 0x800000, 2 * 1024 * 1024, Base, submitted, started, Memory);

        Assert.Equal(2, _lines.Count);
        Assert.Contains($"#1 header KB2j 1920x1080 30.00 fps frames=300 mb=1.0 file=a.rpf+0x{0x800000 + at:X}", _lines[0]);
        Assert.Contains("#1 apr reads=1", _lines[1]);
        Assert.Contains("wait_ms=5000 wait_max_ms=5000 read_ms=12 read_max_ms=12", _lines[1]);
    }

    [Fact]
    public void ReadsOfTheMovieAreSummedAndThoseOfOtherFilesLeftOut()
    {
        PutHeader(0);
        var trace = Trace();
        trace.Read("apr", "a", 0x1000, 1000, Base, 0, 0, Memory);
        // The reads after the header each have a line, the next ones share one every two seconds.
        for (var i = 1; i < 12; i++) trace.Read("apr", "a", 0x1000 + (ulong)i * 1000, 1000, Base + 0x100000, 0, 0, Memory);
        Assert.Equal(1 + 8, _lines.Count);
        trace.Read("apr", "b", 0x1000, 1000, Base + 0x100000, 0, 0, Memory);
        trace.Read("apr", "a", 0x1000 + 1_000_000, 1000, Base + 0x100000, 0, 0, Memory);
        Assert.Equal(1 + 8, _lines.Count);

        _now += Ms(2500);
        trace.Read("apr", "a", 0x1000 + 499_000, 1000, Base + 0x100000, 0, 0, Memory);
        // Four held back and this one; half of the file is half of its ten seconds.
        Assert.Contains("reads=5 ", _lines[^1]);
        Assert.Contains("reached=50.0% (5.0 s)", _lines[^1]);
    }

    [Fact]
    public void AMovieThatStartsAgainKeepsItsNumber()
    {
        PutHeader(0);
        var trace = Trace();
        trace.Read("pread", "a", 0, 1000, Base, 0, 0, Memory);
        trace.Read("pread", "a", 0, 1000, Base, 0, 0, Memory);
        Assert.Equal(2, _lines.Count(line => line.Contains("#1 header")));
    }

    [Fact]
    public void BytesThatOnlyLookLikeATagAreNoMovie()
    {
        PutHeader(0, width: 3);
        PutHeader(0x100, frames: 0);
        PutHeader(0x200, rate: 0);
        PutHeader(0x300, size: 20);
        Trace().Read("apr", "a", 0, 0x1000, Base, 0, 0, Memory);
        Assert.Empty(_lines);
    }

    [Fact]
    public void ARunWithoutAMovieSaysWhatWasLookedAt()
    {
        var trace = Trace();
        trace.Read("apr", "a", 0, 0x1000, 1, 0, 0, Memory);
        _now += Ms(31_000);
        trace.Read("apr", "a", 0, 0x1000, Base, 0, 0, Memory);
        Assert.Equal("[MEDIA][MOVIE] looked at reads=2 mb=0 unreadable=1 movies=0", Assert.Single(_lines));
    }

    [Fact]
    public void PlanesReportWhenTheyStopBeingZeroAndHowOftenTheyChange()
    {
        var trace = Trace();
        void Draw() => trace.Drawn(0xAB, Base, 640, 360, Memory);
        Draw();
        Assert.Contains("luma=0x10000 640x360 program=0x00000000000000AB zero=1 draws=1 changes=0 unreadable=0: first draw", _lines[0]);
        Draw();
        Assert.Single(_lines);

        _memory.AsSpan(0, 640 * 360).Fill(40);
        Draw();
        Assert.Contains("zero=0 draws=3 changes=1 unreadable=0: became a picture", _lines[1]);
        _memory.AsSpan(0, 640 * 360).Fill(41);
        _now += Ms(2500);
        Draw();
        Assert.EndsWith("zero=0 draws=4 changes=2 unreadable=0", _lines[2]);
    }

    [Fact]
    public void TheLinesAreCapped()
    {
        var trace = Trace();
        for (var i = 0; i < MoviePlaybackTrace.MaxLines * 3; i++)
        {
            _memory.AsSpan(0, 640 * 360).Fill((byte)(i & 1));
            trace.Drawn(1, Base, 640, 360, Memory);
        }

        Assert.Equal(MoviePlaybackTrace.MaxLines, _lines.Count);
        Assert.Contains("the trace stops here", _lines[^1]);
    }

    [Fact]
    public void AHashNamesAProgramAndAnythingElseIsRefused()
    {
        var trace = Trace("1,0x12AB,ff,nonsense");
        Assert.True(trace.Names(0x12AB) && trace.Names(0xFF));
        Assert.False(trace.Names(1));
        Assert.Contains("'nonsense'", Assert.Single(_lines));
        trace.Describe(0xFF, () => "one");
        trace.Describe(0xFF, () => throw new InvalidOperationException());
        Assert.EndsWith("textures: one", _lines[^1]);
    }
}
