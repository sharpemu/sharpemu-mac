// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.IO.Hashing;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

// B12-1 and B12-2 (upstream ae261989d, #1210/#1223): the pixel record's flag byte (PreferHeapRecords, PerPixelSampleInputs,
// ProvokingVertexLast) and sample-zero state survive a reload; a list written before a field existed is either read
// correctly (a record without the flag byte means no flags) or rejected whole: a stale schema or format version never
// reads half a record, and the list keeps working after it.
public sealed class PrewarmRecordSchemaTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const int ExtensionHeaderBytes = 2 * sizeof(uint);
    private const int GraphicsHeaderBytes = 3 * sizeof(uint);
    private const int FrameHeaderBytes = sizeof(uint) + sizeof(ulong);

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private ShaderPrewarmList Open() => ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open.");

    private string ExtensionPath => Path.Combine(_directory, ShaderPrewarmList.ExtensionFileName);

    private string GraphicsPath => Path.Combine(_directory, ShaderPrewarmList.GraphicsFileName);

    private static (ShaderCodeCapture Code, PixelPrewarmRecord Record) Pixel(
        bool preferHeap = false, bool perPixel = false, bool provokingLast = false, ulong sampleZero = 0)
    {
        var code = new ShaderCodeCapture
        {
            Hash = 0x0BAD_F00D_1234_5678, CodeSize = 8, Address = CodeAddress, Generation = Generation.Gen5,
            Ranges = [new CodeRange(CodeAddress, [1, 2, 3, 4, 5, 6, 7, 8])],
        };
        var record = new PixelPrewarmRecord
        {
            Hash = code.Hash,
            CodeSize = code.CodeSize,
            Address = code.Address,
            UserDataBase = 0,
            UserDataCount = 4,
            PushDataCursor = 0,
            Info = new PixelInputInfo { InputCount = 1 },
            Outputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Float)],
            InputEnable = 0x2,
            InputAddress = 0x2,
            Specialization = new ResourceSpecialization(),
            PreferHeapRecords = preferHeap,
            PerPixelSampleInputs = perPixel,
            ProvokingVertexLast = provokingLast,
            SampleZeroState = sampleZero,
        };
        return (code, record);
    }

    private static byte[] Frame(byte kind, byte[] payload)
    {
        var body = new byte[1 + payload.Length];
        body[0] = kind;
        payload.CopyTo(body, 1);
        var record = new byte[FrameHeaderBytes + body.Length];
        BitConverter.TryWriteBytes(record.AsSpan(0, sizeof(uint)), (uint)body.Length);
        BitConverter.TryWriteBytes(record.AsSpan(sizeof(uint), sizeof(ulong)), XxHash3.HashToUInt64(body));
        body.CopyTo(record, FrameHeaderBytes);
        return record;
    }

    private const byte PixelKind = 3;

    private List<(byte Kind, byte[] Payload)> Frames()
    {
        var bytes = File.ReadAllBytes(ExtensionPath);
        var frames = new List<(byte, byte[])>();
        var offset = ExtensionHeaderBytes;
        while (offset < bytes.Length)
        {
            var length = (int)BitConverter.ToUInt32(bytes, offset);
            var body = bytes.AsSpan(offset + FrameHeaderBytes, length);
            frames.Add((body[0], body[1..].ToArray()));
            offset += FrameHeaderBytes + length;
        }

        Assert.Equal(bytes.Length, offset);
        return frames;
    }

    // The pixel record's payload, and a way to put another payload in its place (the code record before it stays).
    private byte[] PixelPayload() => Frames().Single(frame => frame.Kind == PixelKind).Payload;

    private void ReplacePixelPayload(byte[] payload)
    {
        var header = File.ReadAllBytes(ExtensionPath).AsSpan(0, ExtensionHeaderBytes).ToArray();
        var bytes = header.AsEnumerable();
        foreach (var (kind, original) in Frames())
        {
            bytes = bytes.Concat(Frame(kind, kind == PixelKind ? payload : original));
        }

        File.WriteAllBytes(ExtensionPath, bytes.ToArray());
    }

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, true, true)]
    public void ThePixelFlagsAndSampleZeroStateSurviveAReload(bool preferHeap, bool perPixel, bool provokingLast)
    {
        var (code, record) = Pixel(preferHeap, perPixel, provokingLast, sampleZero: 0x1234_5678_9ABC_DEF0);
        using (var list = Open())
        {
            list.RecordPixel(code, record);
        }

        using var reloaded = Open();
        var (loaded, _, _) = Assert.IsType<PixelPrewarmItem>(Assert.Single(reloaded.LoadedGraphicsPrewarm()));
        Assert.Equal(preferHeap, loaded.PreferHeapRecords);
        Assert.Equal(perPixel, loaded.PerPixelSampleInputs);
        Assert.Equal(provokingLast, loaded.ProvokingVertexLast);
        Assert.Equal(0x1234_5678_9ABC_DEF0ul, loaded.SampleZeroState);
    }

    // The flag byte is written only when a flag is set, so a record from before the flags existed (no byte) is a record
    // with none set, and one flag costs exactly that byte.
    [Fact]
    public void ARecordWithoutTheFlagByteReadsAsNoFlags()
    {
        var (code, plain) = Pixel();
        using (var list = Open())
        {
            list.RecordPixel(code, plain);
        }

        var payload = PixelPayload();
        using (var list = Open())
        {
            Assert.False(Assert.IsType<PixelPrewarmItem>(Assert.Single(list.LoadedGraphicsPrewarm())).Record.ProvokingVertexLast);
        }

        Directory.Delete(_directory, recursive: true);
        var (_, flagged) = Pixel(provokingLast: true);
        using (var list = Open())
        {
            list.RecordPixel(code, flagged);
        }

        Assert.Equal(payload.Length + 1, PixelPayload().Length);
        // The unflagged payload back in place of the flagged one still loads, with no flag.
        ReplacePixelPayload(payload);
        using var reloaded = Open();
        var loaded = Assert.IsType<PixelPrewarmItem>(Assert.Single(reloaded.LoadedGraphicsPrewarm()));
        Assert.False(loaded.Record.ProvokingVertexLast || loaded.Record.PerPixelSampleInputs || loaded.Record.PreferHeapRecords);
    }

    [Fact]
    public void APixelRecordOfAnotherSchemaIsDroppedWholeAndTheListKeepsWorking()
    {
        var (code, record) = Pixel(provokingLast: true);
        using (var list = Open())
        {
            list.RecordPixel(code, record);
        }

        var payload = PixelPayload();
        // A valid frame whose schema word is the previous schema's: the rest of its bytes must not be read as this schema's.
        BitConverter.TryWriteBytes(payload.AsSpan(0, sizeof(uint)), BitConverter.ToUInt32(payload) ^ 0x5A5A5A5Au);
        ReplacePixelPayload(payload);
        using (var list = Open())
        {
            Assert.Empty(list.LoadedGraphicsPrewarm());
            list.RecordPixel(code, record);
        }

        using var reloaded = Open();
        var loaded = Assert.IsType<PixelPrewarmItem>(Assert.Single(reloaded.LoadedGraphicsPrewarm()));
        Assert.True(loaded.Record.ProvokingVertexLast);
    }

    [Theory]
    [InlineData(4)]
    [InlineData(40)]
    [InlineData(-1)]
    public void APixelRecordCutShortIsNeverHalfRead(int keep)
    {
        var (code, record) = Pixel(provokingLast: true, sampleZero: 0xABCDEF);
        using (var list = Open())
        {
            list.RecordPixel(code, record);
        }

        var payload = PixelPayload();
        // -1: the last two bytes (the end of the trailing fields) cut off.
        ReplacePixelPayload(payload[..(keep < 0 ? payload.Length - 2 : keep)]);
        using var reloaded = Open();
        Assert.Empty(reloaded.LoadedGraphicsPrewarm());
    }

    [Theory]
    [InlineData(3u, false)]
    [InlineData(5u, false)]
    [InlineData(4u, true)]
    public void AGraphicsFileOfAnotherFormatVersionOrSchemaStartsEmpty(uint version, bool staleSchema)
    {
        using (var list = Open())
        {
            _ = list;
        }

        var bytes = File.ReadAllBytes(GraphicsPath);
        Assert.Equal(GraphicsHeaderBytes, bytes.Length);
        Assert.Equal(4u, BitConverter.ToUInt32(bytes, sizeof(uint)));
        Assert.Equal(ShaderPrewarmList.GraphicsSchemaFingerprint, BitConverter.ToUInt32(bytes, 2 * sizeof(uint)));
        BitConverter.TryWriteBytes(bytes.AsSpan(sizeof(uint), sizeof(uint)), version);
        if (staleSchema)
        {
            BitConverter.TryWriteBytes(bytes.AsSpan(2 * sizeof(uint), sizeof(uint)), ShaderPrewarmList.GraphicsSchemaFingerprint ^ 1u);
        }

        // A stage record (kind 3) of the other layout behind the header: it must not be handed to this layout's reader.
        File.WriteAllBytes(GraphicsPath, [.. bytes, .. Frame(3, new byte[64])]);
        using (var list = Open())
        {
            Assert.Empty(list.LoadedGraphicsPrewarm());
        }

        var rewritten = File.ReadAllBytes(GraphicsPath);
        Assert.Equal(GraphicsHeaderBytes, rewritten.Length);
        Assert.Equal(4u, BitConverter.ToUInt32(rewritten, sizeof(uint)));
        Assert.Equal(ShaderPrewarmList.GraphicsSchemaFingerprint, BitConverter.ToUInt32(rewritten, 2 * sizeof(uint)));
    }
}
