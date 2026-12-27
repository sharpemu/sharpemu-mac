// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.HLE;
using SharpEmu.Libs.SaveData;
using Xunit;

namespace SharpEmu.Libs.Tests.SaveData;

[CollectionDefinition("SaveDataMemoryState", DisableParallelization = true)]
public sealed class SaveDataMemoryStateCollection;

// The save data memory exports persist to a real backing file whose resolved
// path depends on process-wide environment and title configuration. The
// fixture pins both and the collection keeps other environment-mutating tests
// from running alongside.
[Collection("SaveDataMemoryState")]
public sealed class SaveDataMemoryExportsTests : IDisposable
{
    private const ulong Base = 0x1_0000_0000;
    private const ulong SetupParamAddress = Base + 0x100;
    private const ulong SetupResultAddress = Base + 0x180;
    private const ulong DataStructAddress = Base + 0x200;
    private const ulong RequestAddress = Base + 0x280;
    private const ulong SyncParamAddress = Base + 0x300;
    private const ulong PayloadAddress = Base + 0x400;
    private const ulong ReadbackAddress = Base + 0x800;
    private const ulong LargePayloadAddress = Base + 0x1000;
    private const ulong LargeReadbackAddress = Base + 0x40000;
    private const ulong MemorySize = 0x2000;
    private const ulong UnmappedAddress = Base + 0x100000;
    private const int MemoryNotReady = unchecked((int)0x809F0012);
    private const int ParameterError = unchecked((int)0x809F0000);
    private const int UserId = 0x1001;
    private const string TitleId = "SDMEMTEST";

    private readonly FakeCpuMemory _memory = new(Base, 0x80000);
    private readonly CpuContext _ctx;
    private readonly string _root;
    private readonly string? _previousRoot;

    public SaveDataMemoryExportsTests()
    {
        _ctx = new CpuContext(_memory, Generation.Gen5);
        _root = Path.Combine(Path.GetTempPath(), $"sharpemu-sdmemory-{Guid.NewGuid():N}");
        _previousRoot = Environment.GetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR");
        Environment.SetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR", _root);
        SaveDataExports.ConfigureApplicationInfo(TitleId);
    }

    // Saves are keyed by title id only (single-user layout): <root>/<titleId>/...
    private string MemoryPath =>
        Path.Combine(_root, TitleId, "sce_sdmemory", "memory.dat");

    public void Dispose()
    {
        SaveDataExports.ConfigureApplicationInfo(null);
        Environment.SetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR", _previousRoot);
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [Fact]
    public void Setup_ReportsExistingSizeOnSecondCall()
    {
        Assert.Equal(0, Setup());
        Assert.True(_ctx.TryReadUInt64(SetupResultAddress, out var existedSize));
        Assert.Equal(0ul, existedSize);

        Assert.Equal(0, Setup());
        Assert.True(_ctx.TryReadUInt64(SetupResultAddress, out existedSize));
        Assert.Equal(MemorySize, existedSize);
    }

    [Fact]
    public void SetThenGet_RoundTripsThroughBackingFile()
    {
        Assert.Equal(0, Setup());

        var payload = new byte[] { 0xDE, 0xAD, 0xBE, 0xEF };
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, payload));
        WriteRequest(PayloadAddress, (ulong)payload.Length, offset: 0x40);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));

        WriteRequest(ReadbackAddress, (ulong)payload.Length, offset: 0x40);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        var readback = new byte[payload.Length];
        Assert.True(_ctx.Memory.TryRead(ReadbackAddress, readback));
        Assert.Equal(payload, readback);
    }

    [Fact]
    public void SetThenGet_LargePayload_RoundTrips()
    {
        const ulong size = 0x30000;
        Assert.Equal(0, Setup(0x40000));

        var payload = new byte[size];
        for (var i = 0; i < payload.Length; i++)
        {
            payload[i] = (byte)(i * 31 + 7);
        }

        Assert.True(_ctx.Memory.TryWrite(LargePayloadAddress, payload));
        WriteRequest(LargePayloadAddress, size, offset: 0x100);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));

        WriteRequest(LargeReadbackAddress, size, offset: 0x100);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        var readback = new byte[size];
        Assert.True(_ctx.Memory.TryRead(LargeReadbackAddress, readback));
        Assert.Equal(payload, readback);
    }

    [Fact]
    public void Setup_AbsurdSize_ReturnsParameterError()
    {
        Assert.Equal(ParameterError, Setup(ulong.MaxValue));
    }

    [Fact]
    public void Setup_InvalidResultPointer_DoesNotCreateBackingFile()
    {
        Assert.Equal(
            (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT,
            Setup(resultAddress: UnmappedAddress));
        Assert.False(File.Exists(MemoryPath));
    }

    [Fact]
    public void Setup_InvalidResultPointer_DoesNotGrowExistingFile()
    {
        Assert.Equal(0, Setup(0x1000));
        Assert.Equal(
            (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT,
            Setup(MemorySize, UnmappedAddress));
        Assert.Equal(0x1000, new FileInfo(MemoryPath).Length);
    }

    [Fact]
    public void Setup_GrowingExistingMemory_ZeroExtendsAndPreservesContent()
    {
        Assert.Equal(0, Setup(0x1000));
        var payload = new byte[] { 0x11, 0x22 };
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, payload));
        WriteRequest(PayloadAddress, (ulong)payload.Length, offset: 0xFF0);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));

        Assert.Equal(0, Setup(MemorySize));
        Assert.True(_ctx.TryReadUInt64(SetupResultAddress, out var existedSize));
        Assert.Equal(0x1000ul, existedSize);

        WriteRequest(ReadbackAddress, 0x20, offset: 0xFF0);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        var readback = new byte[0x20];
        Assert.True(_ctx.Memory.TryRead(ReadbackAddress, readback));
        Assert.Equal(payload, readback[..2]);
        Assert.All(readback[2..], b => Assert.Equal(0, b));
    }

    [Fact]
    public void GetSetSync_BeforeSetup_ReturnMemoryNotReady()
    {
        WriteRequest(ReadbackAddress, 0x10, offset: 0);
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal(MemoryNotReady, Sync());
    }

    [Fact]
    public void GetAndSync_AfterSetup_Succeed()
    {
        Assert.Equal(0, Setup());
        WriteRequest(ReadbackAddress, 0x10, offset: 0);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        Assert.Equal(0, Sync());
    }

    // A title that is told "ready" for memory it has not set up in this session skips its setup, and the first load fails.
    [Fact]
    public void MemoryOfAnEarlierSession_IsNotReadyUntilItIsSetUpAgain()
    {
        Assert.Equal(0, Setup());
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, new byte[] { 1, 2, 3, 4 }));
        WriteRequest(PayloadAddress, 4, offset: 0x10);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));

        Assert.Equal(0, SaveDataExports.SaveDataTerminate(_ctx));
        WriteRequest(ReadbackAddress, 4, offset: 0x10);
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal(MemoryNotReady, Sync());

        Assert.Equal(0, Setup());
        Assert.True(_ctx.TryReadUInt64(SetupResultAddress, out var existedSize));
        Assert.Equal(MemorySize, existedSize);
        WriteRequest(ReadbackAddress, 4, offset: 0x10);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        var readback = new byte[4];
        Assert.True(_ctx.Memory.TryRead(ReadbackAddress, readback));
        Assert.Equal([1, 2, 3, 4], readback);
    }

    [Fact]
    public void Get_BackingFileRemovedAfterSetup_ReturnsMemoryNotReady()
    {
        Assert.Equal(0, Setup());
        Directory.Delete(_root, recursive: true);
        WriteRequest(ReadbackAddress, 0x10, offset: 0);
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
    }

    [Theory]
    [InlineData(MemorySize, 1ul)]
    [InlineData(0ul, MemorySize + 1)]
    [InlineData(ulong.MaxValue, 0x10ul)]
    public void Get_OutOfRange_ReturnsParameterError(ulong offset, ulong size)
    {
        Assert.Equal(0, Setup());
        WriteRequest(ReadbackAddress, size, offset);
        Assert.Equal(ParameterError, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
    }

    [Theory]
    [InlineData(MemorySize, 1ul)]
    [InlineData(0ul, MemorySize + 1)]
    [InlineData(ulong.MaxValue, 0x10ul)]
    public void Set_OutOfRange_ReturnsParameterError(ulong offset, ulong size)
    {
        Assert.Equal(0, Setup());
        WriteRequest(PayloadAddress, size, offset);
        Assert.Equal(ParameterError, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
    }

    // Set and Get carry the save's metadata next to its data; either may be absent.
    [Fact]
    public void SetThenGet_CarriesTheParamBlock()
    {
        Assert.Equal(0, Setup());
        var param = ParamBlock("Title", 7);
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, param));
        WriteRawRequest(data: 0, param: PayloadAddress);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal("Title", SaveDataStorage.ReadMetadata(Path.GetDirectoryName(MemoryPath)!).Title);

        FillWithCanary(LargeReadbackAddress, 0x540);
        WriteRawRequest(data: 0, param: LargeReadbackAddress);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        var readback = new byte[0x540];
        Assert.True(_ctx.Memory.TryRead(LargeReadbackAddress, readback));
        Assert.Equal(param[..0x504], readback[..0x504]);
        Assert.InRange(
            DateTimeOffset.UtcNow.ToUnixTimeSeconds() - BinaryPrimitives.ReadInt64LittleEndian(readback.AsSpan(0x508)), 0, 60);
        Assert.All(readback[0x530..], value => Assert.Equal(0xCC, value));
    }

    [Fact]
    public void Set_WritesEveryDataEntryOrNone()
    {
        Assert.Equal(0, Setup());
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, new byte[] { 1, 2, 3, 4 }));
        WriteData(0, PayloadAddress, 2, 0x10);
        WriteData(1, PayloadAddress + 2, 2, 0x20);
        WriteRawRequest(DataStructAddress, setCount: 2);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        var stored = File.ReadAllBytes(MemoryPath);
        Assert.Equal([1, 2], stored[0x10..0x12]);
        Assert.Equal([3, 4], stored[0x20..0x22]);

        WriteData(0, PayloadAddress + 2, 2, 0x10);
        WriteData(1, PayloadAddress, 2, MemorySize);
        WriteRawRequest(DataStructAddress, setCount: 2);
        Assert.Equal(ParameterError, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal(stored, File.ReadAllBytes(MemoryPath));
    }

    [Fact]
    public void Slots_AreSeparateSaves()
    {
        Assert.Equal(0, Setup());
        WriteRawRequest(data: 0, setSlot: 1);
        Assert.Equal(MemoryNotReady, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal(MemoryNotReady, Sync(slot: 1));
        Assert.Equal(0, Setup(slot: 1));
        Assert.True(_ctx.TryReadUInt64(SetupResultAddress, out var existedSize));
        Assert.Equal(0ul, existedSize);

        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, new byte[] { 9 }));
        WriteData(0, PayloadAddress, 1, 0);
        WriteRawRequest(DataStructAddress, setSlot: 1);
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory2(Invoke()));
        Assert.Equal(0, Sync(slot: 1));

        WriteData(0, ReadbackAddress, 1, 0);
        WriteRawRequest(DataStructAddress);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        Assert.True(_ctx.TryReadByte(ReadbackAddress, out var slot0));
        WriteRawRequest(DataStructAddress, getSlot: 1);
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
        Assert.True(_ctx.TryReadByte(ReadbackAddress, out var slot1));
        Assert.Equal((0, 9), (slot0, slot1));

        Assert.Equal(0, CountSaves());
        Assert.Equal(ParameterError, Setup(slot: 4));
        WriteRawRequest(DataStructAddress, getSlot: 4);
        Assert.Equal(ParameterError, SaveDataExports.SaveDataGetSaveDataMemory2(Invoke()));
    }

    [Fact]
    public void Setup_InitParam_AppliesOnlyToANewSave()
    {
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, ParamBlock("First", 1)));
        Assert.Equal(0, Setup(initParam: PayloadAddress));
        var slotDir = Path.GetDirectoryName(MemoryPath)!;
        Assert.Equal("First", SaveDataStorage.ReadMetadata(slotDir).Title);

        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, ParamBlock("Second", 2)));
        Assert.Equal(0, Setup(initParam: PayloadAddress));
        Assert.Equal("First", SaveDataStorage.ReadMetadata(slotDir).Title);
    }

    private static byte[] ParamBlock(string title, uint userParam)
    {
        var raw = new byte[0x530];
        System.Text.Encoding.ASCII.GetBytes(title).CopyTo(raw, 0);
        "Sub"u8.CopyTo(raw.AsSpan(0x80));
        "Detail"u8.CopyTo(raw.AsSpan(0x100));
        BinaryPrimitives.WriteUInt32LittleEndian(raw.AsSpan(0x500), userParam);
        return raw;
    }

    private void FillWithCanary(ulong address, int size)
    {
        var filler = new byte[size];
        Array.Fill(filler, (byte)0xCC);
        Assert.True(_ctx.Memory.TryWrite(address, filler));
    }

    private int CountSaves()
    {
        _ctx[CpuRegister.Rdi] = 0;
        _ctx[CpuRegister.Rsi] = ReadbackAddress;
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataCount(_ctx));
        Assert.True(_ctx.TryReadUInt32(ReadbackAddress, out var count));
        return (int)count;
    }

    // SceSaveDataMemoryData is 64 bytes: buffer, size, offset, reserved.
    private void WriteData(int index, ulong buffer, ulong size, ulong offset)
    {
        var data = new byte[0x40];
        BinaryPrimitives.WriteUInt64LittleEndian(data, buffer);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(0x08), size);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(0x10), offset);
        Assert.True(_ctx.Memory.TryWrite(DataStructAddress + (ulong)index * 0x40, data));
    }

    // Get has its slot where Set has the entry count, so one block serves both calls.
    private void WriteRawRequest(ulong data, ulong param = 0, uint setCount = 0, uint setSlot = 0, uint getSlot = 0)
    {
        var request = new byte[0x40];
        BinaryPrimitives.WriteInt32LittleEndian(request, UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(request.AsSpan(0x08), data);
        BinaryPrimitives.WriteUInt64LittleEndian(request.AsSpan(0x10), param);
        BinaryPrimitives.WriteUInt32LittleEndian(request.AsSpan(0x20), setCount | getSlot);
        BinaryPrimitives.WriteUInt32LittleEndian(request.AsSpan(0x24), setSlot);
        Assert.True(_ctx.Memory.TryWrite(RequestAddress, request));
    }

    [Fact]
    public void V1_SetupSetThenGet_RoundTripsWithDirectRegisterArgs()
    {
        _ctx[CpuRegister.Rdi] = unchecked((ulong)UserId);
        _ctx[CpuRegister.Rsi] = MemorySize;
        _ctx[CpuRegister.Rdx] = 0;
        Assert.Equal(0, SaveDataExports.SaveDataSetupSaveDataMemory(_ctx));

        var payload = new byte[] { 0xCA, 0xFE, 0xBA, 0xBE };
        Assert.True(_ctx.Memory.TryWrite(PayloadAddress, payload));

        _ctx[CpuRegister.Rdi] = unchecked((ulong)UserId);
        _ctx[CpuRegister.Rsi] = PayloadAddress;
        _ctx[CpuRegister.Rdx] = (ulong)payload.Length;
        _ctx[CpuRegister.Rcx] = 0x40;
        Assert.Equal(0, SaveDataExports.SaveDataSetSaveDataMemory(_ctx));

        _ctx[CpuRegister.Rdi] = unchecked((ulong)UserId);
        _ctx[CpuRegister.Rsi] = ReadbackAddress;
        _ctx[CpuRegister.Rdx] = (ulong)payload.Length;
        _ctx[CpuRegister.Rcx] = 0x40;
        Assert.Equal(0, SaveDataExports.SaveDataGetSaveDataMemory(_ctx));

        var readback = new byte[payload.Length];
        Assert.True(_ctx.Memory.TryRead(ReadbackAddress, readback));
        Assert.Equal(payload, readback);
    }

    [Fact]
    public void V1_Setup_ParamPointerWithNegativeLowDword_PersistsParam()
    {
        // Low 32 bits are 0x80000000, negative as an int: the pointer must not be read as a slot id.
        const ulong highBase = 0x1_8000_0000;
        var memory = new FakeCpuMemory(highBase, 0x1000);
        var ctx = new CpuContext(memory, Generation.Gen5);
        var raw = new byte[0x530];
        "Title"u8.CopyTo(raw.AsSpan(0x00));
        "Sub"u8.CopyTo(raw.AsSpan(0x80));
        "Detail"u8.CopyTo(raw.AsSpan(0x100));
        BinaryPrimitives.WriteUInt32LittleEndian(raw.AsSpan(0x500), 0xA5A5);
        Assert.True(memory.TryWrite(highBase, raw));

        ctx[CpuRegister.Rdi] = unchecked((ulong)UserId);
        ctx[CpuRegister.Rsi] = MemorySize;
        ctx[CpuRegister.Rdx] = highBase;
        Assert.Equal(0, SaveDataExports.SaveDataSetupSaveDataMemory(ctx));

        var metadata = SaveDataStorage.ReadMetadata(Path.GetDirectoryName(MemoryPath)!);
        Assert.Equal("Title", metadata.Title);
        Assert.Equal("Sub", metadata.SubTitle);
        Assert.Equal("Detail", metadata.Detail);
        Assert.Equal(0xA5A5u, metadata.UserParam);
    }

    [Fact]
    public void V1_Setup_UnmappedParamPointer_ReturnsMemoryFaultWithoutCreatingBackingFile()
    {
        _ctx[CpuRegister.Rdi] = unchecked((ulong)UserId);
        _ctx[CpuRegister.Rsi] = MemorySize;
        _ctx[CpuRegister.Rdx] = UnmappedAddress;
        Assert.Equal(
            (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT,
            SaveDataExports.SaveDataSetupSaveDataMemory(_ctx));
        Assert.False(File.Exists(MemoryPath));
    }

    private int Setup(
        ulong memorySize = MemorySize, ulong resultAddress = SetupResultAddress, uint slot = 0, ulong initParam = 0)
    {
        Span<byte> param = stackalloc byte[0x40];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param[0x04..], UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(param[0x08..], memorySize);
        BinaryPrimitives.WriteUInt64LittleEndian(param[0x18..], initParam);
        BinaryPrimitives.WriteUInt32LittleEndian(param[0x28..], slot);
        Assert.True(_ctx.Memory.TryWrite(SetupParamAddress, param));

        _ctx[CpuRegister.Rdi] = SetupParamAddress;
        _ctx[CpuRegister.Rsi] = resultAddress;
        return SaveDataExports.SaveDataSetupSaveDataMemory2(_ctx);
    }

    private int Sync(uint slot = 0)
    {
        Span<byte> param = stackalloc byte[0x28];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param, UserId);
        BinaryPrimitives.WriteUInt32LittleEndian(param[0x04..], slot);
        Assert.True(_ctx.Memory.TryWrite(SyncParamAddress, param));

        _ctx[CpuRegister.Rdi] = SyncParamAddress;
        return SaveDataExports.SaveDataSyncSaveDataMemory(_ctx);
    }

    private void WriteRequest(ulong bufAddress, ulong bufSize, ulong offset)
    {
        Span<byte> data = stackalloc byte[0x18];
        BinaryPrimitives.WriteUInt64LittleEndian(data, bufAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(data[0x08..], bufSize);
        BinaryPrimitives.WriteUInt64LittleEndian(data[0x10..], offset);
        Assert.True(_ctx.Memory.TryWrite(DataStructAddress, data));

        Span<byte> request = stackalloc byte[0x10];
        request.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(request, UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(request[0x08..], DataStructAddress);
        Assert.True(_ctx.Memory.TryWrite(RequestAddress, request));
    }

    private CpuContext Invoke()
    {
        _ctx[CpuRegister.Rdi] = RequestAddress;
        return _ctx;
    }
}
