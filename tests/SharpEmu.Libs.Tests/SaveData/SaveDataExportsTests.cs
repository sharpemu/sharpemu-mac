// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Text;
using SharpEmu.HLE;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Kernel;
using SharpEmu.Libs.SaveData;
using Xunit;

namespace SharpEmu.Libs.Tests.SaveData;

// Exercises the mount / event / param / delete exports end to end against a
// temp save root. Shares the environment-pinning collection so it never runs
// alongside other tests that mutate SHARPEMU_SAVEDATA_DIR.
[Collection("SaveDataMemoryState")]
public sealed class SaveDataExportsTests : IDisposable
{
    private const ulong Base = 0x2_0000_0000;
    private const int UserId = 0x1001;
    private const string TitleId = "SDEXPORTTEST";
    private const string MountPoint = "/savedata0";
    private const string DirName = "SAVE0000";

    private const ulong MountParam = Base + 0x100;
    private const ulong MountResult = Base + 0x200;
    private const ulong DirNamePtr = Base + 0x300;
    private const ulong MountPointStr = Base + 0x340;
    private const ulong EventOut = Base + 0x400;
    private const ulong ParamStruct = Base + 0x500;
    private const ulong ParamSize = 0x530;
    private const ulong DeleteParam = Base + 0xC00;
    private const ulong SyncParam = Base + 0xC80;
    private const ulong SetupParam = Base + 0xD00;
    private const ulong SetupResult = Base + 0xD80;
    private const ulong TransactionOut = Base + 0xE00;
    private const ulong StaleR8 = Base + 0xE08;
    private const ulong StaleR9 = Base + 0xE10;
    private const ulong PrepareParam = Base + 0xE20;
    private const ulong CommitParam = Base + 0xE60;
    private const ulong SecondMountParam = Base + 0xF00;
    private const ulong SecondMountResult = Base + 0xF80;
    private const ulong SecondDirNamePtr = Base + 0x1000;
    private const ulong MountInfo = Base + 0x1080;
    private const ulong SearchCond = Base + 0x1100;
    private const ulong SearchResult = Base + 0x1140;
    private const ulong SearchDirNames = Base + 0x1180;
    private const ulong SearchInfos = Base + 0x1200;
    private const ulong BackupParam = Base + 0x1300;
    private const ulong BackupTitleId = Base + 0x1380;
    private const ulong BackupDirName = Base + 0x13C0;
    private const ulong GotSize = Base + 0x1400;
    private const ulong StatPath = Base + 0x3000;
    private const ulong StatResult = Base + 0x3200;
    private const ulong AprPath = Base + 0x5000;
    private const ulong AprList = Base + 0x5200;
    private const ulong AprId = Base + 0x5210;
    private const ulong AprSize = Base + 0x5220;
    private const ulong AprErrorIndex = Base + 0x5230;
    private const ulong AprSubmission = Base + 0x5240;
    private const ulong AprOutcome = Base + 0x5250;
    private const ulong AprBuffer = Base + 0x5300;
    private const ulong AprStack = Base + 0x5800;
    private const ulong AprDestination = Base + 0x5A00;
    private const ulong Unmapped = Base + 0x2_0000;

    private const int NotFound = unchecked((int)0x809F0008);
    private const int NoEvent = unchecked((int)0x809F0008);
    private const int ParameterError = unchecked((int)0x809F0000);
    private const int MemoryFault = (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT;
    private const int MountBusy = unchecked((int)0x809F0003);
    private const int ResourceBusy = unchecked((int)0x809F001B);
    private const int InternalError = unchecked((int)0x809F000B);
    private const uint MountModeCreate = 1u << 2;
    private const string BackupTitle = "PPSA10067";
    private const string BackupDirectory = "SLOT_WITH_32_CHARACTERS_12345678";

    private readonly FakeCpuMemory _memory = new(Base, 0x10000);
    private readonly CpuContext _ctx;
    private readonly string _root;
    private readonly string? _previousRoot;

    public SaveDataExportsTests()
    {
        _ctx = new CpuContext(_memory, Generation.Gen5);
        _root = Path.Combine(Path.GetTempPath(), $"sharpemu-sdexport-{Guid.NewGuid():N}");
        _previousRoot = Environment.GetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR");
        Environment.SetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR", _root);
        SaveDataExports.ConfigureApplicationInfo(TitleId);
    }

    public void Dispose()
    {
        SaveDataExports.ConfigureApplicationInfo(null);
        Environment.SetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR", _previousRoot);
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private string SlotDir => Path.Combine(_root, TitleId, DirName);

    private string UndoRoot => Path.Combine(_root, TitleId, SaveDataStorage.UndoFolder);

    private void WriteAscii(ulong address, string value)
    {
        var bytes = new byte[value.Length + 1];
        Encoding.ASCII.GetBytes(value).CopyTo(bytes, 0);
        Assert.True(_memory.TryWrite(address, bytes));
    }

    private CpuContext Reg(ulong rdi = 0, ulong rsi = 0, ulong rdx = 0, ulong rcx = 0)
    {
        _ctx[CpuRegister.Rdi] = rdi;
        _ctx[CpuRegister.Rsi] = rsi;
        _ctx[CpuRegister.Rdx] = rdx;
        _ctx[CpuRegister.Rcx] = rcx;
        return _ctx;
    }

    private int Mount(
        uint mountMode = MountModeCreate,
        string dirName = DirName,
        ulong mountParam = MountParam,
        ulong mountResult = MountResult,
        ulong dirNamePointer = DirNamePtr,
        ulong blocks = 48,
        int userId = UserId)
    {
        WriteAscii(dirNamePointer, dirName);
        Span<byte> param = stackalloc byte[0x30];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param, userId);
        BinaryPrimitives.WriteUInt64LittleEndian(param[0x08..], dirNamePointer);
        BinaryPrimitives.WriteUInt64LittleEndian(param[0x10..], blocks);
        BinaryPrimitives.WriteUInt32LittleEndian(param[0x20..], mountMode);
        Assert.True(_memory.TryWrite(mountParam, param));
        return SaveDataExports.SaveDataMount3(Reg(rdi: mountParam, rsi: mountResult));
    }

    [Fact]
    public void GetEventResult_WhenNoEvents_ReportsNoEvent()
    {
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Fact]
    public void GetEventResult_NullOut_ReturnsParameterError()
    {
        Assert.Equal(ParameterError, SaveDataExports.SaveDataGetEventResult(Reg(rsi: 0)));
    }

    [Fact]
    public void Backup_QueuesCompleteBackupEndEvent_ThenDrains()
    {
        WriteAscii(BackupTitleId, BackupTitle);
        WriteAscii(BackupDirName, BackupDirectory);
        WriteBackupParam(BackupTitleId, BackupDirName);

        Assert.Equal(0, SaveDataExports.SaveDataBackup(Reg(rdi: BackupParam)));

        var initialized = new byte[0x70];
        Array.Fill(initialized, (byte)0xCC);
        Assert.True(_memory.TryWrite(EventOut, initialized));
        Assert.Equal(0, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));

        var ev = new byte[0x70];
        Assert.True(_memory.TryRead(EventOut, ev));
        Assert.Equal(2u, BinaryPrimitives.ReadUInt32LittleEndian(ev));
        Assert.Equal(0, BinaryPrimitives.ReadInt32LittleEndian(ev.AsSpan(0x04)));
        Assert.Equal(UserId, BinaryPrimitives.ReadInt32LittleEndian(ev.AsSpan(0x08)));
        Assert.Equal(BackupTitle, Encoding.ASCII.GetString(ev, 0x10, 0x10).TrimEnd('\0'));
        Assert.Equal(BackupDirectory, Encoding.ASCII.GetString(ev, 0x20, 0x20).TrimEnd('\0'));
        Assert.All(ev[0x1A..0x20], value => Assert.Equal((byte)0, value));
        Assert.All(ev[0x40..0x68], value => Assert.Equal((byte)0, value));
        Assert.All(ev[0x68..0x70], value => Assert.Equal((byte)0xCC, value));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Fact]
    public void Backup_NullParameterOrDirectory_ReturnsParameterWithoutEvent()
    {
        Assert.Equal(ParameterError, SaveDataExports.SaveDataBackup(Reg(rdi: 0)));

        WriteBackupParam(titleIdAddress: 0, dirNameAddress: 0);
        Assert.Equal(ParameterError, SaveDataExports.SaveDataBackup(Reg(rdi: BackupParam)));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Backup_InvalidNestedPointer_ReturnsMemoryFaultWithoutEvent(bool invalidTitle)
    {
        WriteAscii(BackupTitleId, BackupTitle);
        WriteAscii(BackupDirName, BackupDirectory);
        WriteBackupParam(
            invalidTitle ? Unmapped : BackupTitleId,
            invalidTitle ? BackupDirName : Unmapped);

        Assert.Equal(MemoryFault, SaveDataExports.SaveDataBackup(Reg(rdi: BackupParam)));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Fact]
    public void Backup_InvalidStructurePointer_ReturnsMemoryFaultWithoutEvent()
    {
        Assert.Equal(MemoryFault, SaveDataExports.SaveDataBackup(Reg(rdi: Unmapped)));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Fact]
    public void SyncSaveDataMemory_PostsSyncEndEvent_DrainedOnce()
    {
        // Setup the memory blob so sync succeeds.
        Span<byte> setup = stackalloc byte[0x10];
        setup.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(setup[0x04..], UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(setup[0x08..], 0x1000);
        Assert.True(_memory.TryWrite(SetupParam, setup));
        Assert.Equal(0, SaveDataExports.SaveDataSetupSaveDataMemory2(Reg(rdi: SetupParam, rdx: SetupResult)));

        Span<byte> sync = stackalloc byte[0x10];
        sync.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(sync, UserId);
        Assert.True(_memory.TryWrite(SyncParam, sync));
        Assert.Equal(0, SaveDataExports.SaveDataSyncSaveDataMemory(Reg(rdi: SyncParam)));

        // The queued SAVE_DATA_MEMORY_SYNC_END (type 3) event is delivered once.
        Assert.Equal(0, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
        Assert.True(_ctx.TryReadUInt32(EventOut + 0x00, out var type));
        Assert.Equal(3u, type);
        Assert.True(_ctx.TryReadInt32(EventOut + 0x04, out var errorCode));
        Assert.Equal(0, errorCode);

        var ev = new byte[0x68];
        Assert.True(_memory.TryRead(EventOut, ev));
        Assert.Equal(TitleId[..10], Encoding.ASCII.GetString(ev, 0x10, 0x10).TrimEnd('\0'));
        Assert.Equal("sce_sdmemory", Encoding.ASCII.GetString(ev, 0x20, 0x20).TrimEnd('\0'));

        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    private int ConvertSlot(string source, string destination)
    {
        WriteAscii(DirNamePtr, source);
        WriteAscii(SecondDirNamePtr, destination);
        var ctx = Reg(rdi: DeleteParam);
        Assert.True(ctx.TryWriteUInt32(DeleteParam, UserId));
        Assert.True(ctx.TryWriteUInt64(DeleteParam + 0x08, DirNamePtr));
        Assert.True(ctx.TryWriteUInt64(DeleteParam + 0x10, SecondDirNamePtr));
        Assert.True(ctx.TryWriteUInt64(DeleteParam + 0x18, 128));
        return SaveDataExports.SaveDataConvert(ctx);
    }

    [Theory]
    [InlineData("sce_sdmemory1", DirName)]
    [InlineData("sce_sdmemory2", DirName)]
    [InlineData("sce_sdmemory3", DirName)]
    [InlineData(DirName, "sce_sdmemory1")]
    [InlineData(DirName, "sce_sdmemory2")]
    [InlineData(DirName, "sce_sdmemory3")]
    public void Convert_RejectsNumberedMemorySlots(string source, string destination)
    {
        var titleRoot = Path.GetDirectoryName(SlotDir)!;
        var sourcePath = Path.Combine(titleRoot, source);
        SaveDataStorage.WriteMetadata(sourcePath, new SaveDataMetadata { Blocks = 48 });

        Assert.Equal(ParameterError, ConvertSlot(source, destination));
        Assert.Equal(48ul, SaveDataStorage.ReadMetadata(sourcePath).Blocks);
        Assert.False(Directory.Exists(Path.Combine(titleRoot, destination)));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Theory]
    [InlineData("sce_sdmemory.", NoEvent)]
    [InlineData("ScE_SdMeMoRy1...", NoEvent)]
    [InlineData("sce_sdmemory2.", NoEvent)]
    [InlineData("sce_sdmemory3..", NoEvent)]
    [InlineData("sce_sdmemory1 ", ParameterError)]
    [InlineData("sce_sdmemory2. . ", ParameterError)]
    public void Convert_ChecksReservedSlotAliasesBeforeSourceLookup(string name, int expectedOnUnix)
    {
        var expected = OperatingSystem.IsWindows() ? ParameterError : expectedOnUnix;
        var results = (ConvertSlot(name, DirName), ConvertSlot(DirName, name));
        Assert.Equal((expected, expected), results);
    }

    // Titles mount as usual after "not found" or "no need to convert"; any other result is their save error path.
    [Theory]
    [InlineData("sce_sdmemory4")]
    [InlineData("ordinary.slot")]
    public void Convert_ReportsNotFoundThenNoNeedToConvert(string renamed)
    {
        const int NoNeedConvert = unchecked((int)0x809F001E);
        WriteAscii(SecondDirNamePtr, DirName);
        Span<byte> convert = stackalloc byte[0x38];
        convert.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(convert, UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(convert[0x08..], SecondDirNamePtr);
        Assert.True(_memory.TryWrite(DeleteParam, convert));

        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x18, 48));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        Assert.Equal(0, Mount());
        Assert.Equal(unchecked((int)0x809F0003), SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rsi: MountPointStr)));
        Assert.Equal(NoNeedConvert, SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        WriteAscii(DirNamePtr, renamed);
        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x10, DirNamePtr));
        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x18, 128));
        var collision = Path.Combine(Path.GetDirectoryName(SlotDir)!, renamed);
        File.WriteAllText(collision, "occupied");
        Assert.Equal(0, SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        Assert.Equal(0, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
        Assert.Equal(48ul, SaveDataStorage.ReadMetadata(SlotDir).Blocks);
        Assert.Equal("occupied", File.ReadAllText(collision));
        File.Delete(collision);
        Assert.Equal(0, SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        Assert.Equal(0, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
        Assert.True(Reg().TryReadUInt32(EventOut, out var type));
        Assert.Equal(5u, type);
        var name = new byte[32];
        Assert.True(_memory.TryRead(EventOut + 0x20, name));
        Assert.Equal(renamed, Encoding.ASCII.GetString(name).TrimEnd('\0'));
        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x08, DirNamePtr));
        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x10, 0));
        Assert.Equal(NoNeedConvert, SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        Assert.True(Reg().TryWriteUInt64(DeleteParam + 0x18, 64));
        Assert.Equal(unchecked((int)0x809F0020), SaveDataExports.SaveDataConvert(Reg(rdi: DeleteParam)));
        Assert.Equal(ParameterError, SaveDataExports.SaveDataConvert(Reg(rdi: 0)));
    }

    [Fact]
    public void Cancel_ReleasesAPreparedResourceAndRejectsAnUnknownOne()
    {
        const int ResourceInvalid = unchecked((int)0x809F001C);
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        Assert.True(resource > 0);

        Assert.Equal(0, SaveDataExports.SaveDataCancel(Reg(rdi: (ulong)resource)));
        Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: (ulong)resource)));
        Assert.Equal(ResourceInvalid, SaveDataExports.SaveDataCancel(Reg(rdi: (ulong)resource)));
    }

    [Fact]
    public void Mount_CreatesSlotDirectory_AndReportsMounted()
    {
        Assert.Equal(0, Mount());
        Assert.True(Directory.Exists(SlotDir));

        Assert.Equal(0, SaveDataExports.SaveDataIsMounted(Reg(rsi: EventOut)));
        Assert.True(_ctx.TryReadUInt32(EventOut, out var mounted));
        Assert.Equal(1u, mounted);
    }

    [Fact]
    public void GetMountInfo_ReportsBlockCapacityAndRemainingBlocks()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        File.WriteAllBytes(Path.Combine(SlotDir, "payload.bin"), new byte[65537]);

        Assert.Equal(
            0,
            SaveDataExports.SaveDataGetMountInfo(
                Reg(rdi: MountPointStr, rsi: MountInfo)));
        Assert.True(_ctx.TryReadUInt64(MountInfo, out var blocks));
        Assert.True(_ctx.TryReadUInt64(MountInfo + 0x08, out var freeBlocks));
        Assert.Equal(48UL, blocks);
        Assert.Equal(46UL, freeBlocks);
    }

    [Fact]
    public void GetMountInfo_WritesOnlyTheGuestStructure()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        Span<byte> sentinel = stackalloc byte[0x10];
        sentinel.Fill(0xCD);
        Assert.True(_memory.TryWrite(MountInfo + 0x30, sentinel));

        Assert.Equal(
            0,
            SaveDataExports.SaveDataGetMountInfo(
                Reg(rdi: MountPointStr, rsi: MountInfo)));

        Span<byte> after = stackalloc byte[0x10];
        Assert.True(_memory.TryRead(MountInfo + 0x30, after));
        Assert.True(after.SequenceEqual(sentinel));
    }

    [Fact]
    public void DirNameSearch_ReportsBlockCapacityAndRemainingBlocks()
    {
        Directory.CreateDirectory(SlotDir);
        File.WriteAllBytes(Path.Combine(SlotDir, "payload.bin"), new byte[65537]);

        Span<byte> cond = stackalloc byte[0x40];
        cond.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(cond, UserId);
        Assert.True(_memory.TryWrite(SearchCond, cond));

        Span<byte> result = stackalloc byte[0x40];
        result.Clear();
        BinaryPrimitives.WriteUInt64LittleEndian(result[0x08..], SearchDirNames);
        BinaryPrimitives.WriteUInt32LittleEndian(result[0x10..], 1);
        BinaryPrimitives.WriteUInt64LittleEndian(result[0x20..], SearchInfos);
        Assert.True(_memory.TryWrite(SearchResult, result));

        Assert.Equal(
            0,
            SaveDataExports.SaveDataDirNameSearch(
                Reg(rdi: SearchCond, rsi: SearchResult)));
        Assert.True(_ctx.TryReadUInt64(SearchInfos, out var blocks));
        Assert.True(_ctx.TryReadUInt64(SearchInfos + 0x08, out var freeBlocks));
        Assert.Equal(48UL, blocks);
        Assert.Equal(46UL, freeBlocks);
    }

    [Fact]
    public void Umount_RemovesMountTracking()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rsi: MountPointStr)));

        Assert.Equal(0, SaveDataExports.SaveDataIsMounted(Reg(rsi: EventOut)));
        Assert.True(_ctx.TryReadUInt32(EventOut, out var mounted));
        Assert.Equal(0u, mounted);
    }

    [Fact]
    public void Mount_UsesDistinctSlotsForConcurrentDirectories()
    {
        Assert.Equal(0, Mount());
        Assert.Equal(
            0,
            Mount(
                dirName: "SAVE0001",
                mountParam: SecondMountParam,
                mountResult: SecondMountResult,
                dirNamePointer: SecondDirNamePtr));

        var first = new byte[16];
        var second = new byte[16];
        Assert.True(_memory.TryRead(MountResult, first));
        Assert.True(_memory.TryRead(SecondMountResult, second));
        Assert.Equal(MountPoint, Encoding.ASCII.GetString(first).TrimEnd('\0'));
        Assert.Equal("/savedata1", Encoding.ASCII.GetString(second).TrimEnd('\0'));
    }

    [Fact]
    public void Mount_CreateOfExistingSlotReturnsExistsEvenWhileMounted()
    {
        const int Exists = unchecked((int)0x809F0007);
        Assert.Equal(0, Mount(mountMode: MountModeCreate));
        try
        {
            Assert.Equal(Exists, Mount(mountMode: MountModeCreate, mountResult: SecondMountResult));
        }
        finally
        {
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
        Assert.Equal(Exists, Mount(mountMode: MountModeCreate));
    }

    [Fact]
    public void Mount_CaseVariantIsBusyAndOriginalMountRemainsWritable()
    {
        Assert.Equal(0, Mount());
        var second = Mount(mountMode: 1, dirName: DirName.ToLowerInvariant(), mountResult: SecondMountResult);
        try
        {
            Assert.Equal(MountBusy, second);
            WriteAscii(ParamStruct, "Original mount");
            Assert.Equal(0, SaveDataExports.SaveDataSetParam(Reg(rdi: MountResult, rdx: ParamStruct, rcx: ParamSize)));
            Assert.Equal("Original mount", SaveDataStorage.ReadMetadata(SlotDir).Title);
        }
        finally
        {
            if (second == 0) Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(SecondMountResult)));
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
    }

    private int TransferMount(string title, string dirName, ulong request = SecondMountParam,
        ulong result = SecondMountResult, ICpuMemory? memory = null)
    {
        var ctx = new CpuContext(memory ?? _memory, Generation.Gen5);
        WriteAscii(request + 0x20, title);
        WriteAscii(request + 0x40, dirName);
        Assert.True(ctx.TryWriteUInt32(request, UserId));
        Assert.True(ctx.TryWriteUInt64(request + 0x08, request + 0x20));
        Assert.True(ctx.TryWriteUInt64(request + 0x10, request + 0x40));
        ctx[CpuRegister.Rdi] = request;
        ctx[CpuRegister.Rsi] = result;
        return SaveDataExports.SaveDataTransferringMount(ctx);
    }

    private void CheckTransferMountAdmission()
    {
        Directory.CreateDirectory(Path.Combine(_root, BackupTitle, DirName));
        var distinctName = DirName.ToLowerInvariant();
        Directory.CreateDirectory(Path.Combine(_root, BackupTitle, distinctName));

        Assert.Equal(0, TransferMount(BackupTitle, distinctName));
        Assert.Equal(0, SaveDataExports.SaveDataGetMountInfo(Reg(SecondMountResult, MountInfo)));
        Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(SecondMountResult)));

        var duplicate = TransferMount(BackupTitle, DirName);
        if (duplicate == 0) Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(SecondMountResult)));
        Assert.Equal(MountBusy, duplicate);
    }

    [Fact]
    public void TransferringMount_ChecksLiveGuestNameAcrossTitles()
    {
        Assert.Equal(0, Mount());
        try
        {
            CheckTransferMountAdmission();
        }
        finally
        {
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }

        Assert.Equal(0, TransferMount(BackupTitle, DirName));
        Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(SecondMountResult)));
    }

    [Fact]
    public async Task TransferringMount_ChecksReservedGuestNameAcrossTitles()
    {
        const string sourceTitle = "SOURCE";
        Directory.CreateDirectory(Path.Combine(_root, sourceTitle, DirName));
        using var release = new ManualResetEventSlim();
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var memory = new PausedMemoryAccess(_memory, MountResult, entered, release);
        var first = Task.Factory.StartNew(() => TransferMount(sourceTitle, DirName, MountParam, MountResult, memory),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            // The mount point is reserved when the export writes its result, before publication.
            await entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            CheckTransferMountAdmission();
        }
        finally
        {
            release.Set();
            Assert.Equal(0, await first);
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
    }

    [Fact]
    public void SetParam_ThenGetParam_RoundTripsThroughMetadata()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);

        Span<byte> param = stackalloc byte[0x530];
        param.Clear();
        Encoding.ASCII.GetBytes("My Save").CopyTo(param);                 // +0x00 title
        Encoding.ASCII.GetBytes("Biome 2").CopyTo(param[0x80..]);         // +0x80 subtitle
        Encoding.ASCII.GetBytes("2h 30m").CopyTo(param[0x100..]);         // +0x100 detail
        BinaryPrimitives.WriteUInt32LittleEndian(param[0x500..], 7);      // +0x500 userParam
        Assert.True(_memory.TryWrite(ParamStruct, param));
        Assert.Equal(0, SaveDataExports.SaveDataSetParam(Reg(rdi: MountPointStr, rdx: ParamStruct, rcx: ParamSize)));

        Assert.True(File.Exists(SaveDataStorage.ParamPath(SlotDir)));
        var meta = SaveDataStorage.ReadMetadata(SlotDir);
        Assert.Equal("My Save", meta.Title);
        Assert.Equal("Biome 2", meta.SubTitle);
        Assert.Equal("2h 30m", meta.Detail);
        Assert.Equal(7u, meta.UserParam);

        // Read it back through the export into a fresh buffer.
        Span<byte> zero = stackalloc byte[0x530];
        zero.Clear();
        Assert.True(_memory.TryWrite(ParamStruct, zero));
        Assert.Equal(0, SaveDataExports.SaveDataGetParam(Reg(rdi: MountPointStr, rdx: ParamStruct, rcx: ParamSize)));
        var title = new byte[7];
        Assert.True(_memory.TryRead(ParamStruct, title));
        Assert.Equal("My Save", Encoding.ASCII.GetString(title));
    }

    // A game may set one field at a time; the other fields keep their values.
    [Fact]
    public void SetParam_OneField_KeepsTheOthers()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);

        Assert.Equal(0, SetText(1, "Title", 0x80));
        Assert.Equal(0, SetText(2, "Subtitle", 0x80));
        Assert.Equal(0, SetText(3, "Detail", 0x400));
        Assert.True(_ctx.TryWriteUInt32(ParamStruct, 7));
        Assert.Equal(0, SaveDataExports.SaveDataSetParam(Reg(MountPointStr, 4, ParamStruct, 4)));

        var meta = SaveDataStorage.ReadMetadata(SlotDir);
        Assert.Equal(("Title", "Subtitle", "Detail", 7u), (meta.Title, meta.SubTitle, meta.Detail, meta.UserParam));

        // The size bounds a text without a terminator.
        Assert.Equal(0, SetText(1, "Longer", 4));
        Assert.Equal("Long", SaveDataStorage.ReadMetadata(SlotDir).Title);
    }

    [Fact]
    public void Texts_AreUtf8AndEndAtAWholeCharacter()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);

        byte[] TitleOf(string text)
        {
            var param = new byte[0x530];
            Encoding.UTF8.GetBytes(text).CopyTo(param, 0);
            Assert.True(_memory.TryWrite(ParamStruct, param));
            Assert.Equal(0, SaveDataExports.SaveDataSetParam(Reg(rdi: MountPointStr, rdx: ParamStruct, rcx: ParamSize)));
            Assert.True(_memory.TryWrite(ParamStruct, new byte[0x530]));
            Assert.Equal(0, SaveDataExports.SaveDataGetParam(Reg(rdi: MountPointStr, rdx: ParamStruct, rcx: ParamSize)));
            var title = new byte[0x80];
            Assert.True(_memory.TryRead(ParamStruct, title));
            return title;
        }

        const string text = "Zapis gry: Żółw 第1章 😀";
        Assert.Equal(Encoding.UTF8.GetBytes(text), TitleOf(text)[..Encoding.UTF8.GetByteCount(text)]);
        Assert.Equal(text, SaveDataStorage.ReadMetadata(SlotDir).Title);

        // 126 bytes of letters leave one byte before the terminator: the three-byte character goes whole.
        SaveDataStorage.WriteMetadata(SlotDir, SaveDataStorage.ReadMetadata(SlotDir) with { Title = new string('a', 126) + "章" });
        var full = SaveDataExports.BuildSaveParam(SlotDir, DirName, DateTime.UnixEpoch);
        Assert.Equal((byte)'a', full[125]);
        Assert.Equal(new byte[] { 0, 0 }, full[126..128]);
    }

    private int SetText(ulong type, string text, ulong size)
    {
        Assert.True(_memory.TryWrite(ParamStruct, new byte[0x530]));
        WriteAscii(ParamStruct, text);
        return SaveDataExports.SaveDataSetParam(Reg(MountPointStr, type, ParamStruct, size));
    }

    [Theory]
    [InlineData(0ul, 0x530ul, 0x530)]
    [InlineData(1ul, 0x80ul, 6)]
    [InlineData(1ul, 3ul, 3)]
    [InlineData(2ul, 0x80ul, 9)]
    [InlineData(3ul, 0x400ul, 7)]
    [InlineData(4ul, 4ul, 4)]
    [InlineData(5ul, 8ul, 8)]
    public void GetParam_WritesOnlyTheRequestedField(ulong type, ulong size, int written)
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        SaveDataStorage.WriteMetadata(SlotDir,
            new SaveDataMetadata { Title = "Title", SubTitle = "Subtitle", Detail = "Detail", UserParam = 7 });

        var filler = new byte[0x540];
        Array.Fill(filler, (byte)0xCC);
        Assert.True(_memory.TryWrite(ParamStruct, filler));
        _ctx[CpuRegister.R8] = GotSize;
        Assert.Equal(0, SaveDataExports.SaveDataGetParam(Reg(MountPointStr, type, ParamStruct, size)));

        Assert.True(_ctx.TryReadUInt64(GotSize, out var got));
        Assert.Equal((ulong)written, got);
        var buffer = new byte[filler.Length];
        Assert.True(_memory.TryRead(ParamStruct, buffer));
        Assert.All(buffer[written..], value => Assert.Equal(0xCC, value));
        switch (type)
        {
            case 1: Assert.Equal(size == 3 ? "Ti\0" : "Title\0", Encoding.ASCII.GetString(buffer, 0, written)); break;
            case 2: Assert.Equal("Subtitle\0", Encoding.ASCII.GetString(buffer, 0, written)); break;
            case 3: Assert.Equal("Detail\0", Encoding.ASCII.GetString(buffer, 0, written)); break;
            case 4: Assert.Equal(7u, BinaryPrimitives.ReadUInt32LittleEndian(buffer)); break;
            case 5: Assert.InRange(DateTimeOffset.UtcNow.ToUnixTimeSeconds() - BinaryPrimitives.ReadInt64LittleEndian(buffer), 0, 60); break;
        }
    }

    [Theory]
    [InlineData(0ul, 0x52Ful)]
    [InlineData(1ul, 0ul)]
    [InlineData(4ul, 3ul)]
    [InlineData(6ul, 0x530ul)]
    public void GetAndSetParam_BadTypeOrShortBuffer_ReturnParameter(ulong type, ulong size)
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        _ctx[CpuRegister.R8] = 0;
        Assert.Equal(ParameterError, SaveDataExports.SaveDataGetParam(Reg(MountPointStr, type, ParamStruct, size)));
        Assert.Equal(ParameterError, SaveDataExports.SaveDataSetParam(Reg(MountPointStr, type, ParamStruct, size)));
    }

    // SceSaveDataIcon.dataSize is a size_t; a game reads all eight bytes.
    [Fact]
    public void LoadIcon_WritesTheWholeDataSize()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        Directory.CreateDirectory(Path.GetDirectoryName(SaveDataStorage.IconPath(SlotDir))!);
        File.WriteAllBytes(SaveDataStorage.IconPath(SlotDir), new byte[5]);

        Assert.True(_ctx.TryWriteUInt64(MountInfo, ParamStruct));
        Assert.True(_ctx.TryWriteUInt64(MountInfo + 0x08, 0x100));
        Assert.True(_ctx.TryWriteUInt64(MountInfo + 0x10, ulong.MaxValue));
        Assert.Equal(0, SaveDataExports.SaveDataLoadIcon(Reg(MountPointStr, MountInfo)));
        Assert.True(_ctx.TryReadUInt64(MountInfo + 0x10, out var dataSize));
        Assert.Equal(5ul, dataSize);
    }

    [Fact]
    public void GetProgress_WritesOneFloat()
    {
        Assert.True(_ctx.TryWriteUInt64(EventOut, ulong.MaxValue));
        Assert.Equal(0, SaveDataExports.SaveDataGetProgress(Reg(EventOut)));
        Assert.True(_ctx.TryReadUInt64(EventOut, out var written));
        Assert.Equal(0xFFFFFFFF_00000000ul | BitConverter.SingleToUInt32Bits(1f), written);
    }

    [Fact]
    public void SetParam_WithoutMount_ReturnsNotMounted()
    {
        WriteAscii(MountPointStr, "/notmounted");
        Assert.True(_memory.TryWrite(ParamStruct, new byte[0x530]));
        Assert.Equal(
            unchecked((int)0x809F0004),
            SaveDataExports.SaveDataSetParam(Reg(rdi: MountPointStr, rdx: ParamStruct, rcx: ParamSize)));
    }

    // The delete parameter: user id, then the title id (null: this title) and the directory name.
    private int Delete(string dirName, string? titleId = null, bool delete5 = false, Generation generation = Generation.Gen5)
    {
        WriteAscii(DirNamePtr, dirName);
        if (titleId is not null)
        {
            WriteAscii(BackupTitleId, titleId);
        }

        Span<byte> del = stackalloc byte[0x18];
        del.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(del, UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(del[0x08..], titleId is null ? 0 : BackupTitleId);
        BinaryPrimitives.WriteUInt64LittleEndian(del[0x10..], DirNamePtr);
        Assert.True(_memory.TryWrite(DeleteParam, del));
        var ctx = new CpuContext(_memory, generation);
        ctx[CpuRegister.Rdi] = DeleteParam;
        return delete5 ? SaveDataExports.SaveDataDelete5(ctx) : SaveDataExports.SaveDataDelete(ctx);
    }

    [Theory]
    [InlineData(false, DirName)]
    [InlineData(true, DirName)]
    [InlineData(false, "save0000")]
    [InlineData(true, "save0000")]
    public void Delete_PreservesMountedSlotUntilUnmount(bool delete5, string requestedName)
    {
        Assert.Equal(0, Mount());
        var payload = Path.Combine(SlotDir, "progress");
        File.WriteAllText(payload, "checkpoint");

        var result = Delete(requestedName, delete5: delete5);
        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, SaveDataExports.SaveDataGetMountInfo(Reg(rdi: MountPointStr, rsi: MountInfo)));
        Assert.Equal((MountBusy, true), (result, File.Exists(payload)));
        Assert.Equal("checkpoint", File.ReadAllText(payload));

        Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(rdi: MountPointStr)));
        Assert.Equal(0, Delete(DirName, delete5: delete5));
        Assert.False(Directory.Exists(SlotDir));
    }

    [Theory]
    [InlineData(Generation.Gen4, false)]
    [InlineData(Generation.Gen5, false)]
    [InlineData(Generation.Gen5, true)]
    public void Delete_ImportedFileAtSlotNameReturnsMissingSlotResult(Generation generation, bool delete5)
    {
        var legacyRoot = Path.Combine(_root, "old-profile");
        var legacyTitle = Directory.CreateDirectory(Path.Combine(legacyRoot, TitleId));
        File.WriteAllText(Path.Combine(legacyTitle.FullName, DirName), "ordinary host file");
        SaveDataStorage.MigrateLegacyLayout(_root, legacyRoot);
        Assert.True(File.Exists(SlotDir));
        Assert.Null(SaveDataExports.DescribeDialogSlot(UserId, TitleId, DirName));

        var result = Delete(DirName, delete5: delete5, generation: generation);

        Assert.Equal("ordinary host file", File.ReadAllText(SlotDir));
        Assert.Equal(NotFound, result);
    }

    [Fact]
    public void Delete_MissingSlot_ReturnsNotFound()
    {
        Assert.Equal(NotFound, Delete("NOSUCHSLOT"));
    }

    [Fact]
    public void Delete_RemovesTheSlotDirectory()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(rdi: MountPointStr)));
        Assert.True(Directory.Exists(SlotDir));

        Assert.Equal(0, Delete(DirName));
        Assert.False(Directory.Exists(SlotDir));
        Assert.Equal(NotFound, Delete(DirName, delete5: true));
        Assert.Equal(NotFound, Delete(DirName, generation: Generation.Gen4));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Delete_MemorySlotIsBusyUntilItsOwnerCloses(bool resetApplication)
    {
        const string slot = "sce_sdmemory";
        var path = Path.Combine(_root, TitleId, slot, "memory.dat");
        Assert.True(_ctx.TryWriteUInt32(SetupParam + 4, UserId));
        Assert.True(_ctx.TryWriteUInt64(SetupParam + 8, 4096));
        Assert.Equal(0, SaveDataExports.SaveDataSetupSaveDataMemory2(Reg(rdi: SetupParam)));

        var result = Delete(slot);
        Assert.Equal((MountBusy, true), (result, File.Exists(path)));
        Assert.Equal(4096, new FileInfo(path).Length);

        if (resetApplication) SaveDataExports.ConfigureApplicationInfo(TitleId);
        Assert.Equal(0, Mount());
        try
        {
            if (!resetApplication) Assert.Equal(0, SaveDataExports.SaveDataTerminate(Reg()));
            Assert.Equal(MountBusy, Delete(DirName));
            Assert.Equal(0, Delete(slot));
            Assert.False(File.Exists(path));
        }
        finally
        {
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
    }

    [Fact]
    public void Delete_HostSpellingOfMountedSlotPreservesPayload()
    {
        if (!OperatingSystem.IsWindows()) return;

        Assert.Equal(0, Mount(dirName: "SLOT."));
        try
        {
            var path = Directory.GetDirectories(Path.Combine(_root, TitleId)).Single();
            var name = Path.GetFileName(path);
            Assert.Equal("SLOT", name);
            var payload = Path.Combine(path, "progress");
            File.WriteAllText(payload, "checkpoint");

            var slot = Assert.IsType<SaveDataDialogSlot>(SaveDataExports.DescribeDialogSlot(UserId, TitleId, name));
            Assert.True(SaveDataExports.IsDialogSlotMounted(slot));
            Assert.Equal(MountBusy, Delete(name));
            Assert.Equal(MountBusy, Delete(name.ToLowerInvariant(), delete5: true));
            Assert.False(SaveDataExports.TryDeleteDialogSlot(slot));
            Assert.Equal("checkpoint", File.ReadAllText(payload));
            Assert.Equal(0, SaveDataExports.SaveDataGetMountInfo(Reg(MountResult, MountInfo)));
        }
        finally
        {
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
        Assert.Equal(0, Delete("SLOT"));
    }

    [Fact]
    public async Task GetMountInfo_CompletesDuringUnrelatedMemoryWrite()
    {
        const ulong request = Base + 0x1500;
        const ulong descriptor = Base + 0x1600;
        const ulong payload = Base + 0x1700;
        Assert.Equal(0, Mount());
        Assert.True(_ctx.TryWriteUInt32(SetupParam + 4, UserId));
        Assert.True(_ctx.TryWriteUInt64(SetupParam + 8, 4096));
        Assert.Equal(0, SaveDataExports.SaveDataSetupSaveDataMemory2(Reg(SetupParam)));
        Assert.True(_ctx.TryWriteUInt32(request, UserId));
        Assert.True(_ctx.TryWriteUInt64(request + 8, descriptor));
        Assert.True(_ctx.TryWriteUInt64(descriptor, payload));
        Assert.True(_ctx.TryWriteUInt64(descriptor + 8, 8));

        using var release = new ManualResetEventSlim();
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var transfer = new CpuContext(new PausedMemoryAccess(_memory, payload, entered, release), Generation.Gen5);
        transfer[CpuRegister.Rdi] = request;
        var writer = Task.Factory.StartNew(() => SaveDataExports.SaveDataSetSaveDataMemory2(transfer),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        Task<int>? query = null;
        try
        {
            await entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            query = Task.Factory.StartNew(() => SaveDataExports.SaveDataGetMountInfo(Reg(MountResult, MountInfo)),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.Equal(0, await query.WaitAsync(TimeSpan.FromSeconds(20)));
        }
        finally
        {
            release.Set();
            if (query != null) await query;
            Assert.Equal(0, await writer);
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(MountResult)));
        }
    }

    private sealed class PausedMemoryAccess(ICpuMemory memory, ulong pausedAddress, TaskCompletionSource entered,
        ManualResetEventSlim release) : ICpuMemory
    {
        private bool WaitForRelease(ulong address)
        {
            if (address != pausedAddress) return true;
            entered.TrySetResult();
            return release.Wait(TimeSpan.FromSeconds(30));
        }

        public bool TryRead(ulong address, Span<byte> data) => WaitForRelease(address) && memory.TryRead(address, data);

        public bool TryWrite(ulong address, ReadOnlySpan<byte> data) => WaitForRelease(address) && memory.TryWrite(address, data);
    }

    [Fact]
    public void Delete_OfANamedTitleRemovesThatTitlesSave()
    {
        var other = Path.Combine(_root, BackupTitle, DirName);
        Directory.CreateDirectory(other);
        Assert.Equal(0, Mount());

        Assert.Equal(0, Delete(DirName, BackupTitle));
        Assert.False(Directory.Exists(other));
        Assert.True(Directory.Exists(SlotDir));
    }

    // A name that is not one folder never reaches outside the title's save root.
    [Theory]
    [InlineData("..", null)]
    [InlineData(".", null)]
    [InlineData("A/B", null)]
    [InlineData(DirName, "..")]
    public void Delete_RefusesANameThatIsNotOneFolder(string dirName, string? titleId)
    {
        Assert.Equal(0, Mount());

        Assert.Equal(ParameterError, Delete(dirName, titleId));
        Assert.True(Directory.Exists(SlotDir));
    }

    [Fact]
    public void CreateTransactionResource_ReturnsResourceAndDoesNotWriteStaleRegisters()
    {
        const uint sentinel = 0xA5A5A5A5;
        Assert.True(_ctx.TryWriteUInt32(TransactionOut, sentinel));
        Assert.True(_ctx.TryWriteUInt32(StaleR8, sentinel));
        Assert.True(_ctx.TryWriteUInt32(StaleR9, sentinel));

        var ctx = Reg(rdi: 0x02000000, rdx: TransactionOut, rcx: StaleR8);
        ctx[CpuRegister.R8] = StaleR8;
        ctx[CpuRegister.R9] = StaleR9;

        var resource = SaveDataExports.SaveDataCreateTransactionResource(ctx);
        Assert.True(resource > 0);
        Assert.True(_ctx.TryReadUInt32(TransactionOut, out var rcxValue));
        Assert.True(_ctx.TryReadUInt32(StaleR8, out var r8Value));
        Assert.True(_ctx.TryReadUInt32(StaleR9, out var r9Value));
        Assert.Equal(sentinel, rcxValue);
        Assert.Equal(sentinel, r8Value);
        Assert.Equal(sentinel, r9Value);
    }

    [Fact]
    public void CreateTransactionResource_ReturnsDistinctResources()
    {
        var first = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        var second = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x2000));

        Assert.True(first > 0);
        Assert.True(second > 0);
        Assert.NotEqual(first, second);
    }

    [Fact]
    public void Prepare_ReadsResourceFromParameterStructure()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x2000));
        Assert.True(resource > 0);

        Span<byte> param = stackalloc byte[0x28];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param, resource);
        BinaryPrimitives.WriteUInt32LittleEndian(param[0x04..], 2);
        Assert.True(_memory.TryWrite(PrepareParam, param));

        Assert.Equal(
            0,
            SaveDataExports.SaveDataPrepare(
                Reg(rdi: MountPointStr, rsi: PrepareParam, rdx: 4)));
    }

    [Fact]
    public void Commit_ReleasesOnlyTheNamedPreparedResource()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        var first = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        var second = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));

        Prepare(first);
        Prepare(second);

        Span<byte> commit = stackalloc byte[0x28];
        commit.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(commit, first);
        BinaryPrimitives.WriteUInt32LittleEndian(commit[0x04..], 0);
        Assert.True(_memory.TryWrite(CommitParam, commit));

        Assert.Equal(0, SaveDataExports.SaveDataCommit(Reg(rdi: CommitParam)));
        Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)first))));
        Assert.Equal(
            ResourceBusy,
            SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)second))));
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(2u)]
    [InlineData(0x10000u)]
    public void Umount_EndsThePreparedUpdateOfItsMountInEveryMode(uint mode)
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        Prepare(resource);

        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rdi: mode, rsi: MountPointStr)));

        Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)resource))));
    }

    [Fact]
    public void Umount_LeavesThePreparedUpdateOfAnotherMount()
    {
        const ulong secondMountPoint = Base + 0x360;
        Assert.Equal(0, Mount());
        Assert.Equal(0, Mount(dirName: "SAVE0001", mountParam: SecondMountParam, mountResult: SecondMountResult, dirNamePointer: SecondDirNamePtr));
        WriteAscii(secondMountPoint, MountPoint);
        WriteAscii(MountPointStr, "/savedata1");
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        Prepare(resource);

        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rsi: secondMountPoint)));

        Assert.Equal(ResourceBusy, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)resource))));
    }

    private const uint UmountDiscard = 2;
    private const uint MountCreateOrOpen = 1u << 5;
    private const uint MountReadOnly = 1u;

    private int PreparedMount(uint mountMode)
    {
        Assert.Equal(0, Mount(mountMode));
        WriteAscii(MountPointStr, MountPoint);
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg());
        Prepare(resource);
        return resource;
    }

    private int Umount(uint mode) => SaveDataExports.SaveDataUmount2(Reg(rdi: mode, rsi: MountPointStr));

    private void Commit(int resource)
    {
        Span<byte> commit = stackalloc byte[0x28];
        commit.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(commit, resource);
        Assert.True(_memory.TryWrite(CommitParam, commit));
        Assert.Equal(0, SaveDataExports.SaveDataCommit(Reg(rdi: CommitParam)));
    }

    private void WriteSave(string name, string text)
    {
        var path = Path.Combine(SlotDir, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
    }

    private string[] SaveFiles() => Directory.EnumerateFiles(SlotDir, "*", SearchOption.AllDirectories)
        .Select(path => $"{Path.GetRelativePath(SlotDir, path).Replace('\\', '/')}={File.ReadAllText(path)}")
        .Where(file => !file.StartsWith("sce_sys/", StringComparison.Ordinal)).Order(StringComparer.Ordinal).ToArray();

    private void AssertNothingKept() => Assert.Empty(
        Directory.EnumerateFiles(Path.Combine(_root, TitleId), "*", SearchOption.AllDirectories)
            .Where(path => path.StartsWith(UndoRoot, StringComparison.Ordinal)));

    // A game may create a save, write a file, discard it and look whether the file is really gone.
    [Fact]
    public void UmountWithDiscard_DropsTheFileWrittenToANewSave()
    {
        var resource = PreparedMount(MountCreateOrOpen);
        WriteSave("CHECK00.dat", "probe");

        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)resource))));
        Assert.Equal(0, Mount(MountReadOnly));
        Assert.Empty(SaveFiles());
        AssertNothingKept();
    }

    // The kernel answers a stat from its listing of the folder, which nothing but a guest file call renews.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DiscardedAndDeletedFiles_LeaveTheKernelsDirectoryListings(bool delete)
    {
        PreparedMount(MountCreateOrOpen);
        WriteSave("CHECK00.dat", "probe");
        WriteSave("folder/deep", "probe");
        var file = Path.Combine(SlotDir, "CHECK00.dat");
        var deep = Path.Combine(SlotDir, "folder", "deep");
        Assert.Equal(HostDirectoryIndex.Verdict.File, HostDirectoryIndex.Describe(file).Verdict);
        Assert.Equal(HostDirectoryIndex.Verdict.File, HostDirectoryIndex.Describe(deep).Verdict);

        Assert.Equal(0, Umount(delete ? 0u : UmountDiscard));
        if (delete)
        {
            WriteBackupParam(0, DirNamePtr);
            Assert.Equal(0, SaveDataExports.SaveDataDelete(Reg(rdi: BackupParam)));
        }

        Assert.NotEqual(HostDirectoryIndex.Verdict.File, HostDirectoryIndex.Describe(file).Verdict);
        Assert.NotEqual(HostDirectoryIndex.Verdict.File, HostDirectoryIndex.Describe(deep).Verdict);
    }

    // The sizes and stat answers given during the update must not outlive it.
    [Fact]
    public void UmountWithDiscard_AnswersStatAndSizeFromTheRestoredSave()
    {
        WriteSave("changed", "old");
        WriteSave("deleted", "old");
        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "longer");
        WriteSave("added", "new");
        File.Delete(Path.Combine(SlotDir, "deleted"));
        Assert.Equal(0, Stat("changed"));
        Assert.Equal(0, Stat("added"));
        Assert.NotEqual(0, Stat("deleted"));
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(Path.Combine(SlotDir, "changed"), out var size));
        Assert.Equal(6u, size);

        Assert.Equal(0, Umount(UmountDiscard));
        Assert.Equal(0, Mount(MountReadOnly));

        Assert.Equal(0, Stat("changed"));
        Assert.NotEqual(0, Stat("added"));
        Assert.Equal(0, Stat("deleted"));
        Assert.True(KernelMemoryCompatExports.TryGetAprFileSize(Path.Combine(SlotDir, "changed"), out size));
        Assert.Equal(3u, size);
    }

    private int Stat(string name)
    {
        WriteAscii(StatPath, $"{MountPoint}/{name}");
        return KernelMemoryCompatExports.KernelStat(Reg(rdi: StatPath, rsi: StatResult));
    }

    [Theory]
    [InlineData(MountReadOnly)]
    [InlineData(MountCreateOrOpen)]
    public void UmountWithDiscard_PutsBackWhatTheUpdateChangedAddedAndDeleted(uint mountMode)
    {
        WriteSave("changed", "old");
        WriteSave("deleted", "old");
        WriteSave("folder/deep", "old");
        var time = new DateTime(2026, 1, 2, 3, 4, 5, DateTimeKind.Utc);
        File.SetLastWriteTimeUtc(Path.Combine(SlotDir, "changed"), time);
        PreparedMount(mountMode);
        WriteSave("changed", "new");
        WriteSave("added", "new");
        File.Delete(Path.Combine(SlotDir, "deleted"));
        Directory.Delete(Path.Combine(SlotDir, "folder"), recursive: true);

        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=old", "deleted=old", "folder/deep=old"], SaveFiles());
        Assert.Equal(time, File.GetLastWriteTimeUtc(Path.Combine(SlotDir, "changed")));
        AssertNothingKept();
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    [InlineData(0x10000u)]
    public void UmountWithoutDiscard_KeepsTheUpdate(uint mode)
    {
        WriteSave("changed", "old");
        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "new");

        Assert.Equal(0, Umount(mode));

        Assert.Equal(["changed=new"], SaveFiles());
        AssertNothingKept();
    }

    [Fact]
    public void UmountWithDiscard_KeepsWhatWasCommitted()
    {
        WriteSave("changed", "old");
        var resource = PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "committed");
        Commit(resource);
        AssertNothingKept();
        Prepare(resource);
        WriteSave("changed", "given up");

        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=committed"], SaveFiles());
    }

    [Fact]
    public void Commit_OfOneOfTwoUpdates_StillLetsTheOtherBeDiscarded()
    {
        WriteSave("changed", "old");
        var first = PreparedMount(MountCreateOrOpen);
        Prepare(SaveDataExports.SaveDataCreateTransactionResource(Reg()));
        WriteSave("changed", "new");
        Commit(first);

        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=old"], SaveFiles());
    }

    // A run that ends inside an update leaves its copy behind. It belongs to that run, not to the next update.
    [Fact]
    public void UmountWithDiscard_DoesNotBringBackTheCopyOfAnEarlierRun()
    {
        WriteSave("changed", "old");
        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "left by a crash");
        SaveDataExports.ConfigureApplicationInfo(TitleId);

        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "new");
        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=left by a crash"], SaveFiles());
        AssertNothingKept();
    }

    // A run that died between the two renames of an undo left no save folder at all, only the two copies.
    [Fact]
    public void ASaveWhoseUndoWasCutShort_IsPutBackAtTheNextStart()
    {
        WriteSave("changed", "old");
        CutUndoShort(UndoRoot);
        SaveDataExports.ConfigureApplicationInfo(TitleId);

        Assert.Equal(0, Mount(MountReadOnly));

        Assert.Equal(["changed=old"], SaveFiles());
        AssertNothingKept();
    }

    // The next start finds the save again even when its first call would write to it.
    [Fact]
    public void ASaveWhoseUndoWasCutShort_IsNotReplacedByAnUpdate()
    {
        WriteSave("changed", "old");
        CutUndoShort(UndoRoot);
        SaveDataExports.ConfigureApplicationInfo(TitleId);

        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "new");
        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=old"], SaveFiles());
        AssertNothingKept();
    }

    // Without the discarded copy it was no undo: the save was deleted, and stays so.
    [Fact]
    public void ADeletedSave_IsNotBroughtBackFromALeftOverCopy()
    {
        WriteSave("changed", "old");
        var before = Path.Combine(UndoRoot, "before");
        Directory.CreateDirectory(before);
        Directory.Move(SlotDir, Path.Combine(before, Path.GetFileName(SlotDir)));
        SaveDataExports.ConfigureApplicationInfo(TitleId);

        Assert.NotEqual(0, Mount(MountReadOnly));

        Assert.False(Directory.Exists(SlotDir));
    }

    // An old-layout copy of the save is still there: the migration never deletes what it imports.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMigration_DoesNotReplaceASaveWhoseUndoWasCutShort(bool migrateFirst)
    {
        WriteSave("changed", "old");
        CutUndoShort(UndoRoot);
        var legacy = Path.Combine(_root, "1000", TitleId, DirName, "changed");
        Directory.CreateDirectory(Path.GetDirectoryName(legacy)!);
        File.WriteAllText(legacy, "years ago");
        File.SetLastWriteTimeUtc(legacy, new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc));

        if (migrateFirst)
        {
            SaveDataStorage.MigrateLegacyLayout(_root, Path.Combine(_root, "no-profile"));
        }

        SaveDataStorage.FinishInterruptedUndos(Path.Combine(_root, TitleId));
        SaveDataStorage.MigrateLegacyLayout(_root, Path.Combine(_root, "no-profile"));

        Assert.Equal(["changed=old"], SaveFiles());
    }

    // The slot was created anew while its undo was open. The next update must not delete the old save's only good copy.
    [Fact]
    public void AnUpdate_KeepsTheEarlierStateThatWasNeverPutBack()
    {
        WriteSave("changed", "old");
        CutUndoShort(UndoRoot);
        WriteSave("changed", "started again");

        SaveDataStorage.KeepForUndo(SlotDir);
        WriteSave("changed", "new");
        SaveDataStorage.Undo(SlotDir);

        Assert.Equal(["changed=started again"], SaveFiles());
        Assert.Equal(["old"], Directory.EnumerateFiles(UndoRoot, "changed", SearchOption.AllDirectories).Select(File.ReadAllText));
    }

    // S1 and S2 are in the way: their earlier state cannot be moved, or only their discarded copy cannot be deleted.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ASlotThatCannotBeRestored_DoesNotKeepTheOthersFromIt(bool stateCannotMove)
    {
        string[] names = ["S0", "S1", "S2", "S3"];
        foreach (var name in names)
        {
            var before = Path.Combine(UndoRoot, "before", name);
            Directory.CreateDirectory(before);
            File.WriteAllText(Path.Combine(before, "changed"), "old");
            var folder = Path.Combine(UndoRoot, "discarded", name, "folder");
            Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder, "file"), "discarded");
            if (name is "S1" or "S2")
            {
                MakeReadOnly(stateCannotMove ? before : folder);
            }
        }

        try
        {
            var slots = SaveDataStorage.FinishInterruptedUndos(Path.Combine(_root, TitleId));

            Assert.Equal(names, slots.Select(slot => Path.GetFileName(slot.SlotDir)).Order());
            string[] restored = stateCannotMove ? ["S0", "S3"] : names;
            Assert.Equal(restored, slots.Where(slot => slot.Error is null).Select(slot => Path.GetFileName(slot.SlotDir)).Order());
            Assert.Equal(restored, names.Where(name => File.Exists(Path.Combine(_root, TitleId, name, "changed"))));
        }
        finally
        {
            MakeAllWritable();
        }
    }

    // No restart is needed once the reason is gone, and until then the game cannot put a new save in the old one's place.
    [Fact]
    public void ASaveThatCannotBeRestored_IsNotMountedAndIsTriedAgainInTheSameRun()
    {
        WriteSave("changed", "old");
        CutUndoShort(UndoRoot);
        SaveDataExports.ConfigureApplicationInfo(TitleId);
        MakeReadOnly(Path.Combine(UndoRoot, "before", DirName));
        try
        {
            Assert.Equal(InternalError, Mount(MountCreateOrOpen));
            Assert.Equal(InternalError, Mount(MountCreateOrOpen));
            Assert.False(Directory.Exists(SlotDir));
        }
        finally
        {
            MakeAllWritable();
        }

        Assert.Equal(0, Mount(MountCreateOrOpen));

        Assert.Equal(["changed=old"], SaveFiles());
        AssertNothingKept();
    }

    // The save was put back, only the discarded copy could not be deleted.
    [Fact]
    public void ADiscardedCopyThatCannotBeDeleted_FailsNeitherTheUnmountNorTheNextUpdate()
    {
        WriteSave("changed", "old");
        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "new");
        WriteSave("folder/file", "new");
        MakeReadOnly(Path.Combine(SlotDir, "folder"));
        try
        {
            Assert.Equal(0, Umount(UmountDiscard));
            Assert.Equal(["changed=old"], SaveFiles());

            PreparedMount(MountCreateOrOpen);
            WriteSave("changed", "newer");
            Assert.Equal(0, Umount(UmountDiscard));
            Assert.Equal(["changed=old"], SaveFiles());
        }
        finally
        {
            MakeAllWritable();
        }
    }

    // A game may give a save any name of up to 32 characters.
    [Theory]
    [InlineData("sce_undo")]
    [InlineData("before")]
    [InlineData("discarded")]
    public void ASaveNamedLikeAFolderOfTheUndo_CanBeDiscarded(string name)
    {
        var file = Path.Combine(_root, TitleId, name, "changed");
        Assert.Equal(0, Mount(MountCreateOrOpen, dirName: name));
        File.WriteAllText(file, "old");
        WriteAscii(MountPointStr, MountPoint);
        Prepare(SaveDataExports.SaveDataCreateTransactionResource(Reg()));
        File.WriteAllText(file, "new");

        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal("old", File.ReadAllText(file));
        AssertNothingKept();
        Assert.True(SaveDataStorage.UndoFolder.Length > 32);
    }

    // Two users may mount one save, because host saves are not split by user. Both share its one kept state.
    private void PrepareTwoMounts()
    {
        WriteSave("changed", "old");
        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "half written by the first");
        Assert.Equal(0, Mount(MountCreateOrOpen, mountParam: SecondMountParam, mountResult: SecondMountResult, dirNamePointer: SecondDirNamePtr, userId: UserId + 1));
        WriteAscii(MountPointStr, "/savedata1");
    }

    [Fact]
    public void ASecondUsersUpdate_DoesNotReplaceTheStateTheFirstGoesBackTo()
    {
        PrepareTwoMounts();
        Prepare(SaveDataExports.SaveDataCreateTransactionResource(Reg()));

        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, Umount(UmountDiscard));
        Assert.Equal(["changed=old"], SaveFiles());

        WriteSave("changed", "written by the second");
        WriteAscii(MountPointStr, "/savedata1");
        Assert.Equal(0, Umount(UmountDiscard));
        Assert.Equal(["changed=old"], SaveFiles());
        AssertNothingKept();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TheEndOfOneUsersUpdate_LeavesTheStateToTheOther(bool commit)
    {
        PrepareTwoMounts();
        var second = SaveDataExports.SaveDataCreateTransactionResource(Reg());
        Prepare(second);
        if (commit)
        {
            Commit(second);
        }
        else
        {
            Assert.Equal(0, Umount(0));
        }

        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal(0, Umount(UmountDiscard));

        Assert.Equal(["changed=old"], SaveFiles());
        AssertNothingKept();
    }

    // Resolve, read and wait, as a game reads a file through APR.
    private string AprRead(string name)
    {
        WriteAscii(AprPath, $"{MountPoint}/{name}");
        var ctx = new CpuContext(_memory, Generation.Gen5);
        Assert.True(ctx.TryWriteUInt64(AprList, AprPath));
        ctx[CpuRegister.Rdi] = AprList;
        ctx[CpuRegister.Rsi] = 1;
        ctx[CpuRegister.Rdx] = AprId;
        ctx[CpuRegister.Rcx] = AprSize;
        ctx[CpuRegister.R8] = AprErrorIndex;
        Assert.Equal(0, KernelMemoryCompatExports.KernelAprResolveFilepathsToIdsAndFileSizes(ctx));
        Assert.True(ctx.TryReadUInt32(AprId, out var id));
        Assert.True(ctx.TryReadUInt64(AprSize, out var size));

        ctx[CpuRegister.Rdi] = AprBuffer;
        ctx[CpuRegister.Rsi] = AprBuffer + 0x100;
        ctx[CpuRegister.Rdx] = 0x100;
        Assert.Equal(0, AmprExports.CommandBufferConstructor(ctx));
        Assert.Equal(0, AmprExports.CommandBufferSetBuffer(ctx));
        ctx[CpuRegister.Rsp] = AprStack;
        Assert.True(ctx.TryWriteUInt64(AprStack + 8, 0));
        ctx[CpuRegister.Rcx] = id;
        ctx[CpuRegister.R8] = AprDestination;
        ctx[CpuRegister.R9] = size;
        Assert.Equal(0, AmprExports.AprCommandBufferReadFile(ctx));
        Assert.True(ctx.TryWriteUInt64(AprOutcome, ulong.MaxValue));
        ctx[CpuRegister.Rsi] = 0;
        ctx[CpuRegister.Rdx] = AprOutcome;
        ctx[CpuRegister.Rcx] = AprSubmission;
        Assert.Equal(0, KernelAprCompatExports.KernelAprSubmitCommandBufferAndGetResult(ctx));
        Assert.True(ctx.TryReadUInt32(AprSubmission, out var submission));
        ctx[CpuRegister.Rdi] = submission;
        Assert.Equal(0, KernelAprCompatExports.KernelAprWaitCommandBuffer(ctx));
        Assert.True(ctx.TryReadUInt64(AprOutcome, out var outcome));
        Assert.Equal(0ul, outcome);
        var bytes = new byte[size];
        Assert.True(_memory.TryRead(AprDestination, bytes));
        return Encoding.ASCII.GetString(bytes);
    }

    // AMPR keeps the files it read open. The one of the discarded save is no longer what the path names.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AprReadAfterADiscard_ReturnsTheRestoredSave(bool readBeforeTheUpdate)
    {
        WriteSave("changed", "old");
        if (readBeforeTheUpdate)
        {
            Assert.Equal(0, Mount(MountReadOnly));
            WriteAscii(MountPointStr, MountPoint);
            Assert.Equal("old", AprRead("changed"));
            Assert.Equal(0, Umount(0));
        }

        PreparedMount(MountCreateOrOpen);
        WriteSave("changed", "new");
        if (!readBeforeTheUpdate)
        {
            Assert.Equal("new", AprRead("changed"));
        }

        Assert.Equal(0, Umount(UmountDiscard));
        Assert.Equal(0, Mount(MountReadOnly));

        Assert.Equal("old", AprRead("changed"));
    }

    [Fact]
    public void AprReadOfASaveThatWasDeletedAndCreatedAgain_ReturnsTheNewOne()
    {
        WriteSave("changed", "old");
        Assert.Equal(0, Mount(MountReadOnly));
        WriteAscii(MountPointStr, MountPoint);
        Assert.Equal("old", AprRead("changed"));
        Assert.Equal(0, Umount(0));
        Assert.Equal(0, Delete(DirName));
        WriteSave("changed", "new");
        Assert.Equal(0, Mount(MountReadOnly));

        Assert.Equal("new", AprRead("changed"));
    }

    // The folder is exchanged while another thread has just opened the file, or is about to read from it.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AprReadDuringAnExchange_EndsWithItsFileAndLeavesNoneOpen(bool atTheOpen)
    {
        WriteSave("changed", "old");
        Assert.Equal(0, Mount(MountReadOnly));
        var path = Path.Combine(SlotDir, "changed");
        var exchanged = 0;
        void Exchange(string? hostPath)
        {
            if (hostPath == path && Interlocked.Exchange(ref exchanged, 1) == 0)
            {
                File.Delete(path);
                File.WriteAllText(path, "new");
                KernelMemoryCompatExports.ForgetHostTree(SlotDir);
            }
        }

        var pieces = AmprExports.AprReadPiecesOverride;
        if (atTheOpen)
        {
            AmprExports.AfterHostFileOpenForTests = Exchange;
        }
        else
        {
            AmprExports.AprReadPiecesOverride = true;
            AmprExports.BeforeAprPieceReadForTests = (id, _) => Exchange(AmprFileRegistry.TryGetHostPath(id, out var hostPath) ? hostPath : null);
        }

        try
        {
            Assert.Equal("old", AprRead("changed"));
        }
        finally
        {
            AmprExports.AprReadPiecesOverride = pieces;
            AmprExports.AfterHostFileOpenForTests = null;
            AmprExports.BeforeAprPieceReadForTests = null;
        }

        Assert.Equal(1, exchanged);
        Assert.Equal("new", AprRead("changed"));
    }

    private static void MakeReadOnly(string directory) =>
        File.SetUnixFileMode(directory, UnixFileMode.UserRead | UnixFileMode.UserExecute);

    // The copies move about, so this looks for them. Without it the test's folder could not be deleted.
    private void MakeAllWritable()
    {
        foreach (var directory in Directory.EnumerateDirectories(_root, "*", SearchOption.AllDirectories).ToArray())
        {
            File.SetUnixFileMode(directory, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        }
    }

    private void CutUndoShort(string undo)
    {
        var name = Path.GetFileName(SlotDir);
        Directory.CreateDirectory(Path.Combine(undo, "before"));
        Directory.CreateDirectory(Path.Combine(undo, "discarded", name));
        File.WriteAllText(Path.Combine(undo, "discarded", name, "changed"), "discarded");
        Directory.Move(SlotDir, Path.Combine(undo, "before", name));
    }

    // Create, mount, prepare, unmount, delete is one save. A game that saves often must not run out of resources.
    [Fact]
    public void RepeatedSaves_NeverRunOutOfTransactionResources()
    {
        WriteAscii(MountPointStr, MountPoint);
        const uint createOrOpen = 1u << 5;
        for (var save = 0; save < 40; save++)
        {
            var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg());
            Assert.True(resource > 0, $"save {save}: 0x{resource:X8}");
            Assert.Equal(0, Mount(createOrOpen));
            Prepare(resource);
            Assert.Equal(0, SaveDataExports.SaveDataUmount(Reg(rdi: MountPointStr)));
            Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)resource))));
        }
    }

    [Fact]
    public void Prepare_OfAPointThatIsNotMounted_ReportsNotMountedAndPreparesNothing()
    {
        WriteAscii(MountPointStr, MountPoint);
        var resource = SaveDataExports.SaveDataCreateTransactionResource(Reg(rdi: 0x1000));
        Span<byte> param = stackalloc byte[0x28];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param, resource);
        Assert.True(_memory.TryWrite(PrepareParam, param));

        Assert.Equal(unchecked((int)0x809F0004), SaveDataExports.SaveDataPrepare(Reg(rdi: MountPointStr, rsi: PrepareParam)));

        Assert.Equal(0, SaveDataExports.SaveDataDeleteTransactionResource(Reg(rdi: unchecked((uint)resource))));
    }

    [Fact]
    public void UmountWithBackup_QueuesTheUnmountBackupEventOfThatSave()
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);

        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rdi: 0x10001, rsi: MountPointStr)));

        Assert.Equal(0, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
        var ev = new byte[0x68];
        Assert.True(_memory.TryRead(EventOut, ev));
        Assert.Equal(1u, BinaryPrimitives.ReadUInt32LittleEndian(ev));
        Assert.Equal(0, BinaryPrimitives.ReadInt32LittleEndian(ev.AsSpan(0x04)));
        Assert.Equal(UserId, BinaryPrimitives.ReadInt32LittleEndian(ev.AsSpan(0x08)));
        Assert.Equal(TitleId[..10], Encoding.ASCII.GetString(ev, 0x10, 0x10).TrimEnd('\0'));
        Assert.Equal(DirName, Encoding.ASCII.GetString(ev, 0x20, 0x20).TrimEnd('\0'));
        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    [Theory]
    [InlineData(0u)]
    [InlineData(1u)]
    public void UmountWithoutBackup_QueuesNoEvent(uint mode)
    {
        Assert.Equal(0, Mount());
        WriteAscii(MountPointStr, MountPoint);

        Assert.Equal(0, SaveDataExports.SaveDataUmount2(Reg(rdi: mode, rsi: MountPointStr)));

        Assert.Equal(NoEvent, SaveDataExports.SaveDataGetEventResult(Reg(rsi: EventOut)));
    }

    private void Prepare(int resource)
    {
        Span<byte> param = stackalloc byte[0x28];
        param.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(param, resource);
        Assert.True(_memory.TryWrite(PrepareParam, param));
        Assert.Equal(
            0,
            SaveDataExports.SaveDataPrepare(Reg(rdi: MountPointStr, rsi: PrepareParam)));
    }

    private void WriteBackupParam(ulong titleIdAddress, ulong dirNameAddress)
    {
        Span<byte> backup = stackalloc byte[0x40];
        backup.Clear();
        BinaryPrimitives.WriteInt32LittleEndian(backup, UserId);
        BinaryPrimitives.WriteUInt64LittleEndian(backup[0x08..], titleIdAddress);
        BinaryPrimitives.WriteUInt64LittleEndian(backup[0x10..], dirNameAddress);
        Assert.True(_memory.TryWrite(BackupParam, backup));
    }
}
