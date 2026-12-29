// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;
using System.Buffers;
using System.Buffers.Binary;
using System.Text;

namespace SharpEmu.Libs.SaveData;

public static class SaveDataExports
{
    private const int OrbisSaveDataErrorParameter = unchecked((int)0x809F0000);
    private const int OrbisSaveDataErrorExists = unchecked((int)0x809F0007);
    private const int OrbisSaveDataErrorNotFound = unchecked((int)0x809F0008);
    private const int OrbisSaveDataErrorInternal = unchecked((int)0x809F000B);
    private const int OrbisSaveDataErrorMountBusy = unchecked((int)0x809F0003);
    private const int OrbisSaveDataErrorNotMounted = unchecked((int)0x809F0004);
    private const int OrbisSaveDataErrorNoPermission = unchecked((int)0x809F0005);
    private const int OrbisSaveDataErrorNoSpaceFs = unchecked((int)0x809F000A);
    private const int OrbisSaveDataErrorBadMounted = unchecked((int)0x809F000D);
    private const int OrbisSaveDataErrorInvalidLoginUser = unchecked((int)0x809F0011);
    private const int OrbisSaveDataErrorMountFull = unchecked((int)0x809F000C);
    private const int OrbisSaveDataErrorMemoryNotReady = unchecked((int)0x809F0012);
    private const int OrbisSaveDataErrorResourceFull = unchecked((int)0x809F001A);
    private const int OrbisSaveDataErrorResourceBusy = unchecked((int)0x809F001B);
    private const int OrbisSaveDataErrorResourceInvalid = unchecked((int)0x809F001C);
    private const int OrbisSaveDataErrorNoNeedConvert = unchecked((int)0x809F001E);
    private const int SaveDataTitleIdSize = 10;
    private const int SaveDataDirNameSize = 32;
    private const int SaveDataParamSize = 0x530;
    private const uint ParamTypeAll = 0;
    private const uint ParamTypeTitle = 1;
    private const uint ParamTypeSubTitle = 2;
    private const uint ParamTypeDetail = 3;
    private const uint ParamTypeUserParam = 4;
    private const uint ParamTypeMtime = 5;
    private const int SaveDataSearchInfoSize = 0x30;
    private const ulong ResultHitNumOffset = 0x00;
    private const ulong ResultDirNamesOffset = 0x08;
    private const ulong ResultDirNamesNumOffset = 0x10;
    private const ulong ResultSetNumOffset = 0x14;
    private const ulong ResultParamsOffset = 0x18;
    private const ulong ResultInfosOffset = 0x20;
    private const uint SortKeyFreeBlocks = 5;
    private const uint SortOrderDescent = 1;
    private const uint MountModeReadOnly = 1u << 0;
    private const uint MountModeReadWrite = 1u << 1;
    private const uint MountModeCreate = 1u << 2;
    private const uint MountModeCreate2 = 1u << 5;
    // SceSaveDataMountResult (0x40 bytes). KytyPS5 (libSaveData.cpp) and anyps5
    // (SceTypes.hpp) agree on every offset: mountPoint char[16] @0x00, requiredBlocks u64
    // @0x10, unused u32 @0x18, mountStatus u32 @0x1C, reserved[28] @0x20, pad @0x3C. Neither
    // carries the mount mode; mountStatus only reports SCE_SAVE_DATA_MOUNT_STATUS_CREATED.
    private const int MountResultSize = 0x40;
    private const ulong MountResultRequiredBlocksOffset = 0x10;
    private const int MountResultStatusOffset = 0x1C;
    private const uint MountStatusCreated = 1;
    private const int SaveDataMountMaxCount = 16;
    private const int TransactionResourceMaxCount = 16;
    // Emulator guard against corrupt or misread sizes, not a platform limit.
    private const ulong SaveDataMemoryMaxSize = 64UL * 1024 * 1024;
    private const uint SaveDataMemorySlots = 4;
    private const ulong SaveDataMemoryDataSize = 0x40;
    private const ulong SaveDataIconMaxSize = 16UL * 1024 * 1024;
    private static readonly object _stateGate = new();
    private static readonly Dictionary<int, string> _preparedTransactionResources = [];
    // sceSaveDataUmount2 modes. Titles pass 0 or 1 after sceSaveDataPrepare, 2 to give up what they wrote, and
    // add 0x10000 to have the save backed up, which they then wait for as an event.
    private const uint UmountModeDiscard = 1u << 1;
    private const uint UmountModeBackup = 1u << 16;
    private const int MaxDiscardWarnings = 8;
    private static int _discardWarnings;
    private static readonly HashSet<int> _transactionResources = [];
    private static int _nextTransactionResource = 1;
    private static string? _titleId;
    private static int _legacySaveMigrationChecked;
    // Progress of the last sceSaveDataConvert: 0.0 until a conversion completes, 1.0 after it (fork 5af2e4689).
    private static float _convertProgress;

    public static void ConfigureApplicationInfo(string? titleId)
    {
        lock (_stateGate)
        {
            _titleId = string.IsNullOrWhiteSpace(titleId) ? null : SanitizePathSegment(titleId.Trim());
            _preparedTransactionResources.Clear();
            _transactionResources.Clear();
            _nextTransactionResource = 1;
        }

        Volatile.Write(ref _convertProgress, 0.0f);

        lock (_eventGate)
        {
            _events.Clear();
        }

        lock (_mountGate)
        {
            WaitForSlotOperationsLocked();
            _mounts.Clear();
            _memorySlots.Clear();
            _reportedOpenUndos.Clear();
        }
    }

    // Additional error codes and the async-event model (see sceSaveDataGetEventResult).
    private const int OrbisSaveDataErrorNoEvent = unchecked((int)0x809F0008); // NOT_FOUND: no pending event
    // SceSaveDataEventType
    private const uint EventTypeUmountBackupEnd = 1;
    private const uint EventTypeBackupEnd = 2;
    private const uint EventTypeSaveDataMemorySyncEnd = 3;
    private const int SaveDataTitleIdStructSize = 0x10;
    private const int SaveDataEventSize = 0x68;
    private const int MountInfoSize = 0x30;
    private const uint SaveDataBlockSize = 65536;
    private const ulong SaveDataBlocksMax = 16384;
    private const ulong SaveDataBlocksMin = 48;
    // Bounds a sceSaveDataMount* call that creates a save must request. The references
    // disagree: KytyPS5 rejects blocks outside [48, 16384], anyps5 outside [1, 32768]. We
    // take 32 as the minimum and anyps5's 32768 as the maximum: the lower minimum and the
    // higher maximum reject the fewest requests a title can legitimately make. Out-of-range
    // requests return SCE_SAVE_DATA_ERROR_PARAMETER, as both references do.
    private const ulong MountBlocksMin = 32;
    private const ulong MountBlocksMax = 32768;

    private static readonly object _eventGate = new();
    private static readonly Queue<SaveDataEvent> _events = new();
    private static readonly object _mountGate = new();
    // Save roots can be case-insensitive on any host. On a case-sensitive root this can return
    // BUSY for distinct slots whose full paths differ only by case.
    private static readonly StringComparer SlotPathComparer = StringComparer.OrdinalIgnoreCase;
    private static readonly HashSet<string> _memorySlots = new(SlotPathComparer);
    // A slot undergoing host I/O may also have a reserved, unpublished mount point.
    // UserId is meaningful only when DirName is set (a reserved, unpublished mount).
    private static readonly Dictionary<string, (string? MountPoint, string? DirName, int UserId)> _slotOperations = new(SlotPathComparer);
    // mountPoint -> live mount, for umount/IsMounted/GetMountInfo.
    private static readonly Dictionary<string, MountEntry> _mounts = new(StringComparer.Ordinal);

    private readonly record struct SaveDataEvent(
        uint Type,
        int ErrorCode,
        int UserId,
        string TitleId,
        string DirName);
    private sealed record MountEntry(
        string SlotDir,
        string DirName,
        int UserId,
        string TitleId,
        ulong Blocks,
        uint MountMode)
    {
        // sceSaveDataPrepare opened the mount for the writes of its transaction.
        public bool Prepared { get; init; }

        // The save's state before its prepared update is kept (SaveDataStorage.KeepForUndo), for an unmount that
        // discards the update.
        public bool CanUndo { get; init; }

        public bool ReadOnly => !Prepared && IsReadOnlyMode(MountMode);
    }

    private static bool IsReadOnlyMode(uint mountMode) =>
        (mountMode & MountModeReadOnly) != 0 &&
        (mountMode & (MountModeReadWrite | MountModeCreate | MountModeCreate2)) == 0;

    // Host free bytes under the save root (null when unknown). Tests replace it to
    // exercise the SCE_SAVE_DATA_ERROR_NO_SPACE_FS path.
    internal static Func<string, long?> HostFreeBytesProvider { get; set; } = QueryHostFreeBytes;

    private static long? QueryHostFreeBytes(string path)
    {
        try
        {
            var root = Path.GetPathRoot(Path.GetFullPath(path));
            return string.IsNullOrEmpty(root) ? null : new DriveInfo(root).AvailableFreeSpace;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return null;
        }
    }

    private static void EnqueueEvent(
        uint type,
        int userId,
        string titleId,
        string dirName,
        int errorCode = 0)
    {
        lock (_eventGate)
        {
            _events.Enqueue(new SaveDataEvent(type, errorCode, userId, titleId, dirName));
        }
        TraceSaveData($"event.enqueue type={type} user={userId} title='{titleId}' dir='{dirName}' err=0x{errorCode:X}");
    }

    [SysAbiExport(
        Nid = "z1JA8-iJt3k",
        ExportName = "sceSaveDataBackup",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataBackup(CpuContext ctx)
    {
        var backupAddress = ctx[CpuRegister.Rdi];
        if (backupAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, backupAddress, out var userId) ||
            !ctx.TryReadUInt64(backupAddress + 0x08, out var titleIdAddress) ||
            !ctx.TryReadUInt64(backupAddress + 0x10, out var dirNameAddress))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (userId < 0 || dirNameAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadFixedAscii(ctx, dirNameAddress, SaveDataDirNameSize, out var dirName))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (string.IsNullOrWhiteSpace(dirName))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        string titleId;
        if (titleIdAddress == 0)
        {
            titleId = ResolveConfiguredTitleId();
        }
        else if (!TryReadFixedAscii(ctx, titleIdAddress, SaveDataTitleIdSize, out titleId))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }
        else if (string.IsNullOrWhiteSpace(titleId))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        EnqueueEvent(EventTypeBackupEnd, userId, titleId, dirName);
        return SetReturn(ctx, 0);
    }

    [SysAbiExport(
        Nid = "j8xKtiFj0SY",
        ExportName = "sceSaveDataGetEventResult",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataGetEventResult(CpuContext ctx)
    {
        // rdi: SceSaveDataEventParam* (filter, ignored). rsi: SceSaveDataEvent* out.
        var eventAddress = ctx[CpuRegister.Rsi];
        if (eventAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        SaveDataEvent pending;
        lock (_eventGate)
        {
            if (_events.Count == 0)
            {
                // No queued completion. Games poll this from a worker; report the
                // defined "no event" status so the loop keeps polling instead of
                // acting on an uninitialized event struct.
                return SetReturn(ctx, OrbisSaveDataErrorNoEvent);
            }

            pending = _events.Dequeue();
        }

        Span<byte> ev = stackalloc byte[SaveDataEventSize];
        ev.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(ev[0x00..], pending.Type);
        BinaryPrimitives.WriteInt32LittleEndian(ev[0x04..], pending.ErrorCode);
        BinaryPrimitives.WriteInt32LittleEndian(ev[0x08..], pending.UserId);
        WriteFixedAscii(
            ev.Slice(0x10, SaveDataTitleIdStructSize),
            pending.TitleId,
            SaveDataTitleIdSize);
        WriteFixedAscii(
            ev.Slice(0x20, SaveDataDirNameSize),
            pending.DirName,
            SaveDataDirNameSize);
        if (!ctx.Memory.TryWrite(eventAddress, ev))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        return SetReturn(ctx, 0);
    }

    [SysAbiExport(
        Nid = "hsKd5c21sQc",
        ExportName = "sceSaveDataRegisterEventCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataRegisterEventCallback(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(
        Nid = "v-AK1AxQhS0",
        ExportName = "sceSaveDataUnregisterEventCallback",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataUnregisterEventCallback(CpuContext ctx) => SetReturn(ctx, 0);

    // ---- lifecycle ----
    [SysAbiExport(Nid = "ZkZhskCPXFw", ExportName = "sceSaveDataInitialize", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataInitialize(CpuContext ctx) => SaveDataInitializeCommon(ctx);

    [SysAbiExport(Nid = "l1NmDeDpNGU", ExportName = "sceSaveDataInitialize2", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataInitialize2(CpuContext ctx) => SaveDataInitializeCommon(ctx);

    private static int SaveDataInitializeCommon(CpuContext ctx)
    {
        try
        {
            Directory.CreateDirectory(ResolveSaveDataRoot());
            return SetReturn(ctx, 0);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    [SysAbiExport(Nid = "yKDy8S5yLA0", ExportName = "sceSaveDataTerminate", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataTerminate(CpuContext ctx)
    {
        lock (_mountGate)
        {
            WaitForSlotOperationsLocked();
            _memorySlots.Clear();
            return SetReturn(ctx, 0);
        }
    }

    // ---- mount variants (all share the SceSaveDataMount layout) ----
    [SysAbiExport(Nid = "32HQAQdwM2o", ExportName = "sceSaveDataMount", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataMount(CpuContext ctx) => SaveDataMount3(ctx);

    [SysAbiExport(Nid = "0z45PIH+SNI", ExportName = "sceSaveDataMount2", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataMount2(CpuContext ctx) => SaveDataMount3(ctx);

    [SysAbiExport(Nid = "xz0YMi6BfNk", ExportName = "sceSaveDataMount5", Target = Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataMount5(CpuContext ctx) => SaveDataMount3(ctx);

    [SysAbiExport(Nid = "BMR4F-Uek3E", ExportName = "sceSaveDataUmount", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataUmount(CpuContext ctx) =>
        UmountSaveData(ctx, ctx[CpuRegister.Rdi], 0);

    [SysAbiExport(Nid = "ieP6jP138Qo", ExportName = "sceSaveDataIsMounted", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataIsMounted(CpuContext ctx)
    {
        var outAddress = ctx[CpuRegister.Rsi];
        int mountCount;
        lock (_mountGate)
        {
            mountCount = _mounts.Count;
        }

        if (outAddress != 0)
        {
            TryWriteUInt32(ctx, outAddress, mountCount > 0 ? 1u : 0u);
        }

        return SetReturn(ctx, 0);
    }

    [SysAbiExport(Nid = "65VH0Qaaz6s", ExportName = "sceSaveDataGetMountInfo", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetMountInfo(CpuContext ctx)
    {
        var mountPointAddress = ctx[CpuRegister.Rdi];
        var infoAddress = ctx[CpuRegister.Rsi];
        if (mountPointAddress == 0 || infoAddress == 0 ||
            !TryReadFixedAscii(ctx, mountPointAddress, 16, out var mountPoint))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        MountEntry? entry;
        lock (_mountGate)
        {
            _mounts.TryGetValue(mountPoint, out entry);
        }

        if (entry is null)
        {
            return SetReturn(ctx, OrbisSaveDataErrorNotMounted);
        }

        var usedBlocks = GetUsedBlocks(SafeDirectorySize(entry.SlotDir));
        var freeBlocks = GetFreeBlocks(entry.Blocks, usedBlocks);
        Span<byte> info = stackalloc byte[MountInfoSize];
        info.Clear();
        BinaryPrimitives.WriteUInt64LittleEndian(info[0x00..], entry.Blocks);
        BinaryPrimitives.WriteUInt64LittleEndian(info[0x08..], freeBlocks);
        TraceSaveData(
            $"get_mount_info mount='{mountPoint}' blocks={entry.Blocks} " +
            $"used_blocks={usedBlocks} free_blocks={freeBlocks}");
        return ctx.Memory.TryWrite(infoAddress, info)
            ? SetReturn(ctx, 0)
            : SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    // ---- delete ----
    [SysAbiExport(Nid = "S1GkePI17zQ", ExportName = "sceSaveDataDelete", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataDelete(CpuContext ctx) => SaveDataDeleteCommon(ctx);

    [SysAbiExport(Nid = "SQWusLoK8Pw", ExportName = "sceSaveDataDelete5", Target = Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataDelete5(CpuContext ctx) => SaveDataDeleteCommon(ctx);

    private static int SaveDataDeleteCommon(CpuContext ctx)
    {
        // The delete and backup requests share the same layout. The user ID is at +0x00, the title ID pointer at +0x08
        // (null selects the current title), and the directory name pointer at +0x10. Each name must be a single path
        // segment so deletion stays inside the title's save root.
        var deleteAddress = ctx[CpuRegister.Rdi];
        if (deleteAddress == 0 ||
            !TryReadInt32(ctx, deleteAddress, out var userId) ||
            !ctx.TryReadUInt64(deleteAddress + 0x08, out var titleIdAddress) ||
            !ctx.TryReadUInt64(deleteAddress + 0x10, out var dirNameAddress) ||
            dirNameAddress == 0 ||
            !TryReadFixedAscii(ctx, dirNameAddress, SaveDataDirNameSize, out var dirName) ||
            !IsPathComponent(dirName))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        var titleId = ResolveConfiguredTitleId();
        if (titleIdAddress != 0 &&
            (!TryReadFixedAscii(ctx, titleIdAddress, SaveDataTitleIdSize, out titleId) || !IsPathComponent(titleId)))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        try
        {
            var slotDir = SaveDataStorage.SlotDir(ResolveTitleSaveRoot(userId, titleId), dirName);
            var result = DeleteSlot(slotDir, OrbisSaveDataErrorNotFound);
            if (result == 0) TraceSaveData($"delete user={userId} dir='{dirName}' path='{slotDir}'");
            return SetReturn(ctx, result);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    // ---- params (metadata shown in the save UI) ----
    [SysAbiExport(Nid = "XgvSuIdnMlw", ExportName = "sceSaveDataGetParam", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetParam(CpuContext ctx) => TransferParam(ctx, write: false);

    [SysAbiExport(Nid = "85zul--eGXs", ExportName = "sceSaveDataSetParam", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSetParam(CpuContext ctx) => TransferParam(ctx, write: true);

    private static int TransferParam(CpuContext ctx, bool write)
    {
        // rdi: mount-point string (16 bytes). rsi: paramType. rdx: buffer. rcx: its size.
        // r8 (get only): size_t* that receives the number of bytes written, may be null.
        // Only type 0 transfers the whole SceSaveDataParam; the others name one field.
        var mountPointAddress = ctx[CpuRegister.Rdi];
        var type = (uint)ctx[CpuRegister.Rsi];
        var paramAddress = ctx[CpuRegister.Rdx];
        var size = ctx[CpuRegister.Rcx];
        if (mountPointAddress == 0 || paramAddress == 0 || type > (write ? ParamTypeUserParam : ParamTypeMtime) ||
            size < MinimumParamSize(type) ||
            !TryReadFixedAscii(ctx, mountPointAddress, 16, out var mountPoint))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        MountEntry? entry;
        lock (_mountGate)
        {
            _mounts.TryGetValue(mountPoint, out entry);
        }

        if (entry is null)
        {
            return SetReturn(ctx, OrbisSaveDataErrorNotMounted);
        }

        if (write && entry.ReadOnly)
        {
            // Neither reference enforces RDONLY. The SDK reports a write through a
            // read-only mount as SCE_SAVE_DATA_ERROR_BAD_MOUNTED.
            return SetReturn(ctx, OrbisSaveDataErrorBadMounted);
        }

        try
        {
            if (write)
            {
                Span<byte> raw = stackalloc byte[SaveDataParamSize];
                raw = raw[..(int)Math.Min(size, (ulong)ParamFieldSize(type))];
                if (!ctx.Memory.TryRead(paramAddress, raw))
                {
                    return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                }

                var metadata = WriteParamMetadata(entry.SlotDir, raw, type);
                TraceSaveData($"set_param mount='{mountPoint}' type={type} title='{metadata.Title}'");
                return SetReturn(ctx, 0);
            }

            var param = BuildParam(SaveDataStorage.ReadMetadata(entry.SlotDir), SafeLastWriteUtc(entry.SlotDir));
            var field = param.AsSpan(ParamFieldOffset(type), ParamFieldSize(type));
            if (type is >= ParamTypeTitle and <= ParamTypeDetail)
            {
                // The text is cut to the buffer and always terminated.
                var length = (int)Math.Min((ulong)field.IndexOf((byte)0), size - 1);
                field[length] = 0;
                field = field[..(length + 1)];
            }

            var gotSizeAddress = ctx[CpuRegister.R8];
            return ctx.Memory.TryWrite(paramAddress, field) &&
                (gotSizeAddress == 0 || ctx.TryWriteUInt64(gotSizeAddress, (ulong)field.Length))
                ? SetReturn(ctx, 0)
                : SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    private static int ParamFieldOffset(uint type) => type switch
    {
        ParamTypeSubTitle => 0x80,
        ParamTypeDetail => 0x100,
        ParamTypeUserParam => 0x500,
        ParamTypeMtime => 0x508,
        _ => 0,
    };

    private static int ParamFieldSize(uint type) => type switch
    {
        ParamTypeTitle or ParamTypeSubTitle => 0x80,
        ParamTypeDetail => 0x400,
        ParamTypeUserParam => sizeof(uint),
        ParamTypeMtime => sizeof(long),
        _ => SaveDataParamSize,
    };

    private static ulong MinimumParamSize(uint type) =>
        type is >= ParamTypeTitle and <= ParamTypeDetail ? 1 : (ulong)ParamFieldSize(type);

    // ---- icons ----
    [SysAbiExport(Nid = "c88Yy54Mx0w", ExportName = "sceSaveDataSaveIcon", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSaveIcon(CpuContext ctx) => TransferIconForMount(ctx, write: true);

    [SysAbiExport(Nid = "cGjO3wM3V28", ExportName = "sceSaveDataLoadIcon", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataLoadIcon(CpuContext ctx) => TransferIconForMount(ctx, write: false);

    private static int TransferIconForMount(CpuContext ctx, bool write)
    {
        // rdi: mount-point string. rsi: SceSaveDataIcon* {buf@+0x00, bufSize@+0x08, dataSize@+0x10}.
        var mountPointAddress = ctx[CpuRegister.Rdi];
        var iconAddress = ctx[CpuRegister.Rsi];
        if (mountPointAddress == 0 || iconAddress == 0 ||
            !TryReadFixedAscii(ctx, mountPointAddress, 16, out var mountPoint) ||
            !ctx.TryReadUInt64(iconAddress + 0x00, out var bufferAddress) ||
            !ctx.TryReadUInt64(iconAddress + 0x08, out var bufferSize))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        MountEntry? entry;
        lock (_mountGate)
        {
            _mounts.TryGetValue(mountPoint, out entry);
        }

        if (entry is null)
        {
            return SetReturn(ctx, OrbisSaveDataErrorNotMounted);
        }

        if (write && entry.ReadOnly)
        {
            return SetReturn(ctx, OrbisSaveDataErrorBadMounted);
        }

        var iconPath = SaveDataStorage.IconPath(entry.SlotDir);
        try
        {
            if (write)
            {
                var length = checked((int)Math.Min(bufferSize, SaveDataIconMaxSize));
                var bytes = ArrayPool<byte>.Shared.Rent(length);
                try
                {
                    if (!ctx.Memory.TryRead(bufferAddress, bytes.AsSpan(0, length)))
                    {
                        return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                    }

                    Directory.CreateDirectory(Path.GetDirectoryName(iconPath)!);
                    File.WriteAllBytes(iconPath, bytes.AsSpan(0, length).ToArray());
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(bytes);
                }

                return SetReturn(ctx, 0);
            }

            if (!File.Exists(iconPath))
            {
                return SetReturn(ctx, OrbisSaveDataErrorNotFound);
            }

            var data = File.ReadAllBytes(iconPath);
            var copy = (int)Math.Min((ulong)data.Length, bufferSize);
            if (bufferAddress != 0 && copy > 0 && !ctx.Memory.TryWrite(bufferAddress, data.AsSpan(0, copy)))
            {
                return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            ctx.TryWriteUInt64(iconAddress + 0x10, (ulong)data.Length); // dataSize
            return SetReturn(ctx, 0);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    // ---- size / progress / abort ----
    [SysAbiExport(Nid = "A1ThglSGUwA", ExportName = "sceSaveDataGetAllSize", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetAllSize(CpuContext ctx)
    {
        var outAddress = ctx[CpuRegister.Rsi];
        long total = 0;
        try
        {
            var titleRoot = ResolveTitleSaveRoot(0, ResolveConfiguredTitleId());
            if (Directory.Exists(titleRoot))
            {
                total = SafeDirectorySize(titleRoot);
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            // Report zero on an unreadable tree rather than fail the query.
        }

        if (outAddress != 0)
        {
            var kib = (ulong)((total + 1023) / 1024);
            ctx.TryWriteUInt64(outAddress, kib);
        }

        return SetReturn(ctx, 0);
    }

    [SysAbiExport(Nid = "ANmSWUiyyGQ", ExportName = "sceSaveDataGetProgress", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetProgress(CpuContext ctx)
    {
        // Our operations complete synchronously, so any in-flight progress is 100%.
        var outAddress = ctx[CpuRegister.Rdi];
        if (outAddress != 0)
        {
            Span<byte> progress = stackalloc byte[sizeof(float)];
            BinaryPrimitives.WriteSingleLittleEndian(progress, 1.0f);
            ctx.Memory.TryWrite(outAddress, progress);
        }

        return SetReturn(ctx, 0);
    }

    [SysAbiExport(Nid = "Wz-4JZfeO9g", ExportName = "sceSaveDataClearProgress", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataClearProgress(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(Nid = "dQ2GohUHXzk", ExportName = "sceSaveDataAbort", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataAbort(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(Nid = "2mfSRGdshtk", ExportName = "sceSaveDataConvert", Target = Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataConvert(CpuContext ctx)
    {
        Volatile.Write(ref _convertProgress, 0.0f);
        var address = ctx[CpuRegister.Rdi];
        if (address == 0 || !TryReadInt32(ctx, address, out var user) ||
            !ctx.TryReadUInt64(address + 8, out var sourcePtr) ||
            !ctx.TryReadUInt64(address + 16, out var destPtr) ||
            !ctx.TryReadUInt64(address + 24, out var blocks) ||
            blocks is < SaveDataBlocksMin or > SaveDataBlocksMax ||
            !TryReadConvertName(ctx, sourcePtr, out var source))
            return SetReturn(ctx, OrbisSaveDataErrorParameter);

        var dest = source;
        if (destPtr != 0 && !TryReadConvertName(ctx, destPtr, out dest))
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        if (user < 0) return SetReturn(ctx, unchecked((int)0x809F0011));

        var title = ResolveConfiguredTitleId();
        var root = ResolveTitleSaveRoot(user, title);
        var sourcePath = SaveDataStorage.SlotDir(root, source);
        var destPath = SaveDataStorage.SlotDir(root, dest);
        using (var operation = BeginSlotOperation(sourcePath, destPtr == 0 ? null : destPath))
        {
            if (!Directory.Exists(sourcePath)) return SetReturn(ctx, OrbisSaveDataErrorNotFound);
            lock (_mountGate)
            {
                if (IsSlotOwnedLocked(operation.SlotDir)) return SetReturn(ctx, OrbisSaveDataErrorMountBusy);
            }
            if (destPtr != 0 && Directory.Exists(destPath)) return SetReturn(ctx, OrbisSaveDataErrorExists);

            var result = 0;
            var eventName = source;
            try
            {
                var metadata = SaveDataStorage.ReadMetadata(sourcePath);
                if (metadata.Blocks == 0)
                {
                    // A save whose size was never recorded (written before mounts recorded blocks) is in the current
                    // format; the next mount records its size. Titles mount as usual after NO_NEED_CONVERT.
                    Volatile.Write(ref _convertProgress, 1.0f);
                    return SetReturn(ctx, OrbisSaveDataErrorNoNeedConvert);
                }

                // A recorded size outside the bounds a mount accepts (MountBlocksMin..Max) is broken.
                if (metadata.Blocks is < MountBlocksMin or > MountBlocksMax)
                    result = unchecked((int)0x809F000F);
                else
                {
                    if (blocks == metadata.Blocks)
                    {
                        Volatile.Write(ref _convertProgress, 1.0f);
                        return SetReturn(ctx, OrbisSaveDataErrorNoNeedConvert);
                    }

                    if (blocks < metadata.Blocks) return SetReturn(ctx, unchecked((int)0x809F0020));
                    if (destPtr != 0) Directory.Move(sourcePath, destPath);
                    try
                    {
                        SaveDataStorage.WriteMetadata(destPath, metadata with { Blocks = blocks });
                    }
                    catch (Exception error) when (error is IOException or UnauthorizedAccessException)
                    {
                        if (destPtr != 0) Directory.Move(destPath, sourcePath);
                        throw;
                    }
                    eventName = dest;
                }
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException)
            {
                result = OrbisSaveDataErrorInternal;
            }

            EnqueueEvent(5, user, title, eventName, result);
            Volatile.Write(ref _convertProgress, 1.0f);
            return SetReturn(ctx, 0);
        }
    }

    private static bool TryReadConvertName(CpuContext ctx, ulong address, out string name)
    {
        name = string.Empty;
        if (address == 0 || !TryReadFixedAscii(ctx, address, SaveDataDirNameSize, out name) ||
            name.Length is 0 or >= SaveDataDirNameSize || name is "." or ".." ||
            name.Any(c => !char.IsAsciiLetterOrDigit(c) && c is not ('_' or '-' or '.' or '@')))
            return false;

        const string memorySlot = "sce_sdmemory";
        var identity = name.AsSpan();
        if (OperatingSystem.IsWindows())
            identity = identity.TrimEnd(". ");

        return !identity.StartsWith(memorySlot, StringComparison.OrdinalIgnoreCase) ||
            identity[memorySlot.Length..] is not ("" or "1" or "2" or "3");
    }

    [SysAbiExport(Nid = "8EA5OMIL1lQ", ExportName = "sceSaveDataGetConvertProgress", Target = Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetConvertProgress(CpuContext ctx)
    {
        var progressAddress = ctx[CpuRegister.Rdi];
        if (progressAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        Span<byte> progress = stackalloc byte[sizeof(float)];
        BinaryPrimitives.WriteSingleLittleEndian(progress, Volatile.Read(ref _convertProgress));
        return ctx.Memory.TryWrite(progressAddress, progress)
            ? SetReturn(ctx, 0)
            : SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    // Cancels a prepared update. Writes go straight to the host directory, so only the prepared state is released.
    [SysAbiExport(Nid = "e6y3WMBYbiM", ExportName = "sceSaveDataCancel", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataCancel(CpuContext ctx)
    {
        var resource = unchecked((int)ctx[CpuRegister.Rdi]);
        lock (_stateGate)
        {
            if (!_transactionResources.Contains(resource))
            {
                return SetReturn(ctx, OrbisSaveDataErrorResourceInvalid);
            }

            _preparedTransactionResources.Remove(resource);
        }

        TraceSaveData($"cancel resource={resource}");
        return SetReturn(ctx, 0);
    }

    [SysAbiExport(Nid = "eBSSNIG6hMk", ExportName = "sceSaveDataGetEventInfo", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetEventInfo(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(Nid = "52pL2GKkdjA", ExportName = "sceSaveDataSetEventInfo", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSetEventInfo(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(Nid = "Z7z6HXWORJY", ExportName = "sceSaveDataSaveIconByPath", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSaveIconByPath(CpuContext ctx) => SetReturn(ctx, 0);

    [SysAbiExport(Nid = "SN7rTPHS+Cg", ExportName = "sceSaveDataGetSaveDataCount", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetSaveDataCount(CpuContext ctx)
    {
        var outAddress = ctx[CpuRegister.Rsi];
        var count = 0;
        try
        {
            var titleRoot = ResolveTitleSaveRoot(0, ResolveConfiguredTitleId());
            if (Directory.Exists(titleRoot))
            {
                foreach (var dir in Directory.EnumerateDirectories(titleRoot))
                {
                    if (!Path.GetFileName(dir).StartsWith("sce_", StringComparison.OrdinalIgnoreCase))
                    {
                        count++;
                    }
                }
            }
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            // Report zero on an unreadable tree.
        }

        if (outAddress != 0)
        {
            TryWriteUInt32(ctx, outAddress, (uint)count);
        }

        return SetReturn(ctx, 0);
    }

    [SysAbiExport(Nid = "pc4guaUPVqA", ExportName = "sceSaveDataGetMountedSaveDataCount", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetMountedSaveDataCount(CpuContext ctx)
    {
        var outAddress = ctx[CpuRegister.Rsi];
        int mounted;
        lock (_mountGate)
        {
            mounted = _mounts.Count;
        }

        if (outAddress != 0)
        {
            TryWriteUInt32(ctx, outAddress, (uint)mounted);
        }

        return SetReturn(ctx, 0);
    }

    // ---- cancel / backup / system-only calls (conversion: sceSaveDataConvert above) ----
    // Neither reference has a body for most of these (anyps5 leaves sceSaveDataCancel and
    // sceSaveDataPrepareForTransferring as "not implemented" stubs; CheckBackupData,
    // RestoreBackupData, GetDataBaseFilePath, DeleteUser and CheckSaveDataVersion appear in
    // neither). Each returns only SDK save data codes, validates only the leading fields its
    // parameter block is known to start with, and writes no output it cannot fill truthfully.

    // sceSaveDataBackup only queues its completion event; no separate backup copy is kept on
    // the host, so there is never a backup to check or restore: NOT_FOUND, outputs untouched.
    [SysAbiExport(Nid = "RQOqDbk3bSU", ExportName = "sceSaveDataCheckBackupData", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataCheckBackupData(CpuContext ctx) => NoBackupData(ctx, "check_backup_data");

    [SysAbiExport(Nid = "lU9YRFsgwSU", ExportName = "sceSaveDataRestoreBackupData", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataRestoreBackupData(CpuContext ctx) => NoBackupData(ctx, "restore_backup_data");

    private static int NoBackupData(CpuContext ctx, string operation)
    {
        // Both parameter blocks start with the user id.
        var paramAddress = ctx[CpuRegister.Rdi];
        if (paramAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, paramAddress, out var userId))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (userId < 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorInvalidLoginUser);
        }

        TraceSaveData($"{operation} user={userId} -> not_found");
        return SetReturn(ctx, OrbisSaveDataErrorNotFound);
    }

    // System-software calls (the save data database and per-user wipe) that an application
    // process is not entitled to: NO_PERMISSION, nothing read, written or deleted.
    [SysAbiExport(Nid = "CWlBd2Ay1M4", ExportName = "sceSaveDataGetDataBaseFilePath", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetDataBaseFilePath(CpuContext ctx) => SetReturn(ctx, OrbisSaveDataErrorNoPermission);

    [SysAbiExport(Nid = "uZqc4JpFdeY", ExportName = "sceSaveDataDeleteUser", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataDeleteUser(CpuContext ctx) => SetReturn(ctx, OrbisSaveDataErrorNoPermission);

    // Saves on the host are always in the current format, so the version check passes.
    [SysAbiExport(Nid = "p6A1adyQi3E", ExportName = "sceSaveDataCheckSaveDataVersion", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataCheckSaveDataVersion(CpuContext ctx) =>
        SetReturn(ctx, ctx[CpuRegister.Rdi] == 0 ? OrbisSaveDataErrorParameter : 0);

    // Precedes sceSaveDataTransferringMount(Ps4); its arguments are unknown (anyps5 stubs it).
    // Transfer data is read in place by the mount, so there is nothing to prepare.
    [SysAbiExport(Nid = "RvID8BVeg+g", ExportName = "sceSaveDataPrepareForTransferring", Target = Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataPrepareForTransferring(CpuContext ctx) => SetReturn(ctx, 0);

    // ---- SaveDataMemory v1 (direct register arguments) ----
    // int sceSaveDataSetupSaveDataMemory(SceUserServiceUserId userId, size_t memorySize, const SceSaveDataParam *param);
    // param is optional and becomes the memory save's metadata. The Get/Set exports take
    // (userId, buf, size, offset).
    [SysAbiExport(Nid = "v7AAAMo0Lz4", ExportName = "sceSaveDataSetupSaveDataMemory", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSetupSaveDataMemory(CpuContext ctx)
    {
        var userId = unchecked((int)ctx[CpuRegister.Rdi]);
        var memorySize = ctx[CpuRegister.Rsi];
        var paramAddress = ctx[CpuRegister.Rdx];
        return SetupSaveDataMemoryCore(ctx, userId, memorySize, resultAddress: 0, "memory-setup", paramAddress);
    }

    [SysAbiExport(Nid = "7Bt5pBC-Aco", ExportName = "sceSaveDataGetSaveDataMemory", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataGetSaveDataMemory(CpuContext ctx) =>
        TransferSaveDataMemoryDirect(ctx, write: false);

    [SysAbiExport(Nid = "h3YURzXGSVQ", ExportName = "sceSaveDataSetSaveDataMemory", Target = Generation.Gen4 | Generation.Gen5, LibraryName = "libSceSaveData")]
    public static int SaveDataSetSaveDataMemory(CpuContext ctx) =>
        TransferSaveDataMemoryDirect(ctx, write: true);

    private static SaveDataMetadata WriteParamMetadata(
        string slotDir, ReadOnlySpan<byte> raw, uint type = ParamTypeAll)
    {
        var metadata = SaveDataStorage.ReadMetadata(slotDir);
        metadata = type switch
        {
            ParamTypeTitle => metadata with { Title = ReadTextField(raw) },
            ParamTypeSubTitle => metadata with { SubTitle = ReadTextField(raw) },
            ParamTypeDetail => metadata with { Detail = ReadTextField(raw) },
            ParamTypeUserParam => metadata with { UserParam = BinaryPrimitives.ReadUInt32LittleEndian(raw) },
            _ => metadata with
            {
                Title = ReadTextField(raw.Slice(0x00, 128)),
                SubTitle = ReadTextField(raw.Slice(0x80, 128)),
                Detail = ReadTextField(raw.Slice(0x100, 1024)),
                UserParam = BinaryPrimitives.ReadUInt32LittleEndian(raw[0x500..]),
            },
        };
        SaveDataStorage.WriteMetadata(slotDir, metadata);
        return metadata;
    }

    private static string ReadTextField(ReadOnlySpan<byte> field)
    {
        var length = field.IndexOf((byte)0);
        if (length < 0)
        {
            length = field.Length;
        }

        return Encoding.UTF8.GetString(field[..length]);
    }

    // The texts a player sees are UTF-8. A text too long for its field ends before the
    // character that does not fit, and the terminator always does.
    private static void WriteTextField(Span<byte> field, string value)
    {
        Encoding.UTF8.GetEncoder().Convert(value, field[..^1], flush: true, out _, out _, out _);
    }

    private static long SafeDirectorySize(string root)
    {
        try
        {
            return Directory.Exists(root) ? GetDirectorySize(root) : 0;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return 0;
        }
    }

    private static DateTime SafeLastWriteUtc(string path)
    {
        try
        {
            return Directory.Exists(path) ? Directory.GetLastWriteTimeUtc(path) : DateTime.UtcNow;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return DateTime.UtcNow;
        }
    }

    [SysAbiExport(
        Nid = "TywrFKCoLGY",
        ExportName = "sceSaveDataInitialize3",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataInitialize3(CpuContext ctx)
    {
        try
        {
            Directory.CreateDirectory(ResolveSaveDataRoot());
            return SetReturn(ctx, 0);
        }
        catch (IOException)
        {
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
        catch (UnauthorizedAccessException unauthorized)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(unauthorized);
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    [SysAbiExport(
        Nid = "dyIhnXq-0SM",
        ExportName = "sceSaveDataDirNameSearch",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    [SysAbiExport(
        Nid = "X4MYzukPc3g",
        ExportName = "sceSaveDataDirNameSearchPs4",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    [SysAbiExport(
        Nid = "PHnuI4LhuRk",
        ExportName = "sceSaveDataDirNameSearch2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataDirNameSearch(CpuContext ctx)
    {
        var condAddress = ctx[CpuRegister.Rdi];
        var resultAddress = ctx[CpuRegister.Rsi];
        if (condAddress == 0 || resultAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadSearchCond(ctx, condAddress, out var cond) ||
            !TryReadSearchResult(ctx, resultAddress, out var result))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (cond.UserId < 0 || cond.SortKey > SortKeyFreeBlocks || cond.SortOrder > SortOrderDescent)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        try
        {
            string titleId;
            if (cond.TitleIdAddress == 0)
            {
                titleId = ResolveConfiguredTitleId();
            }
            else if (!TryReadFixedAscii(ctx, cond.TitleIdAddress, SaveDataTitleIdSize, out titleId))
            {
                return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            var root = ResolveTitleSaveRoot(cond.UserId, titleId);
            var entries = Directory.Exists(root)
                ? EnumerateSaveDirectories(root, cond.Pattern)
                : [];

            entries = SortEntries(entries, cond.SortKey, cond.SortOrder);
            var setNum = result.DirNamesNum == 0
                ? 0
                : Math.Min(result.DirNamesNum, entries.Count);
            if (!TryWriteUInt32(ctx, resultAddress + ResultHitNumOffset, checked((uint)entries.Count)) ||
                !TryWriteUInt32(ctx, resultAddress + ResultSetNumOffset, checked((uint)setNum)))
            {
                return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            if (setNum == 0)
            {
                TraceSaveData($"dir_name_search user={cond.UserId} title={titleId} hits={entries.Count} set=0 root='{root}'");
                return SetReturn(ctx, 0);
            }

            if (result.DirNamesAddress == 0)
            {
                return SetReturn(ctx, OrbisSaveDataErrorParameter);
            }

            for (var i = 0; i < setNum; i++)
            {
                var entry = entries[i];
                if (!TryWriteFixedAscii(
                        ctx,
                        result.DirNamesAddress + ((ulong)i * SaveDataDirNameSize),
                        SaveDataDirNameSize,
                        entry.Name) ||
                    (result.ParamsAddress != 0 &&
                     !TryWriteParam(ctx, result.ParamsAddress + ((ulong)i * SaveDataParamSize), entry)) ||
                    (result.InfosAddress != 0 &&
                     !TryWriteSearchInfo(ctx, result.InfosAddress + ((ulong)i * SaveDataSearchInfoSize), entry)))
                {
                    return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                }
            }

            TraceSaveData($"dir_name_search user={cond.UserId} title={titleId} hits={entries.Count} set={setNum} root='{root}'");
            return SetReturn(ctx, 0);
        }
        catch (IOException)
        {
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
        catch (UnauthorizedAccessException unauthorized)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(unauthorized);
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
    }

    [SysAbiExport(
        Nid = "ZP4e7rlzOUk",
        ExportName = "sceSaveDataMount3",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataMount3(CpuContext ctx)
    {
        var mountAddress = ctx[CpuRegister.Rdi];
        var resultAddress = ctx[CpuRegister.Rsi];
        if (mountAddress == 0 || resultAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, mountAddress, out var userId) ||
            !ctx.TryReadUInt64(mountAddress + 0x08, out var dirNameAddress) ||
            !ctx.TryReadUInt64(mountAddress + 0x10, out var blocks) ||
            !ctx.TryReadUInt64(mountAddress + 0x18, out var systemBlocks) ||
            !TryReadUInt32(ctx, mountAddress + 0x20, out var mountMode) ||
            !TryReadInt32(ctx, mountAddress + 0x28, out var resource) ||
            dirNameAddress == 0 ||
            !TryReadFixedAscii(ctx, dirNameAddress, SaveDataDirNameSize, out var dirName))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        return MountSaveData(
            ctx,
            "mount3",
            userId,
            ResolveConfiguredTitleId(),
            dirName,
            blocks,
            systemBlocks,
            mountMode,
            resource,
            resultAddress);
    }

    private static int MountSaveData(
        CpuContext ctx,
        string operation,
        int userId,
        string titleId,
        string dirName,
        ulong blocks,
        ulong systemBlocks,
        uint mountMode,
        int resource,
        ulong resultAddress)
    {
        if (userId < 0)
        {
            // Both references reject a negative user id with INVALID_LOGIN_USER.
            return SetReturn(ctx, OrbisSaveDataErrorInvalidLoginUser);
        }

        if (string.IsNullOrWhiteSpace(titleId) || !IsValidDirName(dirName))
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        var create = (mountMode & MountModeCreate) != 0;
        var createIfMissing = (mountMode & MountModeCreate2) != 0;
        var open = !create && !createIfMissing &&
            (mountMode & (MountModeReadOnly | MountModeReadWrite)) != 0;
        if (!create && !createIfMissing && !open)
        {
            // anyps5 returns PARAMETER for a mode with no access or create bit; KytyPS5 aborts.
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        try
        {
            var sanitizedTitleId = SanitizePathSegment(titleId.Trim());
            // Host I/O on the slot is serialized with delete, convert and the memory save (BeginSlotOperation), and the
            // mount point stays reserved, unpublished, until the mount completes.
            using var slotOperation = BeginSlotOperation(
                SaveDataStorage.SlotDir(ResolveTitleSaveRoot(userId, sanitizedTitleId), dirName));
            var savePath = slotOperation.SlotDir;
            string mountPoint;
            bool existed;
            lock (_mountGate)
            {
                // Creating a save that exists is EXISTS even while it is mounted: the existence check comes before
                // the BUSY check (upstream 3b5896ee4).
                existed = Directory.Exists(savePath);

                // The save exists, but it could not be put back (FinishInterruptedUndos reported it). A new one in its place
                // would hide it.
                if (!existed && SaveDataStorage.HasOpenUndo(savePath))
                {
                    TraceSaveData($"{operation}.open_undo user={userId} title={titleId} dir={dirName}");
                    return SetReturn(ctx, OrbisSaveDataErrorInternal);
                }

                if (existed && create)
                {
                    return SetReturn(ctx, OrbisSaveDataErrorExists);
                }

                // A save is busy while the same user already holds it, published or reserved. The SDK keys a mount
                // by user and directory, so another user's mount of the same name is not BUSY (host saves are not
                // split by user). For one user, the slot path is compared case-insensitively (save roots can be
                // case-insensitive) and the guest directory name is exclusive across title roots, which a
                // transferring mount of another title reaches (upstream 3b5896ee4).
                if (IsSlotHeldByUserLocked(userId, savePath, dirName))
                {
                    TraceSaveData($"{operation}.busy user={userId} title={titleId} dir={dirName} mount_mode=0x{mountMode:X}");
                    return SetReturn(ctx, OrbisSaveDataErrorMountBusy);
                }

                var freePoint = Enumerable.Range(0, SaveDataMountMaxCount)
                    .Select(index => $"/savedata{index}")
                    .FirstOrDefault(point => !_mounts.ContainsKey(point) &&
                        !_slotOperations.Values.Any(pending => pending.MountPoint == point));
                if (freePoint is null)
                {
                    return SetReturn(ctx, OrbisSaveDataErrorMountFull);
                }

                if (!existed && open)
                {
                    TraceSaveData($"{operation}.not_found user={userId} title={titleId} dir={dirName} mount_mode=0x{mountMode:X} root='{savePath}'");
                    return SetReturn(ctx, OrbisSaveDataErrorNotFound);
                }

                mountPoint = freePoint;
                _slotOperations[savePath] = (mountPoint, dirName, userId);
            }

            var creating = !existed;
            var recordsBlocks = creating ||
                (blocks != 0 && SaveDataStorage.ReadMetadata(savePath).Blocks == 0);
            if (recordsBlocks && (blocks < MountBlocksMin || blocks > MountBlocksMax))
            {
                TraceSaveData($"{operation}.bad_blocks user={userId} dir={dirName} blocks={blocks}");
                return SetReturn(ctx, OrbisSaveDataErrorParameter);
            }

            if (creating)
            {
                var requiredBlocks = GetMissingBlocks(savePath, blocks);
                if (requiredBlocks != 0)
                {
                    // The SDK reports how many more blocks the file system needs in
                    // requiredBlocks; neither reference ever returns NO_SPACE_FS. Only
                    // that field is written, the rest of the result is left as it was.
                    TraceSaveData($"{operation}.no_space user={userId} dir={dirName} blocks={blocks} required={requiredBlocks}");
                    return ctx.TryWriteUInt64(resultAddress + MountResultRequiredBlocksOffset, requiredBlocks)
                        ? SetReturn(ctx, OrbisSaveDataErrorNoSpaceFs)
                        : SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                }

                Directory.CreateDirectory(savePath);
            }

            var slotBlocks = ResolveSlotBlocks(savePath, recordsBlocks ? blocks : 0);
            Span<byte> result = stackalloc byte[MountResultSize];
            result.Clear();
            WriteAscii(result[..16], mountPoint);
            BinaryPrimitives.WriteUInt32LittleEndian(
                result[MountResultStatusOffset..],
                creating ? MountStatusCreated : 0u);
            if (!ctx.Memory.TryWrite(resultAddress, result))
            {
                return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            var entry = new MountEntry(savePath, dirName, userId, sanitizedTitleId, slotBlocks, mountMode);
            KernelMemoryCompatExports.RegisterGuestPathMount(mountPoint, savePath, entry.ReadOnly);
            lock (_mountGate)
            {
                _mounts[mountPoint] = entry;
            }

            TraceSaveData(
                $"{operation} user={userId} title={sanitizedTitleId} dir={dirName} blocks={blocks} " +
                $"system_blocks={systemBlocks} mount_mode=0x{mountMode:X} read_only={entry.ReadOnly} " +
                $"resource={resource} mount_point={mountPoint} created={creating} root='{savePath}'");
            return SetReturn(ctx, 0);
        }
        catch (IOException)
        {
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
        catch (UnauthorizedAccessException unauthorized)
        {
            SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked(unauthorized);
            return SetReturn(ctx, OrbisSaveDataErrorInternal);
        }
        catch (ArgumentException)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }
    }

    // Blocks the host file system lacks for a new save of `blocks` blocks, 0 when it fits
    // or when the free space cannot be determined.
    private static ulong GetMissingBlocks(string savePath, ulong blocks)
    {
        var free = HostFreeBytesProvider(ResolveSaveDataRoot());
        if (free is not { } freeBytes || freeBytes < 0)
        {
            return 0;
        }

        var neededBytes = blocks * SaveDataBlockSize;
        var available = (ulong)freeBytes;
        return neededBytes <= available
            ? 0
            : (neededBytes - available + SaveDataBlockSize - 1) / SaveDataBlockSize;
    }

    // An empty name, "." or "..", or one with a path separator or drive colon is not a save
    // directory name (anyps5 rejects exactly these with PARAMETER).
    private static bool IsValidDirName(string dirName) =>
        !string.IsNullOrWhiteSpace(dirName) &&
        dirName is not "." and not ".." &&
        dirName.IndexOfAny(['/', '\\', ':']) < 0;

    [SysAbiExport(
        Nid = "WAzWTZm1H+I",
        ExportName = "sceSaveDataTransferringMount",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataTransferringMount(CpuContext ctx)
    {
        var mountAddress = ctx[CpuRegister.Rdi];
        var resultAddress = ctx[CpuRegister.Rsi];
        if (mountAddress == 0 || resultAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, mountAddress, out var userId) ||
            !ctx.TryReadUInt64(mountAddress + 0x08, out var titleIdAddress) ||
            !ctx.TryReadUInt64(mountAddress + 0x10, out var dirNameAddress) ||
            titleIdAddress == 0 ||
            dirNameAddress == 0 ||
            !TryReadFixedAscii(ctx, titleIdAddress, SaveDataTitleIdSize, out var titleId) ||
            !TryReadFixedAscii(ctx, dirNameAddress, SaveDataDirNameSize, out var dirName))
        {
            return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        return MountSaveData(
            ctx,
            "transferring_mount",
            userId,
            titleId,
            dirName,
            0,
            0,
            MountModeReadOnly,
            0,
            resultAddress);
    }

    [SysAbiExport(
        Nid = "RjMlsR8EXrw",
        ExportName = "sceSaveDataTransferringMountPs4",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataTransferringMountPs4(CpuContext ctx) => SaveDataTransferringMount(ctx);

    [SysAbiExport(
        Nid = "gjRZNnw0JPE",
        ExportName = "sceSaveDataCreateTransactionResource",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataCreateTransactionResource(CpuContext ctx)
    {
        var size = unchecked((uint)ctx[CpuRegister.Rdi]);
        int resource;
        lock (_stateGate)
        {
            if (_transactionResources.Count >= TransactionResourceMaxCount)
            {
                return SetReturn(ctx, OrbisSaveDataErrorResourceFull);
            }

            resource = _nextTransactionResource++;
            _transactionResources.Add(resource);
        }

        TraceSaveData($"create_transaction_resource size=0x{size:X} resource={resource}");
        return SetReturn(ctx, resource);
    }

    [SysAbiExport(
        Nid = "lJUQuaKqoKY",
        ExportName = "sceSaveDataDeleteTransactionResource",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataDeleteTransactionResource(CpuContext ctx)
    {
        var resource = unchecked((int)ctx[CpuRegister.Rdi]);
        lock (_stateGate)
        {
            if (!_transactionResources.Contains(resource))
            {
                return SetReturn(ctx, OrbisSaveDataErrorResourceInvalid);
            }

            if (_preparedTransactionResources.ContainsKey(resource))
            {
                return SetReturn(ctx, OrbisSaveDataErrorResourceBusy);
            }

            _transactionResources.Remove(resource);
            _preparedTransactionResources.Remove(resource);
        }

        TraceSaveData($"delete_transaction_resource resource={resource}");
        return SetReturn(ctx, 0);
    }

    [SysAbiExport(
        Nid = "uW4vfTwMQVo",
        ExportName = "sceSaveDataUmount2",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataUmount2(CpuContext ctx)
    {
        var mode = unchecked((uint)ctx[CpuRegister.Rdi]);
        return UmountSaveData(ctx, ctx[CpuRegister.Rsi], mode);
    }

    private static void EndPreparedUpdates(string mountPoint)
    {
        lock (_stateGate)
        {
            foreach (var resource in _preparedTransactionResources.Where(prepared => prepared.Value == mountPoint).Select(prepared => prepared.Key).ToArray())
            {
                _preparedTransactionResources.Remove(resource);
            }
        }
    }

    // All mounts of a save share the one state kept for it (another user can mount a save that is already mounted). The
    // first prepared update keeps the state, and it stays until the last mount that can still undo lets go of it: an update
    // prepared meanwhile keeps no newer state, a commit or a plain unmount does not delete it for the others, and a discard
    // keeps what it put back for them. So a discard also drops what another mount committed since then.
    private static bool CanUndoLocked(string slotDir) =>
        _mounts.Values.Any(mount => mount.CanUndo && SlotPathComparer.Equals(mount.SlotDir, slotDir));

    // For a mount that no longer needs the kept state. A copy that cannot be deleted does no harm: the next update of this
    // save deletes it or moves it aside.
    private static void DropUndoLocked(MountEntry entry)
    {
        if (CanUndoLocked(entry.SlotDir))
        {
            return;
        }

        try
        {
            SaveDataStorage.DropUndo(entry.SlotDir);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"[SAVEDATA][WARN] Cannot delete the earlier state of '{entry.DirName}': {exception.Message}");
        }
    }

    // The undo used up the kept state. This save is back in it, so another mount that can undo gets a copy of the save.
    private static void KeepForOtherMountsLocked(MountEntry entry)
    {
        if (!CanUndoLocked(entry.SlotDir))
        {
            return;
        }

        try
        {
            SaveDataStorage.KeepForUndo(entry.SlotDir);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            // The discard of the other mount finds no state then, and fails.
            Console.Error.WriteLine($"[SAVEDATA][ERROR] Cannot keep the state of '{entry.DirName}' for its other mount: {exception.Message}");
        }
    }

    private static int UmountSaveData(CpuContext ctx, ulong mountPointAddress, uint mode)
    {
        if (mountPointAddress == 0)
        {
            return SetReturn(ctx, OrbisSaveDataErrorParameter);
        }

        if (mountPointAddress != 0 && TryReadFixedAscii(ctx, mountPointAddress, 16, out var mountPoint) &&
            !string.IsNullOrEmpty(mountPoint))
        {
            MountEntry? entry;
            lock (_mountGate)
            {
                if (!_mounts.Remove(mountPoint, out entry))
                {
                    return SetReturn(ctx, OrbisSaveDataErrorNotMounted);
                }

                // Under the gate, so a mount that reuses the point cannot be undone by this umount.
                KernelMemoryCompatExports.UnregisterGuestPathMount(mountPoint);

                // An update cannot outlive its mount, whatever the mode. A resource that stayed prepared here could
                // never be deleted again (busy), and after 16 of them no new one could be created.
                EndPreparedUpdates(mountPoint);

                if (entry.CanUndo && (mode & UmountModeDiscard) != 0)
                {
                    try
                    {
                        SaveDataStorage.Undo(entry.SlotDir);
                    }
                    catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
                    {
                        Console.Error.WriteLine($"[SAVEDATA][ERROR] Cannot discard what the game wrote to '{entry.DirName}': {exception.Message}");
                        return SetReturn(ctx, OrbisSaveDataErrorInternal);
                    }
                    finally
                    {
                        KernelMemoryCompatExports.ForgetHostTree(entry.SlotDir);
                    }

                    KeepForOtherMountsLocked(entry);
                }
                else if (entry.CanUndo)
                {
                    DropUndoLocked(entry);
                }
            }

            // Only sceSaveDataPrepare keeps an earlier state. Without it, or after a commit, there is none to go back to.
            if (!entry.CanUndo && (mode & UmountModeDiscard) != 0 && Interlocked.Increment(ref _discardWarnings) is var warnings && warnings <= MaxDiscardWarnings)
            {
                Console.Error.WriteLine($"[SAVEDATA][WARN] The game unmounts '{entry.DirName}' and asks to discard what it wrote (mode 0x{mode:X}), but no update is prepared. SharpEmu keeps the writes.");
            }

            if ((mode & UmountModeBackup) != 0)
            {
                EnqueueEvent(EventTypeUmountBackupEnd, entry.UserId, entry.TitleId, entry.DirName);
            }

            TraceSaveData($"umount mount='{mountPoint}' mode=0x{mode:X}");
            return SetReturn(ctx, 0);
        }

        return SetReturn(ctx, (int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
    }

    private static bool TryReadSearchCond(CpuContext ctx, ulong address, out SearchCond cond)
    {
        cond = default;
        if (!TryReadInt32(ctx, address, out var userId) ||
            !ctx.TryReadUInt64(address + 0x08, out var titleIdAddress) ||
            !ctx.TryReadUInt64(address + 0x10, out var dirNameAddress) ||
            !TryReadUInt32(ctx, address + 0x18, out var sortKey) ||
            !TryReadUInt32(ctx, address + 0x1C, out var sortOrder))
        {
            return false;
        }

        string pattern;
        if (dirNameAddress == 0)
        {
            pattern = string.Empty;
        }
        else if (!TryReadFixedAscii(ctx, dirNameAddress, SaveDataDirNameSize, out pattern))
        {
            return false;
        }

        cond = new SearchCond(userId, titleIdAddress, pattern, sortKey, sortOrder);
        return true;
    }

    private static bool TryReadSearchResult(CpuContext ctx, ulong address, out SearchResult result)
    {
        result = default;
        if (!ctx.TryReadUInt64(address + ResultDirNamesOffset, out var dirNamesAddress) ||
            !TryReadUInt32(ctx, address + ResultDirNamesNumOffset, out var dirNamesNum) ||
            !ctx.TryReadUInt64(address + ResultParamsOffset, out var paramsAddress) ||
            !ctx.TryReadUInt64(address + ResultInfosOffset, out var infosAddress))
        {
            return false;
        }

        result = new SearchResult(dirNamesAddress, dirNamesNum, paramsAddress, infosAddress);
        return true;
    }

    private static List<SaveEntry> EnumerateSaveDirectories(string root, string pattern)
    {
        var entries = new List<SaveEntry>();
        foreach (var directory in Directory.EnumerateDirectories(root))
        {
            var name = Path.GetFileName(directory);
            if (string.IsNullOrWhiteSpace(name) ||
                name.StartsWith("sce_", StringComparison.OrdinalIgnoreCase) ||
                (!string.IsNullOrEmpty(pattern) && !MatchPattern(name, pattern)))
            {
                continue;
            }

            var info = new DirectoryInfo(directory);
            entries.Add(new SaveEntry(name, directory, info.LastWriteTimeUtc));
        }

        return entries;
    }

    private static List<SaveEntry> SortEntries(List<SaveEntry> entries, uint sortKey, uint sortOrder)
    {
        IOrderedEnumerable<SaveEntry> sorted = sortKey switch
        {
            3 => entries.OrderBy(entry => entry.LastWriteUtc),
            _ => entries.OrderBy(entry => entry.Name, StringComparer.OrdinalIgnoreCase),
        };

        var list = sorted.ToList();
        if (sortOrder == SortOrderDescent)
        {
            list.Reverse();
        }

        return list;
    }

    // Host save lookup for the save data dialog: the slot of `dirName` for the given user
    // and title (the running title when titleId is empty), if it exists.
    internal static bool TryFindSave(
        int userId,
        string? titleId,
        string dirName,
        out string slotDir,
        out DateTime lastWriteUtc)
    {
        slotDir = string.Empty;
        lastWriteUtc = default;
        if (!IsValidDirName(dirName))
        {
            return false;
        }

        try
        {
            var title = string.IsNullOrWhiteSpace(titleId)
                ? ResolveConfiguredTitleId()
                : SanitizePathSegment(titleId.Trim());
            var candidate = SaveDataStorage.SlotDir(ResolveTitleSaveRoot(userId, title), dirName);
            if (!Directory.Exists(candidate))
            {
                return false;
            }

            slotDir = candidate;
            lastWriteUtc = SafeLastWriteUtc(candidate);
            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return false;
        }
    }

    // The SceSaveDataParam (0x530 bytes) a search reports for an existing save.
    internal static byte[] BuildSaveParam(string slotDir, string dirName, DateTime lastWriteUtc) =>
        BuildParam(new SaveEntry(dirName, slotDir, lastWriteUtc));

    private static bool TryWriteParam(CpuContext ctx, ulong address, SaveEntry entry) =>
        ctx.Memory.TryWrite(address, BuildParam(entry));

    private static byte[] BuildParam(SaveEntry entry)
    {
        var metadata = SaveDataStorage.ReadMetadata(entry.Path);
        return BuildParam(
            string.IsNullOrEmpty(metadata.Detail) ? metadata with { Detail = entry.Name } : metadata, entry.LastWriteUtc);
    }

    private static byte[] BuildParam(SaveDataMetadata metadata, DateTime lastWriteUtc)
    {
        var param = new byte[SaveDataParamSize];
        WriteTextField(param.AsSpan(0x00, 128), metadata.Title);
        WriteTextField(param.AsSpan(0x80, 128), metadata.SubTitle);
        WriteTextField(param.AsSpan(0x100, 1024), metadata.Detail);
        BinaryPrimitives.WriteUInt32LittleEndian(param.AsSpan(0x500), metadata.UserParam);
        BinaryPrimitives.WriteInt64LittleEndian(
            param.AsSpan(0x508, sizeof(long)),
            new DateTimeOffset(lastWriteUtc).ToUnixTimeSeconds());
        return param;
    }

    private static bool TryWriteSearchInfo(CpuContext ctx, ulong address, SaveEntry entry)
    {
        var usedBlocks = GetUsedBlocks(GetDirectorySize(entry.Path));
        var blocks = SlotBlocks(entry.Path, usedBlocks);
        Span<byte> info = stackalloc byte[SaveDataSearchInfoSize];
        info.Clear();
        BinaryPrimitives.WriteUInt64LittleEndian(info[0x00..], blocks);
        BinaryPrimitives.WriteUInt64LittleEndian(info[0x08..], GetFreeBlocks(blocks, usedBlocks));
        return ctx.Memory.TryWrite(address, info);
    }

    private static ulong ClampBlocks(ulong blocks) => Math.Clamp(blocks, SaveDataBlocksMin, SaveDataBlocksMax);

    private static ulong SlotBlocks(string slotDir, ulong usedBlocks)
    {
        var blocks = SaveDataStorage.ReadMetadata(slotDir).Blocks;
        return blocks != 0 ? blocks : ClampBlocks(usedBlocks);
    }

    private static ulong ResolveSlotBlocks(string slotDir, ulong requestedBlocks)
    {
        var metadata = SaveDataStorage.ReadMetadata(slotDir);
        if (metadata.Blocks != 0)
        {
            return metadata.Blocks;
        }

        // A nonzero request was already validated against the mount bounds; a save without
        // one takes its size from what it holds.
        var usedBlocks = GetUsedBlocks(SafeDirectorySize(slotDir));
        var blocks = requestedBlocks != 0
            ? Math.Max(requestedBlocks, usedBlocks)
            : ClampBlocks(usedBlocks);
        SaveDataStorage.WriteMetadata(slotDir, metadata with { Blocks = blocks });
        return blocks;
    }

    private static ulong GetUsedBlocks(long byteCount)
    {
        if (byteCount <= 0)
        {
            return 0;
        }

        return checked(((ulong)byteCount + SaveDataBlockSize - 1) / SaveDataBlockSize);
    }

    private static ulong GetFreeBlocks(ulong blocks, ulong usedBlocks) =>
        usedBlocks >= blocks ? 0 : blocks - usedBlocks;

    private static long GetDirectorySize(string root)
    {
        long total = 0;
        foreach (var file in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            total += new FileInfo(file).Length;
        }

        return total;
    }

    // A title id or save directory name that names one folder: letters, digits and "_-.@", and not "." or "..".
    private static bool IsPathComponent(string name) =>
        name.Length != 0 && name is not ("." or "..") &&
        name.All(static ch => char.IsAsciiLetterOrDigit(ch) || ch is '_' or '-' or '.' or '@');

    private static bool MatchPattern(string value, string pattern) =>
        MatchPattern(value.AsSpan(), pattern.AsSpan());

    private static bool MatchPattern(ReadOnlySpan<char> value, ReadOnlySpan<char> pattern)
    {
        if (pattern.IsEmpty)
        {
            return value.IsEmpty;
        }

        if (pattern[0] == '%')
        {
            for (var i = 0; i <= value.Length; i++)
            {
                if (MatchPattern(value[i..], pattern[1..]))
                {
                    return true;
                }
            }

            return false;
        }

        if (value.IsEmpty)
        {
            return false;
        }

        if (pattern[0] == '_' ||
            char.ToUpperInvariant(pattern[0]) == char.ToUpperInvariant(value[0]))
        {
            return MatchPattern(value[1..], pattern[1..]);
        }

        return false;
    }

    // Saves are keyed by title id only (single-user emulation) under
    // user/savedata/<titleId>/; userId is accepted for API fidelity but not
    // part of the host path.
    private static string ResolveTitleSaveRoot(int userId, string titleId)
    {
        var titleRoot = SaveDataStorage.TitleRoot(ResolveSaveDataRoot(), titleId);
        FinishInterruptedUndos(titleRoot);
        return titleRoot;
    }

    // Slots and title folders whose undo could not be finished, each reported once. Under the mount gate.
    private static readonly HashSet<string> _reportedOpenUndos = new(StringComparer.Ordinal);

    // An earlier run may have died inside an undo. Every look for a title's saves comes here, so what failed is tried again.
    // This run's own undos hold the mount gate too, so none of them is taken for one that was cut short.
    private static void FinishInterruptedUndos(string titleRoot)
    {
        lock (_mountGate)
        {
            try
            {
                foreach (var (slotDir, error) in SaveDataStorage.FinishInterruptedUndos(titleRoot))
                {
                    if (error is null)
                    {
                        _reportedOpenUndos.Remove(slotDir);
                        KernelMemoryCompatExports.ForgetHostTree(slotDir);
                        Console.Error.WriteLine($"[SAVEDATA][WARN] The undo of an update of '{Path.GetFileName(slotDir)}' was cut short. The save is now back to its earlier state.");
                    }
                    else if (_reportedOpenUndos.Add(slotDir))
                    {
                        Console.Error.WriteLine($"[SAVEDATA][WARN] Cannot put '{slotDir}' back to its earlier state, so the game cannot mount this save. SharpEmu tries again at the next save data call: {error.Message}");
                    }
                }
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                if (_reportedOpenUndos.Add(titleRoot))
                {
                    Console.Error.WriteLine($"[SAVEDATA][ERROR] Cannot look for interrupted undos in '{Path.Combine(titleRoot, SaveDataStorage.UndoFolder)}': {exception.Message}");
                }
            }
        }
    }

    private static string ResolveSaveDataMemoryPath(int userId, uint slotId = 0) =>
        SaveDataStorage.MemoryPath(ResolveTitleSaveRoot(userId, ResolveConfiguredTitleId()), slotId);

    private readonly record struct MemoryData(ulong Buffer, ulong Size, ulong Offset);

    private static bool TryReadMemoryData(CpuContext ctx, ulong address, out MemoryData data)
    {
        ulong size = 0, offset = 0;
        var read = ctx.TryReadUInt64(address, out var buffer) &&
            ctx.TryReadUInt64(address + 0x08, out size) &&
            ctx.TryReadUInt64(address + 0x10, out offset);
        data = new MemoryData(buffer, size, offset);
        return read;
    }

    /// <summary>
    /// Finishes what the saves of every title still need (interrupted undos, the old folder layout) before the first
    /// save call would: a sandboxed game reaches its own saves only.
    /// </summary>
    public static void FinishSaveUpkeep() => _ = ResolveSaveDataRoot();

    private static string ResolveSaveDataRoot()
    {
        var root = SaveDataStorage.Root();
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("SHARPEMU_SAVEDATA_DIR")) &&
            Interlocked.Exchange(ref _legacySaveMigrationChecked, 1) == 0)
        {
            try
            {
                // The undos first: a save whose undo was cut short has no folder, and is not to be taken for a missing one.
                if (Directory.Exists(root))
                {
                    foreach (var titleRoot in Directory.EnumerateDirectories(root).ToArray())
                    {
                        FinishInterruptedUndos(titleRoot);
                    }
                }

                SaveDataStorage.MigrateLegacyLayout(root);
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                if (exception is UnauthorizedAccessException)
                {
                    SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
                }

                TraceSaveData($"migration_failed root='{root}' error='{exception.Message}'");
            }
        }

        return root;
    }

    private static string ResolveConfiguredTitleId()
    {
        lock (_stateGate)
        {
            if (!string.IsNullOrWhiteSpace(_titleId))
            {
                return _titleId;
            }
        }

        var app0Root = Environment.GetEnvironmentVariable("SHARPEMU_APP0_DIR");
        var app0Name = string.IsNullOrWhiteSpace(app0Root)
            ? null
            : Path.GetFileName(Path.TrimEndingDirectorySeparator(app0Root));
        if (!string.IsNullOrWhiteSpace(app0Name))
        {
            var candidate = app0Name.Split('-', StringSplitOptions.RemoveEmptyEntries)[0];
            if (!string.IsNullOrWhiteSpace(candidate))
            {
                return SanitizePathSegment(candidate);
            }
        }

        return "default";
    }

    private static string SanitizePathSegment(string value) => SaveDataStorage.Sanitize(value);

    private static bool TryReadFixedAscii(CpuContext ctx, ulong address, int length, out string value)
    {
        value = string.Empty;
        Span<byte> buffer = stackalloc byte[length];
        if (!ctx.Memory.TryRead(address, buffer))
        {
            return false;
        }

        var stringLength = buffer.IndexOf((byte)0);
        if (stringLength < 0)
        {
            stringLength = buffer.Length;
        }

        value = Encoding.ASCII.GetString(buffer[..stringLength]);
        return true;
    }

    private static bool TryWriteFixedAscii(CpuContext ctx, ulong address, int length, string value)
    {
        Span<byte> buffer = stackalloc byte[length];
        buffer.Clear();
        WriteAscii(buffer, value);
        return ctx.Memory.TryWrite(address, buffer);
    }

    private static void WriteAscii(Span<byte> destination, string value)
    {
        var count = Math.Min(value.Length, Math.Max(0, destination.Length - 1));
        for (var i = 0; i < count; i++)
        {
            var ch = value[i];
            destination[i] = ch <= 0x7F ? (byte)ch : (byte)'?';
        }
    }

    private static void WriteFixedAscii(
        Span<byte> destination,
        string value,
        int maxContentLength)
    {
        var count = Math.Min(value.Length, Math.Min(destination.Length, maxContentLength));
        for (var i = 0; i < count; i++)
        {
            var ch = value[i];
            destination[i] = ch <= 0x7F ? (byte)ch : (byte)'?';
        }
    }

    private static bool TryReadInt32(CpuContext ctx, ulong address, out int value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(int)];
        if (!ctx.Memory.TryRead(address, bytes))
        {
            value = 0;
            return false;
        }

        value = BinaryPrimitives.ReadInt32LittleEndian(bytes);
        return true;
    }

    private static bool TryReadUInt32(CpuContext ctx, ulong address, out uint value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        if (!ctx.Memory.TryRead(address, bytes))
        {
            value = 0;
            return false;
        }

        value = BinaryPrimitives.ReadUInt32LittleEndian(bytes);
        return true;
    }

    private static bool TryWriteUInt32(CpuContext ctx, ulong address, uint value)
    {
        Span<byte> bytes = stackalloc byte[sizeof(uint)];
        BinaryPrimitives.WriteUInt32LittleEndian(bytes, value);
        return ctx.Memory.TryWrite(address, bytes);
    }

    private static int SetReturn(CpuContext ctx, int result)
    {
        ctx[CpuRegister.Rax] = unchecked((ulong)result);
        return result;
    }

    private static void TraceSaveData(string message)
    {
        if (string.Equals(Environment.GetEnvironmentVariable("SHARPEMU_LOG_SAVEDATA"), "1", StringComparison.Ordinal))
        {
            Console.Error.WriteLine($"[LOADER][TRACE] savedata.{message}");
        }
    }

    private readonly record struct SearchCond(
        int UserId,
        ulong TitleIdAddress,
        string Pattern,
        uint SortKey,
        uint SortOrder);

    private readonly record struct SearchResult(
        ulong DirNamesAddress,
        uint DirNamesNum,
        ulong ParamsAddress,
        ulong InfosAddress);

    private readonly record struct SaveEntry(string Name, string Path, DateTime LastWriteUtc);

    internal static SaveDataDialogSlot? DescribeDialogSlot(int userId, string? titleId, string dirName)
    {
        try
        {
            var resolvedTitleId = string.IsNullOrWhiteSpace(titleId)
                ? ResolveConfiguredTitleId()
                : SanitizePathSegment(titleId);
            var slotDir = SaveDataStorage.SlotDir(ResolveTitleSaveRoot(userId, resolvedTitleId), dirName);
            if (!Directory.Exists(slotDir))
            {
                return null;
            }

            var lastWriteUtc = Directory.GetLastWriteTimeUtc(slotDir);
            long sizeBytes = 0;
            foreach (var file in new DirectoryInfo(slotDir).EnumerateFiles("*", SearchOption.AllDirectories))
            {
                sizeBytes += file.Length;
                if (file.LastWriteTimeUtc > lastWriteUtc)
                {
                    lastWriteUtc = file.LastWriteTimeUtc;
                }
            }

            var iconPath = SaveDataStorage.IconPath(slotDir);
            return new SaveDataDialogSlot(
                dirName,
                slotDir,
                SaveDataStorage.ReadMetadata(slotDir),
                lastWriteUtc,
                sizeBytes,
                File.Exists(iconPath) ? iconPath : null);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return null;
        }
    }

    // GetFullPath applies the host's normal path rules, including Win32 trailing dots and spaces.
    private static string SlotIdentity(string path) => Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));

    private static SlotOperation BeginSlotOperation(string path, string? destination = null)
    {
        var slotDir = SlotIdentity(path);
        var destDir = destination == null ? null : SlotIdentity(destination);
        lock (_mountGate)
        {
            while (_slotOperations.ContainsKey(slotDir) || (destDir != null && _slotOperations.ContainsKey(destDir)))
                Monitor.Wait(_mountGate);

            _slotOperations[slotDir] = default;
            if (destDir != null) _slotOperations[destDir] = default;
        }
        return new SlotOperation(slotDir, destDir);
    }

    private readonly record struct SlotOperation(string SlotDir, string? Destination) : IDisposable
    {
        public void Dispose()
        {
            lock (_mountGate)
            {
                _slotOperations.Remove(SlotDir);
                if (Destination != null) _slotOperations.Remove(Destination);
                Monitor.PulseAll(_mountGate);
            }
        }
    }

    private static void WaitForSlotOperationsLocked()
    {
        while (_slotOperations.Count != 0) Monitor.Wait(_mountGate);
    }

    private static bool IsSlotMountedLocked(string slotDir) =>
        _mounts.Values.Any(mount => SlotPathComparer.Equals(mount.SlotDir, slotDir));

    private static bool IsSlotHeldByUserLocked(int userId, string slotDir, string dirName) =>
        _mounts.Values.Any(mount => mount.UserId == userId &&
            (SlotPathComparer.Equals(mount.SlotDir, slotDir) || mount.DirName == dirName)) ||
        _slotOperations.Any(pending => pending.Value.DirName != null && pending.Value.UserId == userId &&
            (SlotPathComparer.Equals(pending.Key, slotDir) || pending.Value.DirName == dirName));

    private static bool IsSlotOwnedLocked(string slotDir) =>
        _memorySlots.Contains(slotDir) || IsSlotMountedLocked(slotDir);

    internal static bool IsDialogSlotMounted(SaveDataDialogSlot slot)
    {
        var slotDir = SlotIdentity(slot.SlotDir);
        lock (_mountGate) return IsSlotOwnedLocked(slotDir);
    }

    private static int DeleteSlot(string slotDir, int missingResult)
    {
        using var operation = BeginSlotOperation(slotDir);
        lock (_mountGate)
        {
            if (IsSlotOwnedLocked(operation.SlotDir)) return OrbisSaveDataErrorMountBusy;
        }

        try
        {
            if ((File.GetAttributes(slotDir) & FileAttributes.Directory) == 0) return missingResult;

            try
            {
                Directory.Delete(slotDir, recursive: true);
            }
            finally
            {
                KernelMemoryCompatExports.ForgetHostTree(operation.SlotDir);
            }

            return 0;
        }
        catch (IOException exception) when (exception is FileNotFoundException or DirectoryNotFoundException)
        {
            return missingResult;
        }
    }

    internal static bool TryDeleteDialogSlot(SaveDataDialogSlot slot)
    {
        try
        {
            if (DeleteSlot(slot.SlotDir, missingResult: 0) != 0) return false;

            TraceSaveData($"dialog_delete dir='{slot.DirName}' path='{slot.SlotDir}'");
            return true;
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            if (exception is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)exception);
            }

            return false;
        }
    }

    internal static bool TryWriteDialogParam(CpuContext ctx, ulong address, SaveDataDialogSlot slot) =>
        TryWriteParam(ctx, address, new SaveEntry(slot.DirName, slot.SlotDir, slot.LastWriteUtc));

    [SysAbiExport(
        Nid = "sDCBrmc61XU",
        ExportName = "sceSaveDataPrepare",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataPrepare(CpuContext ctx)
    {
        var mountPointAddress = ctx[CpuRegister.Rdi];
        var paramAddress = ctx[CpuRegister.Rsi];
        if (mountPointAddress == 0 || paramAddress == 0)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        if (!TryReadFixedAscii(ctx, mountPointAddress, 16, out var mountPoint) ||
            !TryReadInt32(ctx, paramAddress, out var resource) ||
            !TryReadUInt32(ctx, paramAddress + 0x04, out var prepareMode))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (string.IsNullOrWhiteSpace(mountPoint))
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        lock (_mountGate)
        {
            // Only an unmount or a commit ends the update, so one on a point that is not mounted would never end.
            if (!_mounts.TryGetValue(mountPoint, out var entry))
            {
                return ctx.SetReturn(OrbisSaveDataErrorNotMounted);
            }

            lock (_stateGate)
            {
                if (!_transactionResources.Contains(resource))
                {
                    return ctx.SetReturn(OrbisSaveDataErrorResourceInvalid);
                }
            }

            // The game's writes go straight to the save's folder. An unmount may ask to discard them.
            if (!entry.CanUndo)
            {
                try
                {
                    if (!CanUndoLocked(entry.SlotDir))
                    {
                        SaveDataStorage.KeepForUndo(entry.SlotDir);
                    }
                }
                catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
                {
                    Console.Error.WriteLine($"[SAVEDATA][ERROR] Cannot keep the state of '{entry.DirName}' before its update, so the update is refused: {exception.Message}");
                    return ctx.SetReturn(OrbisSaveDataErrorInternal);
                }

                entry = entry with { CanUndo = true };
                _mounts[mountPoint] = entry;
            }

            lock (_stateGate)
            {
                _preparedTransactionResources[resource] = mountPoint;
            }

            // A title updates an existing save by mounting it RDONLY with a transaction resource and preparing it: Demon's
            // Souls turns its own RDWR request into exactly that (app+0x87F8A3), then sets the params and writes the files.
            // So the mount takes writes from here on. What a write after the commit does is not known; it stays allowed
            // until the unmount.
            if (entry.ReadOnly)
            {
                entry = entry with { Prepared = true };
                _mounts[mountPoint] = entry;
                KernelMemoryCompatExports.RegisterGuestPathMount(mountPoint, entry.SlotDir, entry.ReadOnly);
            }
        }

        TraceSaveData($"prepare mount_point={mountPoint} resource={resource} mode=0x{prepareMode:X}");
        return ctx.SetReturn(0);
    }

    [SysAbiExport(
        Nid = "ie7qhZ4X0Cc",
        ExportName = "sceSaveDataCommit",
        Target = Generation.Gen4 | Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataCommit(CpuContext ctx)
    {
        var commitAddress = ctx[CpuRegister.Rdi];
        if (commitAddress == 0)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, commitAddress, out var resource) ||
            !TryReadUInt32(ctx, commitAddress + 0x04, out var commitMode))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        lock (_mountGate)
        {
            string? mountPoint;
            bool lastUpdate;
            lock (_stateGate)
            {
                if (!_transactionResources.Contains(resource))
                {
                    return ctx.SetReturn(OrbisSaveDataErrorResourceInvalid);
                }

                _preparedTransactionResources.Remove(resource, out mountPoint);
                lastUpdate = !_preparedTransactionResources.ContainsValue(mountPoint!);
            }

            // What is committed can no longer be discarded.
            if (mountPoint != null && lastUpdate && _mounts.TryGetValue(mountPoint, out var entry) && entry.CanUndo)
            {
                _mounts[mountPoint] = entry with { CanUndo = false };
                DropUndoLocked(entry);
            }
        }

        TraceSaveData($"commit resource={resource} mode=0x{commitMode:X}");
        return ctx.SetReturn(0);
    }

    // Save data memory: small per-user blobs titles read and write without
    // mounting anything, backed by one zero-filled file per title and slot.
    // SceSaveDataMemorySetup2: option, userId, memorySize, iconMemorySize, initParam*, initIcon*, slotId.
    [SysAbiExport(
        Nid = "oQySEUfgXRA",
        ExportName = "sceSaveDataSetupSaveDataMemory2",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataSetupSaveDataMemory2(CpuContext ctx)
    {
        var paramAddress = ctx[CpuRegister.Rdi];
        var resultAddress = ctx[CpuRegister.Rsi];
        if (paramAddress == 0)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, paramAddress + 0x04, out var userId) ||
            !ctx.TryReadUInt64(paramAddress + 0x08, out var memorySize) ||
            !ctx.TryReadUInt64(paramAddress + 0x18, out var initParamAddress) ||
            !ctx.TryReadUInt64(paramAddress + 0x20, out var initIconAddress) ||
            !ctx.TryReadUInt32(paramAddress + 0x28, out var slotId))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        return SetupSaveDataMemoryCore(
            ctx, userId, memorySize, resultAddress, "memory-setup2", initParamAddress, initIconAddress, slotId,
            initOnly: true);
    }

    private static int SetupSaveDataMemoryCore(
        CpuContext ctx,
        int userId,
        ulong memorySize,
        ulong resultAddress,
        string traceOp,
        ulong paramAddress = 0,
        ulong iconAddress = 0,
        uint slotId = 0,
        bool initOnly = false)
    {
        if (userId < 0 || memorySize == 0 || memorySize > SaveDataMemoryMaxSize || slotId >= SaveDataMemorySlots)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        // Read the optional param before any setup side effect so a faulted
        // pointer cannot leave created or grown state behind.
        if (!TryReadMemoryParam(ctx, paramAddress, out var rawParam) ||
            !TryReadMemoryIcon(ctx, iconAddress, out var icon))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        try
        {
            var path = ResolveSaveDataMemoryPath(userId, slotId);
            using (var operation = BeginSlotOperation(Path.GetDirectoryName(path)!))
            {
                var backing = new FileInfo(path);
                var existedSize = backing.Exists ? (ulong)backing.Length : 0;

                // The result write comes first so a faulted result pointer
                // cannot leave created or grown setup state behind.
                if (resultAddress != 0 && !ctx.TryWriteUInt64(resultAddress, existedSize))
                {
                    return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                }

                if (existedSize < memorySize)
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                    using var stream = new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite);
                    stream.SetLength((long)memorySize);
                }

                if (!initOnly || existedSize == 0)
                {
                    WriteMemoryMetadata(operation.SlotDir, rawParam, icon);
                }

                lock (_mountGate) _memorySlots.Add(operation.SlotDir);
                TraceSaveData($"{traceOp} user={userId} slot={slotId} size=0x{memorySize:X} existed=0x{existedSize:X}");
            }

            return ctx.SetReturn(0);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)ex);
            }

            return ctx.SetReturn(OrbisSaveDataErrorInternal);
        }
    }

    [SysAbiExport(
        Nid = "QwOO7vegnV8",
        ExportName = "sceSaveDataGetSaveDataMemory2",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataGetSaveDataMemory2(CpuContext ctx) =>
        TransferSaveDataMemory(ctx, write: false);

    [SysAbiExport(
        Nid = "cduy9v4YmT4",
        ExportName = "sceSaveDataSetSaveDataMemory2",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataSetSaveDataMemory2(CpuContext ctx) =>
        TransferSaveDataMemory(ctx, write: true);

    // Writes go straight through to the backing file, so a ready state is
    // all sync has to confirm.
    [SysAbiExport(
        Nid = "wiT9jeC7xPw",
        ExportName = "sceSaveDataSyncSaveDataMemory",
        Target = Generation.Gen5,
        LibraryName = "libSceSaveData")]
    public static int SaveDataSyncSaveDataMemory(CpuContext ctx)
    {
        var syncAddress = ctx[CpuRegister.Rdi];
        if (syncAddress == 0)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        if (!TryReadInt32(ctx, syncAddress, out var userId) ||
            !ctx.TryReadUInt32(syncAddress + 0x04, out var slotId))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        if (userId < 0 || slotId >= SaveDataMemorySlots)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        if (!IsSaveDataMemoryReady(ResolveSaveDataMemoryPath(userId, slotId)))
        {
            return ctx.SetReturn(OrbisSaveDataErrorMemoryNotReady);
        }

        // The write already reached disk synchronously, but the guest treats
        // sync as asynchronous and blocks a worker on sceSaveDataGetEventResult
        // until the SAVE_DATA_MEMORY_SYNC_END event arrives. Post it so that
        // poll completes (this is what wedged Dead Cells at FLIP 0 in-level).
        EnqueueEvent(
            EventTypeSaveDataMemorySyncEnd,
            userId,
            ResolveConfiguredTitleId(),
            SaveDataStorage.MemorySlotName(slotId));
        return ctx.SetReturn(0);
    }

    // The memory is usable from the setup call of this session on. A file of an earlier session does not count: a title asks,
    // is told "not ready", sets the memory up, and learns from that call how much an earlier session left.
    private static bool IsSaveDataMemoryReady(string path)
    {
        var slotDir = SlotIdentity(Path.GetDirectoryName(path)!);
        lock (_mountGate)
        {
            if (!_memorySlots.Contains(slotDir))
            {
                return false;
            }
        }

        return File.Exists(path);
    }

    private static int TransferSaveDataMemoryDirect(CpuContext ctx, bool write)
    {
        var userId = unchecked((int)ctx[CpuRegister.Rdi]);
        var data = new MemoryData(ctx[CpuRegister.Rsi], ctx[CpuRegister.Rdx], ctx[CpuRegister.Rcx]);
        return TransferSaveDataMemoryCore(
            ctx, userId, slotId: 0, [data], paramAddress: 0, iconAddress: 0, write, write ? "memory-set" : "memory-get");
    }

    private static int TransferSaveDataMemory(CpuContext ctx, bool write)
    {
        // SceSaveDataMemorySet2: userId, data*, param*, icon*, dataNum@0x20, slotId@0x24.
        // SceSaveDataMemoryGet2: the same pointers, then slotId@0x20; it has a single data entry.
        // Each pointer may be null.
        var requestAddress = ctx[CpuRegister.Rdi];
        if (requestAddress == 0)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        var dataCount = 1u;
        if (!TryReadInt32(ctx, requestAddress, out var userId) ||
            !ctx.TryReadUInt64(requestAddress + 0x08, out var dataAddress) ||
            !ctx.TryReadUInt64(requestAddress + 0x10, out var paramAddress) ||
            !ctx.TryReadUInt64(requestAddress + 0x18, out var iconAddress) ||
            (write && !ctx.TryReadUInt32(requestAddress + 0x20, out dataCount)) ||
            !ctx.TryReadUInt32(requestAddress + (write ? 0x24u : 0x20u), out var slotId))
        {
            return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
        }

        var data = new List<MemoryData>();
        for (ulong index = 0; dataAddress != 0 && index < Math.Max(dataCount, 1); index++)
        {
            if (!TryReadMemoryData(ctx, dataAddress + index * SaveDataMemoryDataSize, out var entry))
            {
                return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
            }

            data.Add(entry);
        }

        return TransferSaveDataMemoryCore(
            ctx, userId, slotId, data, paramAddress, iconAddress, write, write ? "memory-set2" : "memory-get2");
    }

    private static int TransferSaveDataMemoryCore(
        CpuContext ctx,
        int userId,
        uint slotId,
        IReadOnlyList<MemoryData> data,
        ulong paramAddress,
        ulong iconAddress,
        bool write,
        string traceOp)
    {
        if (userId < 0 || slotId >= SaveDataMemorySlots)
        {
            return ctx.SetReturn(OrbisSaveDataErrorParameter);
        }

        try
        {
            var path = ResolveSaveDataMemoryPath(userId, slotId);
            using (var operation = BeginSlotOperation(Path.GetDirectoryName(path)!))
            {
                if (!IsSaveDataMemoryReady(path))
                {
                    TraceSaveData($"{traceOp} user={userId} slot={slotId} not_ready");
                    return ctx.SetReturn(OrbisSaveDataErrorMemoryNotReady);
                }

                using var stream = new FileStream(
                    path, FileMode.Open, write ? FileAccess.ReadWrite : FileAccess.Read);
                var length = (ulong)stream.Length;
                foreach (var entry in data)
                {
                    if (entry.Buffer == 0 || entry.Size > length || entry.Offset > length - entry.Size)
                    {
                        return ctx.SetReturn(OrbisSaveDataErrorParameter);
                    }
                }

                ulong total = 0;
                foreach (var entry in data)
                {
                    total += entry.Size;
                }

                if (total > int.MaxValue)
                {
                    return ctx.SetReturn(OrbisSaveDataErrorParameter);
                }

                var buffer = ArrayPool<byte>.Shared.Rent((int)Math.Max(total, 1));
                try
                {
                    if (!(write
                        ? TryStoreMemory(ctx, stream, operation.SlotDir, data, buffer, paramAddress, iconAddress)
                        : TryLoadMemory(ctx, stream, operation.SlotDir, data, buffer, paramAddress, iconAddress)))
                    {
                        return ctx.SetReturn((int)OrbisGen2Result.ORBIS_GEN2_ERROR_MEMORY_FAULT);
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(buffer);
                }

                TraceSaveData(
                    $"{traceOp} user={userId} slot={slotId} entries={data.Count} param={paramAddress != 0} icon={iconAddress != 0}" +
                    (data.Count > 0 ? $" first=0x{data[0].Offset:X}+0x{data[0].Size:X}" : string.Empty));
                return ctx.SetReturn(0);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            if (ex is UnauthorizedAccessException)
            {
                SharpEmu.HLE.Host.Sandbox.SandboxAccessLog.ReportBlocked((UnauthorizedAccessException)ex);
            }

            return ctx.SetReturn(OrbisSaveDataErrorInternal);
        }
    }

    // Everything the guest passed is read before the save changes, so a fault leaves it whole.
    private static bool TryStoreMemory(
        CpuContext ctx, FileStream stream, string slotDir, IReadOnlyList<MemoryData> data, byte[] buffer,
        ulong paramAddress, ulong iconAddress)
    {
        var position = 0;
        foreach (var entry in data)
        {
            if (!ctx.Memory.TryRead(entry.Buffer, buffer.AsSpan(position, (int)entry.Size)))
            {
                return false;
            }

            position += (int)entry.Size;
        }

        if (!TryReadMemoryParam(ctx, paramAddress, out var rawParam) || !TryReadMemoryIcon(ctx, iconAddress, out var icon))
        {
            return false;
        }

        position = 0;
        foreach (var entry in data)
        {
            stream.Seek((long)entry.Offset, SeekOrigin.Begin);
            stream.Write(buffer, position, (int)entry.Size);
            position += (int)entry.Size;
        }

        WriteMemoryMetadata(slotDir, rawParam, icon);
        return true;
    }

    private static bool TryLoadMemory(
        CpuContext ctx, FileStream stream, string slotDir, IReadOnlyList<MemoryData> data, byte[] buffer,
        ulong paramAddress, ulong iconAddress)
    {
        foreach (var entry in data)
        {
            var block = buffer.AsSpan(0, (int)entry.Size);
            stream.Seek((long)entry.Offset, SeekOrigin.Begin);
            stream.ReadExactly(block);
            if (!ctx.Memory.TryWrite(entry.Buffer, block))
            {
                return false;
            }
        }

        return (paramAddress == 0 || ctx.Memory.TryWrite(
                paramAddress, BuildParam(SaveDataStorage.ReadMetadata(slotDir), File.GetLastWriteTimeUtc(stream.Name)))) &&
            (iconAddress == 0 || TryWriteMemoryIcon(ctx, iconAddress, slotDir));
    }

    private static bool TryReadMemoryParam(CpuContext ctx, ulong address, out byte[]? raw)
    {
        raw = address != 0 ? new byte[SaveDataParamSize] : null;
        return raw is null || ctx.Memory.TryRead(address, raw);
    }

    // SceSaveDataIcon: buffer, buffer size, data size (written by a get).
    private static bool TryReadMemoryIcon(CpuContext ctx, ulong address, out byte[]? icon)
    {
        icon = null;
        if (address == 0)
        {
            return true;
        }

        if (!ctx.TryReadUInt64(address, out var buffer) || !ctx.TryReadUInt64(address + 0x08, out var size))
        {
            return false;
        }

        if (buffer == 0 || size == 0)
        {
            return true;
        }

        icon = new byte[Math.Min(size, SaveDataIconMaxSize)];
        return ctx.Memory.TryRead(buffer, icon);
    }

    private static bool TryWriteMemoryIcon(CpuContext ctx, ulong address, string slotDir)
    {
        if (!ctx.TryReadUInt64(address, out var buffer) || !ctx.TryReadUInt64(address + 0x08, out var size))
        {
            return false;
        }

        var iconPath = SaveDataStorage.IconPath(slotDir);
        var icon = File.Exists(iconPath) ? File.ReadAllBytes(iconPath) : [];
        var copy = icon.AsSpan(0, (int)Math.Min((ulong)icon.Length, size));
        return (buffer == 0 || copy.IsEmpty || ctx.Memory.TryWrite(buffer, copy)) &&
            ctx.TryWriteUInt64(address + 0x10, (ulong)icon.Length);
    }

    private static void WriteMemoryMetadata(string slotDir, byte[]? rawParam, byte[]? icon)
    {
        if (rawParam is not null)
        {
            WriteParamMetadata(slotDir, rawParam);
        }

        if (icon is not null)
        {
            var iconPath = SaveDataStorage.IconPath(slotDir);
            Directory.CreateDirectory(Path.GetDirectoryName(iconPath)!);
            File.WriteAllBytes(iconPath, icon);
        }
    }
}
