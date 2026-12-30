// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Images;

namespace SharpEmu.Libs.Gpu.GpuCommands.Registers;

// The three typed register banks of one queue, with the state the register writers carry between packets.
public sealed partial class RegisterBanks
{
    private ContextRegisters? _savedContext;
    private uint? _savedCompositeDepthSizeXy;
    private static long _writeSerial;
    private CommandStampBatch? _commandBatch;
    private RegisterStampSet _stamps = InitialStamps();

    public RegisterBanks(Func<string, Exception> fatal)
        : this(fatal, new ContextRegisters(), new ShaderProgramRegisters(), new UserConfigRegisters())
    {
    }

    // Banks over given parts, so a copy or a snapshot does not first build empty ones.
    private RegisterBanks(
        Func<string, Exception> fatal,
        ContextRegisters context,
        ShaderProgramRegisters shader,
        UserConfigRegisters userConfig)
    {
        Fatal = fatal;
        Context = context;
        Shader = shader;
        UserConfig = userConfig;
    }

    public Func<string, Exception> Fatal { get; private set; }

    public ContextRegisters Context { get; private set; }

    public ShaderProgramRegisters Shader { get; private set; }

    public UserConfigRegisters UserConfig { get; private set; }

    public bool ContextPushed => _savedContext is not null;

    public ulong Stamp(RegisterStamp stamp) => _stamps[(int)stamp];

    internal void CopyStamps(ref RegisterStampSet stamps) => stamps = _stamps;

    public ulong Stamp(RegisterStamp first, RegisterStamp second) => Math.Max(_stamps[(int)first], _stamps[(int)second]);

    public ulong Stamp(RegisterStamp first, RegisterStamp second, RegisterStamp third) =>
        Math.Max(Math.Max(_stamps[(int)first], _stamps[(int)second]), _stamps[(int)third]);

    public ulong ContextStamp =>
        Math.Max(
            Math.Max(_stamps[(int)RegisterStamp.ColorTargets], _stamps[(int)RegisterStamp.DepthTargets]),
            Math.Max(_stamps[(int)RegisterStamp.ShaderInterface], _stamps[(int)RegisterStamp.PipelineState]));

    public void MarkWritten(uint stampBits)
    {
        while (stampBits != 0)
        {
            _stamps[System.Numerics.BitOperations.TrailingZeroCount(stampBits)] = _commandBatch?.Next() ?? NextSerial();
            stampBits &= stampBits - 1;
        }
    }

    private static ulong NextSerial() => (ulong)Interlocked.Increment(ref _writeSerial);

    // Composite stamps take the maximum within one bank. Reserve disjoint ranges per
    // slice and discard the tail before another writer can take over the bank.
    internal sealed class CommandStampBatch
    {
        private const int Size = 1024;
        private ulong _cursor, _limit;

        internal void Begin(RegisterBanks banks)
        {
            _cursor = _limit = 0;
            banks._commandBatch = this;
        }

        internal ulong Next()
        {
            if (_cursor == _limit)
            {
                _limit = (ulong)Interlocked.Add(ref _writeSerial, Size);
                _cursor = _limit - Size;
            }

            return ++_cursor;
        }
    }

    internal void EndCommandStamps() => _commandBatch = null;

    private static RegisterStampSet InitialStamps()
    {
        var stamps = new RegisterStampSet();
        for (var index = 0; index < RegisterStamps.Count; index++)
        {
            stamps[index] = NextSerial();
        }

        return stamps;
    }

    // A depth extent carried by a composite binding packet; a direct write clears it.
    public uint? CompositeDepthSizeXy { get; set; }

    public UserScalarKind UserDataMarker { get; set; }

    public uint IndexTypeAndSize { get; set; }

    // A copy of the live banks; the saved context and the draw-time markers are not part of it.
    public RegisterBanks Clone()
    {
        var clone = new RegisterBanks(Fatal, Context.Copy(), Shader.Copy(), UserConfig.Copy())
        {
            CompositeDepthSizeXy = CompositeDepthSizeXy,
            UserDataMarker = UserDataMarker,
            IndexTypeAndSize = IndexTypeAndSize,
            _stamps = _stamps,
        };
        return clone;
    }

    // The parts a snapshot shares with these banks; each is copied before its next write here.
    private bool _contextShared;
    private bool _vertexShared;
    private bool _pixelShared;
    private bool _computeShared;
    private bool _userConfigShared;

    // The last snapshot, handed out again while no writer has prepared a write since: its parts are
    // still the live ones, so a second copy would be the same banks in another object. A snapshot is
    // read-only, so sharing one between draws changes nothing a draw can see. The live banks'
    // draw-time markers are not covered by the write hooks, so they are compared.
    // SHARPEMU_REGISTER_SNAPSHOT_REUSE=0 takes a fresh snapshot every time.
    private static readonly bool SnapshotReuseEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_REGISTER_SNAPSHOT_REUSE") != "0";

    private RegisterBanks? _lastSnapshot;

    // Raised by every writer hook below; lowered when a snapshot is taken.
    private bool _writtenSinceSnapshot = true;

    // Only Snapshot publishes the read-only banks used by deferred draws.
    internal bool IsSnapshot { get; private set; }

    // A read-only copy that shares every part with the live banks until they next write it: a
    // deferred draw takes one per draw, and between draws only a few parts change.
    public RegisterBanks Snapshot() => SnapshotFor(null);

    // The objects the stream these banks belong to is done with, when all its snapshots go into queued work: one that went
    // elsewhere may still hold any part, so from then on every replaced part and snapshot is left to the collector.
    private StreamObjects? _objects;
    private bool _snapshotsElsewhere;

    // The snapshot for work queued before the next register write. objects: null for work that is not queued.
    internal RegisterBanks SnapshotFor(StreamObjects? objects)
    {
        if (!_snapshotsElsewhere && !ReferenceEquals(objects, _objects))
        {
            _snapshotsElsewhere = objects is null || _objects is not null;
            _objects = _snapshotsElsewhere ? null : objects;
        }

        return SnapshotCore(null, reuse: true);
    }

    // Not one snapshot's more than once: which snapshot the object is now (RegisterBanksMark). Zero for live banks.
    internal long SnapshotSerial { get; private set; }

    private static long _snapshotSerials;
    private int _snapshotShaderHash;

    // SHARPEMU_STREAM_OBJECT_REUSE=verify: the snapshot holds the programs, user data and dispatch shape it was taken with, and is still the one
    // the reader was given. A part or a snapshot used again too early fails here.
    internal void VerifySnapshot(long serial)
    {
        if (SnapshotSerial != serial || (_snapshotShaderHash != 0 && _snapshotShaderHash != ShaderHash()))
        {
            throw Fatal($"A register snapshot was used again while queued work still read it: serial={serial} now={SnapshotSerial} " +
                $"hash=0x{_snapshotShaderHash:X8} now=0x{ShaderHash():X8}.");
        }
    }

    private int ShaderHash()
    {
        var hash = new HashCode();
        var vertex = Shader.Vertex;
        hash.Add(vertex.ExportAddress);
        hash.Add(vertex.LocalAddress);
        hash.Add(vertex.HullAddress);
        hash.Add(vertex.HullUserDataAddress);
        hash.Add(vertex.GeometryAddress);
        hash.Add(vertex.GeometryUserDataAddress);
        hash.Add(vertex.GeometryResource2.UserScalarCount);
        AddScalars(ref hash, vertex.HullUserScalars);
        AddScalars(ref hash, vertex.GeometryUserScalars);
        AddScalars(ref hash, vertex.LegacyVertexUserScalars);
        AddScalars(ref hash, vertex.ExportUserScalars);
        hash.Add(Shader.Pixel.Address);
        hash.Add(Shader.Pixel.UserDataAddress);
        hash.Add(Shader.Pixel.Resource2.UserScalarCount);
        AddScalars(ref hash, Shader.Pixel.UserScalars);
        var compute = Shader.Compute;
        hash.Add(compute.Address);
        hash.Add(HashCode.Combine(compute.ThreadsX, compute.ThreadsY, compute.ThreadsZ, compute.UserScalarCount, compute.LocalDataShareSize, compute.WaveSize));
        AddScalars(ref hash, Shader.Compute.UserScalars);
        return hash.ToHashCode() | 1;
    }

    private static void AddScalars(ref HashCode hash, UserScalarRegisters scalars)
    {
        foreach (var value in scalars.ValueSpan(UserScalarRegisters.Capacity))
        {
            hash.Add(value);
        }
    }

    // A pooled draw keeps the two shells only. Snapshot overwrites these references before
    // reuse. The stages and context themselves can still belong to the live bank or a record.
    internal void ReleaseSnapshotReferences()
    {
        Context = null!;
        UserConfig = null!;
        Shader.Vertex = null!;
        Shader.Pixel = null!;
        Shader.Compute = null!;
    }

    private ulong _lastDrawGeometryData;
    private ulong _lastDrawPixelData;

    // These destinations belong to one deferred draw until its worker and any serial replay have
    // finished. Resolved draws retain Context, while shader resolution publishes independent inputs.
    internal RegisterBanks SnapshotForDeferredDraw(RegisterBanks? shell, ref VertexStageRegisters? vertex, ref PixelStageRegisters? pixel)
    {
        var geometryStamp = Stamp(RegisterStamp.VertexUserData);
        var pixelStamp = Stamp(RegisterStamp.PixelUserData);
        // Even when successive draws have the same scalar stamp, publishing the live
        // stage forces a clone on the next write. Use storage the draw already owns.
        bool copyVertex = !_vertexShared && !_geometryScalarsShared &&
            (_lastDrawGeometryData != geometryStamp || vertex is not null);
        bool copyPixel = !_pixelShared && !_pixelScalarsShared &&
            (_lastDrawPixelData != pixelStamp || pixel is not null);
        _lastDrawGeometryData = geometryStamp;
        _lastDrawPixelData = pixelStamp;

        var snapshot = Snapshot(shell);
        if (copyVertex)
        {
            if (vertex is null)
            {
                vertex = Shader.Vertex.ShallowCopy();
                vertex.GeometryUserScalars = new();
            }
            Shader.Vertex.CopyForDeferredDraw(vertex);
            snapshot.Shader.Vertex = vertex;
            // The other three scalar banks are still published by reference.
            _vertexShared = _geometryScalarsShared = false;
        }
        if (copyPixel)
        {
            pixel ??= new PixelStageRegisters();
            Shader.Pixel.CopyForDeferredDraw(pixel);
            snapshot.Shader.Pixel = pixel;
            _pixelShared = _pixelScalarsShared = false;
        }
        return snapshot;
    }

    public RegisterBanks Snapshot(RegisterBanks? shell)
    {
        return SnapshotCore(shell, reuse: false);
    }

    // The parameterless form may hand out the last snapshot again (SnapshotReuseEnabled). One given
    // a shell (or none) for a caller that recycles its snapshots as later shells never shares: a
    // shared snapshot recycled by one holder would change under the others.
    private RegisterBanks SnapshotCore(RegisterBanks? shell, bool reuse)
    {
        if (reuse && !_writtenSinceSnapshot && _lastSnapshot is { } last &&
            last.CompositeDepthSizeXy == CompositeDepthSizeXy &&
            last.UserDataMarker == UserDataMarker &&
            last.IndexTypeAndSize == IndexTypeAndSize)
        {
            return last;
        }

        if (reuse && _objects is { } objects)
        {
            // Every draw and dispatch that was given the last snapshot is queued by now.
            if (_lastSnapshot is { } replaced)
            {
                objects.Retire(objects.Banks, replaced);
            }

            shell = objects.Take(objects.Banks);
        }

        RegisterBanks snapshot;
        if (shell is null)
        {
            snapshot = new RegisterBanks(Fatal, Context, Shader.ShareStages(), UserConfig);
        }
        else
        {
            snapshot = shell;
            snapshot.Fatal = Fatal;
            snapshot.Shader.ShareStagesOf(Shader);
            snapshot.UserConfig = UserConfig;
            snapshot._savedContext = null;
            snapshot._savedCompositeDepthSizeXy = null;
            snapshot._userConfigShared = snapshot._vertexShared = snapshot._pixelShared = snapshot._computeShared = false;
            snapshot._pixelScalarsShared = snapshot._hullScalarsShared = snapshot._geometryScalarsShared = false;
            snapshot._legacyVertexScalarsShared = snapshot._exportScalarsShared = snapshot._computeScalarsShared = false;
            snapshot.OwnContext(Context);
            snapshot._lastSnapshot = null;
        }

        snapshot.IsSnapshot = true;
        snapshot.SnapshotSerial = Interlocked.Increment(ref _snapshotSerials);
        snapshot._snapshotShaderHash = _objects is not null && StreamObjects.Verifies ? snapshot.ShaderHash() : 0;
        snapshot.CompositeDepthSizeXy = CompositeDepthSizeXy;
        snapshot.UserDataMarker = UserDataMarker;
        snapshot.IndexTypeAndSize = IndexTypeAndSize;
        snapshot._stamps = _stamps;
        SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteSnapshot();
        _lastSnapshot = reuse && SnapshotReuseEnabled ? snapshot : null;
        _writtenSinceSnapshot = false;
        _contextShared = _vertexShared = _pixelShared = _computeShared = _userConfigShared = true;
        _pixelScalarsShared = _hullScalarsShared = _geometryScalarsShared = _legacyVertexScalarsShared = _exportScalarsShared = _computeScalarsShared = true;
        return snapshot;
    }

    public ContextRegisters ShareContext()
    {
        _contextShared = true;
        return Context;
    }

    // Called by the register writers before they store into a part.
    public void PrepareContextWrite()
    {
        _writtenSinceSnapshot = true;
        if (_contextShared)
        {
            Context = Context.ShallowCopy();
            SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContext();
            _contextShared = false;
            SetContextPartsShared(true);
        }
    }

    // The context is copied without its nested parts, and a part only when a writer asks for it
    // through these accessors: a draw usually rewrites a few plain fields.
    private bool _screenViewportShared;
    private bool _secondaryViewportsShared;
    private bool _sampleLocationsShared;
    private bool _shaderInterfaceShared;
    private bool _blendControlsShared;
    private bool _colorTargetsShared;
    private bool _userClipPlanesShared;
    private bool _unmodeledShared;

    private void SetContextPartsShared(bool shared) =>
        _screenViewportShared = _secondaryViewportsShared = _sampleLocationsShared = _shaderInterfaceShared =
            _blendControlsShared = _colorTargetsShared = _userClipPlanesShared = _unmodeledShared = shared;

    private void OwnContext(ContextRegisters context)
    {
        _writtenSinceSnapshot = true;
        Context = context;
        _contextShared = false;
        SetContextPartsShared(false);
    }

    public ScreenViewportRegisters ScreenViewportForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_screenViewportShared)
            {
                Context.ScreenViewport = Context.ScreenViewport.CopySharingSecondary();
                _screenViewportShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
            }

            return Context.ScreenViewport;
        }
    }

    public ref ViewportRegisters ViewportForWrite(int slot)
    {
        var screenViewport = ScreenViewportForWrite;
        if (slot == 0)
        {
            return ref screenViewport.Primary;
        }

        if (_secondaryViewportsShared)
        {
            screenViewport.Secondary = (ViewportRegisters[])screenViewport.Secondary.Clone();
            _secondaryViewportsShared = false;
            SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
        }

        return ref screenViewport.Secondary[slot - 1];
    }

    public SampleLocationRegisters SampleLocationsForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_sampleLocationsShared)
            {
                Context.SampleLocations = Context.SampleLocations.Copy();
                _sampleLocationsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
            }

            return Context.SampleLocations;
        }
    }

    public ShaderInterfaceRegisters ShaderInterfaceForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_shaderInterfaceShared)
            {
                Context.ShaderInterface = Context.ShaderInterface.Copy();
                _shaderInterfaceShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
            }

            return Context.ShaderInterface;
        }
    }

    public BlendRegisters[] BlendControlsForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_blendControlsShared)
            {
                Context.BlendControls = (BlendRegisters[])Context.BlendControls.Clone();
                _blendControlsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
            }

            return Context.BlendControls;
        }
    }

    public ColorTargetWords[] ColorTargetsForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_colorTargetsShared)
            {
                Context.ColorTargets = (ColorTargetWords[])Context.ColorTargets.Clone();
                _colorTargetsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteContextPart();
            }

            return Context.ColorTargets;
        }
    }

    public float[] UserClipPlanesForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_userClipPlanesShared)
            {
                Context.UserClipPlanes = (float[])Context.UserClipPlanes.Clone();
                _userClipPlanesShared = false;
            }

            return Context.UserClipPlanes;
        }
    }

    public Dictionary<uint, uint> UnmodeledTableRegistersForWrite
    {
        get
        {
            PrepareContextWrite();
            if (_unmodeledShared)
            {
                Context.UnmodeledTableRegisters = new Dictionary<uint, uint>(Context.UnmodeledTableRegisters);
                _unmodeledShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteUnmodeledTable();
            }

            return Context.UnmodeledTableRegisters;
        }
    }

    public void PrepareUserConfigWrite()
    {
        _writtenSinceSnapshot = true;
        if (_userConfigShared)
        {
            UserConfig = UserConfig.Copy();
            _userConfigShared = false;
            SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteUserConfig();
        }
    }

    // COMPUTE_DISPATCH_INITIATOR, the first register of the compute range.
    private const uint ComputeRangeStart = 0x200;

    // A stage is copied without its user scalar sets, and a set only when its window is written:
    // a draw usually rewrites one set of one or two stages.
    private bool _pixelScalarsShared;
    private bool _hullScalarsShared;
    private bool _geometryScalarsShared;
    private bool _legacyVertexScalarsShared;
    private bool _exportScalarsShared;
    private bool _computeScalarsShared;
    private const uint UserScalarWindow = UserScalarRegisters.Capacity;

    private static bool Overlaps(uint first, uint last, uint windowStart) =>
        first < windowStart + UserScalarWindow && last >= windowStart;

    // A packet wholly inside one private user-data bank has one writer and one stamp.
    internal bool TryWritePrivateScalars(uint offset, ReadOnlySpan<uint> values)
    {
        if (values.IsEmpty) return false;
        uint slot;
        RegisterStamp stamp;
        UserScalarRegisters target;
        if ((slot = offset - ShaderRegisterOffset.SpiShaderUserDataGs0) < RegisterWriters.GraphicsUserScalarCount)
        {
            if (_vertexShared || _geometryScalarsShared) return false;
            target = Shader.Vertex.GeometryUserScalars;
            stamp = RegisterStamp.VertexUserData;
        }
        else if ((slot = offset - ShaderRegisterOffset.SpiShaderUserDataPs0) < RegisterWriters.GraphicsUserScalarCount)
        {
            if (_pixelShared || _pixelScalarsShared) return false;
            target = Shader.Pixel.UserScalars;
            stamp = RegisterStamp.PixelUserData;
        }
        else if ((slot = offset - ShaderRegisterOffset.ComputeUserData0) < RegisterWriters.ComputeUserScalarCount)
        {
            if (_computeShared || _computeScalarsShared || values.Length > RegisterWriters.ComputeUserScalarCount - slot) return false;
            target = Shader.Compute.UserScalars;
            stamp = RegisterStamp.ComputeUserData;
        }
        else return false;

        if (values.Length > RegisterWriters.GraphicsUserScalarCount - slot) return false;
        if (!RegisterWriters.Matches(target, slot, values, UserDataMarker))
        {
            target.SetRange(slot, values, UserDataMarker);
            MarkWritten(1u << (int)stamp);
        }
        UserDataMarker = UserScalarKind.Unknown;
        return true;
    }

    // A part the last snapshot shares, replaced by a copy before its next write: in an object the stream is done with, when
    // there is one. The part it replaces is only in snapshots of work queued before (StreamObjects).
    private VertexStageRegisters OwnStage(VertexStageRegisters shared)
    {
        if (_objects?.Take(_objects.VertexStages) is not { } own)
        {
            own = shared.ShallowCopy();
        }
        else
        {
            shared.ShareInto(own);
        }

        _objects?.Retire(_objects.VertexStages, shared);
        return own;
    }

    private PixelStageRegisters OwnStage(PixelStageRegisters shared)
    {
        if (_objects?.Take(_objects.PixelStages) is not { } own)
        {
            own = shared.ShallowCopy();
        }
        else
        {
            shared.ShareInto(own);
        }

        _objects?.Retire(_objects.PixelStages, shared);
        return own;
    }

    private ComputeStageRegisters OwnStage(ComputeStageRegisters shared)
    {
        if (_objects?.Take(_objects.ComputeStages) is not { } own)
        {
            own = shared.ShallowCopy();
        }
        else
        {
            shared.ShareInto(own);
        }

        _objects?.Retire(_objects.ComputeStages, shared);
        return own;
    }

    private UserScalarRegisters OwnScalars(UserScalarRegisters shared)
    {
        if (_objects?.Take(_objects.Scalars) is not { } own)
        {
            own = shared.Copy();
        }
        else
        {
            shared.CopyTo(own);
        }

        _objects?.Retire(_objects.Scalars, shared);
        return own;
    }

    // The shader bank's offsets: pixel below SPI_SHADER_PGM_LO_VS, the geometry stages up to the
    // compute range, compute from there.
    public void PrepareShaderWrite(uint offset, uint count)
    {
        _writtenSinceSnapshot = true;
        var last = offset + Math.Max(count, 1) - 1;
        if (offset < ShaderRegisterOffset.SpiShaderPgmLoVs)
        {
            if (_pixelShared)
            {
                Shader.Pixel = OwnStage(Shader.Pixel);
                _pixelShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteStage();
            }

            if (_pixelScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.SpiShaderUserDataPs0))
            {
                Shader.Pixel.UserScalars = OwnScalars(Shader.Pixel.UserScalars);
                _pixelScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }
        }

        if (offset < ComputeRangeStart && last >= ShaderRegisterOffset.SpiShaderPgmLoVs)
        {
            if (_vertexShared)
            {
                Shader.Vertex = OwnStage(Shader.Vertex);
                _vertexShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteStage();
            }

            var vertex = Shader.Vertex;
            if (_hullScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.SpiShaderUserDataHs0))
            {
                vertex.HullUserScalars = OwnScalars(vertex.HullUserScalars);
                _hullScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }

            if (_geometryScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.SpiShaderUserDataGs0))
            {
                vertex.GeometryUserScalars = OwnScalars(vertex.GeometryUserScalars);
                _geometryScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }

            if (_legacyVertexScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.SpiShaderUserDataVs0))
            {
                vertex.LegacyVertexUserScalars = OwnScalars(vertex.LegacyVertexUserScalars);
                _legacyVertexScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }

            if (_exportScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.SpiShaderUserDataEs0))
            {
                vertex.ExportUserScalars = OwnScalars(vertex.ExportUserScalars);
                _exportScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }
        }

        if (last >= ComputeRangeStart)
        {
            if (_computeShared)
            {
                Shader.Compute = OwnStage(Shader.Compute);
                _computeShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteStage();
            }

            if (_computeScalarsShared && Overlaps(offset, last, ShaderRegisterOffset.ComputeUserData0))
            {
                Shader.Compute.UserScalars = OwnScalars(Shader.Compute.UserScalars);
                _computeScalarsShared = false;
                SharpEmu.Libs.Diagnostics.RegisterCopyTally.NoteScalars();
            }
        }
    }

    public void Reset()
    {
        _writtenSinceSnapshot = true;
        _contextShared = _vertexShared = _pixelShared = _computeShared = _userConfigShared = false;
        _pixelScalarsShared = _hullScalarsShared = _geometryScalarsShared = _legacyVertexScalarsShared = _exportScalarsShared = _computeScalarsShared = false;
        OwnContext(new ContextRegisters());
        Shader = new ShaderProgramRegisters();
        UserConfig = new UserConfigRegisters();
        _savedContext = null;
        _savedCompositeDepthSizeXy = null;
        CompositeDepthSizeXy = null;
        UserDataMarker = UserScalarKind.Unknown;
        IndexTypeAndSize = 0;
        MarkWritten(RegisterStamps.AllBits);
    }

    public void ApplyContextState(ContextStateOperation operation) => ApplyContextState(operation, default);

    // Only the interpreter uses a stamp frame. Its writers detach shared parts before mutation.
    internal void ApplyContextState(ContextStateOperation operation, Span<ulong> frame)
    {
        var previousViewport = Context.ScreenViewport.Primary;
        switch (operation)
        {
            case ContextStateOperation.Clear:
                OwnContext(new ContextRegisters());
                CompositeDepthSizeXy = null;
                break;
            case ContextStateOperation.Push:
                Push(frame);
                break;
            case ContextStateOperation.Pop:
                if (_savedContext is null)
                {
                    throw Fatal("The context state is not pushed.");
                }

                OwnContext(_savedContext);
                if (!frame.IsEmpty)
                {
                    // An earlier draw can still refer to the restored bank.
                    _contextShared = true;
                    frame.CopyTo(_stamps[..frame.Length]);
                }
                CompositeDepthSizeXy = _savedCompositeDepthSizeXy;
                _savedContext = null;
                _savedCompositeDepthSizeXy = null;
                break;
            case ContextStateOperation.PushClear:
                Push(frame);
                OwnContext(new ContextRegisters());
                CompositeDepthSizeXy = null;
                break;
            default:
                throw Fatal($"The context state operation is unknown: operation={(uint)operation}.");
        }

        if (frame.IsEmpty || operation is ContextStateOperation.Clear or ContextStateOperation.PushClear)
            MarkWritten(RegisterStamps.ContextBits);
        if (Rendering.RenderTrace.Enabled)
        {
            var currentViewport = Context.ScreenViewport.Primary;
            Rendering.RenderTrace.Write(
                $"ContextState operation={operation} previousZScale={previousViewport.ZScale} previousZOffset={previousViewport.ZOffset} " +
                $"zScale={currentViewport.ZScale} zOffset={currentViewport.ZOffset}");
        }
    }

    private void Push(Span<ulong> frame)
    {
        if (_savedContext is not null)
        {
            throw Fatal("The context state is already pushed.");
        }

        _savedContext = frame.IsEmpty ? Context.Copy() : ShareContext();
        _stamps[..frame.Length].CopyTo(frame);
        _savedCompositeDepthSizeXy = CompositeDepthSizeXy;
    }
}
