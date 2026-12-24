// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.IO.Hashing;
using SharpEmu.HLE;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.Libs.Gpu.Pipelines;

// The header data of one registered shader, and its continuation when two objects were joined.
public sealed record RegisteredShader(
    ulong CodeAddress,
    ulong HeaderAddress,
    uint CodeSizeBytes,
    uint ScratchDwords,
    uint InputSemanticsCount,
    ulong ContinuationAddress,
    uint ContinuationSizeBytes)
{
    // The input semantic words captured when the shader was created (fewer than InputSemanticsCount when the
    // table is absent or longer than any stage reads).
    public uint[] InputSemantics { get; init; } = [];
    public bool HasUserData { get; init; }
    internal bool IsRawProgram { get; init; }
    public bool UserDataReadable { get; init; } = true;
    public uint DirectResourceCount { get; init; }
    // Null when the user data names no direct-resource offsets table.
    public ushort[]? DirectResourceOffsets { get; init; }
    public uint ContinuationScratchDwords { get; init; }
    public IShaderFrontend? Frontend { get; init; }
    public ReadOnlyMemory<uint> FrontendUserData { get; init; }
    public (ulong Address, uint SizeBytes)[] AdditionalRanges { get; init; } = [];

    public bool IsFused => ContinuationAddress != 0;

    // The code ranges the identity covers, in program order.
    public (ulong Address, uint SizeBytes)[] CodeRanges => IsFused
        ? [(CodeAddress, CodeSizeBytes), (ContinuationAddress, ContinuationSizeBytes), .. AdditionalRanges]
        : [(CodeAddress, CodeSizeBytes), .. AdditionalRanges];

    // The ranges the per-draw path copies on the stack; a shader with more (a frontend's
    // additional ranges) takes CodeRanges instead.
    public const int MaxCodeRanges = 3;

    public int CodeRangeCount => (IsFused ? 2 : 1) + AdditionalRanges.Length;

    // CodeRanges without the array, for the per-draw path: the number of ranges written.
    // The destination holds at least CodeRangeCount entries.
    public int CopyCodeRanges(Span<(ulong Address, uint SizeBytes)> destination)
    {
        var count = 0;
        destination[count++] = (CodeAddress, CodeSizeBytes);
        if (IsFused)
        {
            destination[count++] = (ContinuationAddress, ContinuationSizeBytes);
        }

        foreach (var range in AdditionalRanges)
        {
            destination[count++] = range;
        }

        return count;
    }

    public uint TotalCodeSizeBytes
    {
        get
        {
            var total = CodeSizeBytes + ContinuationSizeBytes;
            foreach (var range in AdditionalRanges)
            {
                total += range.SizeBytes;
            }

            return total;
        }
    }
}

// The two code objects the guest joined into one program; the entry ends in a jump to the continuation.
public readonly record struct FusedProgramParts(ulong ContinuationAddress, uint ContinuationSizeBytes, uint? ContinuationScratchDwords);

internal sealed class ShaderHeaderEntry
{
    internal ShaderSource? LastSource;

    public ShaderHeaderEntry(RegisteredShader shader, long registrations)
    {
        Shader = shader;
        Registrations = registrations;
        CodeRanges = shader.CodeRanges;
    }

    public RegisteredShader Shader { get; }

    public long Registrations { get; }

    public (ulong Address, uint SizeBytes)[] CodeRanges { get; }

    public VertexTableMetadata? VertexTables { get; set; }

    public bool InputSemanticsRead { get; set; }

    public uint[]? InputSemantics { get; set; }

    public ulong IdentityHash;

    public int IdentityUses;

    public byte[]? RawCode { get; init; }
}

// Resolves the metadata for the code address selected by the guest.
public sealed class ShaderHeaderRegistry
{
    private readonly CpuContext _context;
    private readonly Func<ulong, ShaderDescriptorSnapshot?> _snapshotOf;
    private readonly Func<ulong, FusedProgramParts?> _fusedPartsOf;
    private readonly IShaderFrontend? _frontend;
    private readonly Dictionary<ulong, ShaderHeaderEntry> _entries = new();
    private ShaderHeaderEntry?[]? _recent;
    private const int MaxRecords = 4096;
    private readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, (ShaderDescriptorSnapshot Snapshot, FusedProgramParts? Fused, RegisteredShader Shader)> _records = new();
    private static long _registrations;

    public bool HasFrontend => _frontend is not null;
    internal IShaderFrontend? Frontend => _frontend;
    internal bool SupportsParallelResolution => _frontend?.SupportsParallelResolution ?? true;
    internal long? FrontendImageVersion => _frontend is null ? 0L : _frontend.ImageNormalizationVersion?.Invoke();

    public ShaderHeaderRegistry(CpuContext context, Func<ulong, ShaderDescriptorSnapshot?> snapshotOf, Func<ulong, FusedProgramParts?> fusedPartsOf,
        IShaderFrontend? frontend = null)
    {
        _context = context;
        _snapshotOf = snapshotOf;
        _fusedPartsOf = fusedPartsOf;
        _frontend = frontend;
    }

    internal (ulong Address, byte[] Code)[] ReadDiagnosticCode(ulong codeAddress)
    {
        if (_frontend is not null && _snapshotOf(codeAddress) is null)
        {
            var shader = _frontend.ReadShader(_context, codeAddress, "diagnostic");
            var bytes = new byte[shader.CodeSizeBytes];
            if (!_context.Memory.TryRead(codeAddress, bytes))
                throw new InvalidDataException("The shader code is not readable.");
            return [(codeAddress, bytes)];
        }
        var ranges = new List<(ulong Address, byte[] Code)>();
        void ReadRange(ulong address, uint size)
        {
            if (size == 0 || size > 16 * 1024 * 1024)
                throw new InvalidDataException("The diagnostic shader size is outside the supported range.");
            var code = new byte[size];
            if (!_context.Memory.TryRead(address, code))
                throw new InvalidDataException("The shader code is not readable.");
            ranges.Add((address, code));
        }
        if (_snapshotOf(codeAddress) is not { } snapshot)
            return [(codeAddress, DecodeRawCode(codeAddress))];
        ReadRange(codeAddress, snapshot.CodeSizeBytes);
        if (_fusedPartsOf(codeAddress) is { } parts)
            ReadRange(parts.ContinuationAddress, parts.ContinuationSizeBytes);
        return ranges.ToArray();
    }

    public static void NoteRegistration() => Interlocked.Increment(ref _registrations);

    public static long Registrations => Interlocked.Read(ref _registrations) + Gen5ShaderTranslator.FusedProgramRegistrations;

    public RegisteredShader Require(ulong codeAddress, string label, ReadOnlySpan<uint> userData = default) => RequireEntry(codeAddress, label, userData).Shader;

    internal ShaderHeaderEntry RequireEntry(ulong codeAddress, string label, ReadOnlySpan<uint> userData = default, bool allowRawCode = false,
        uint rawScratchDwords = 0)
    {
        var slot = (int)(((codeAddress >> 8) ^ (codeAddress >> 16)) & 31);
        while (true)
        {
            var registrations = Registrations;
            if (_frontend is not null && _snapshotOf(codeAddress) is null)
                return new ShaderHeaderEntry(Read(codeAddress, label, userData), registrations);

            var recent = Volatile.Read(ref _recent);
            var hit = recent is null ? null : Volatile.Read(ref recent[slot]);
            if (hit is not null && hit.Shader.CodeAddress == codeAddress &&
                CanReuseEntry(hit, codeAddress, registrations, allowRawCode, rawScratchDwords))
                return hit;

            ShaderHeaderEntry? cached;
            lock (_entries)
                _entries.TryGetValue(codeAddress, out cached);

            // Guest memory reads can wait for the render thread, which can be waiting for a shader lookup.
            var entry = cached;
            if (entry is null || ReferenceEquals(entry, hit) ||
                !CanReuseEntry(entry, codeAddress, registrations, allowRawCode, rawScratchDwords))
            {
                entry = allowRawCode && _context.TargetGeneration == Generation.Gen5 && _snapshotOf(codeAddress) is null
                    ? ReadRawCode(codeAddress, label, registrations, rawScratchDwords)
                    : new ShaderHeaderEntry(Read(codeAddress, label), registrations);
            }

            lock (_entries)
            {
                if (!ReferenceEquals(_entries.GetValueOrDefault(codeAddress), cached) || Registrations != registrations)
                    continue;

                if (!ReferenceEquals(entry, cached))
                    _entries[codeAddress] = entry;
                if (entry.Shader.CodeAddress == codeAddress)
                {
                    _recent ??= new ShaderHeaderEntry?[32];
                    Volatile.Write(ref _recent[slot], entry);
                }
                return entry;
            }
        }
    }

    internal bool TryReadFrontendShader(ulong codeAddress, string label, ReadOnlySpan<uint> userData, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out RegisteredShader? shader)
    {
        shader = null;
        if (_frontend is null || _snapshotOf(codeAddress) is not null) return false;
        try
        {
            shader = _frontend.ReadShader(_context, codeAddress, label, userData) with { Frontend = _frontend };
            return true;
        }
        catch (InvalidDataException)
        {
            return false;
        }
    }

    private bool CanReuseEntry(ShaderHeaderEntry entry, ulong codeAddress, long registrations, bool allowRawCode, uint rawScratchDwords) =>
        entry.Registrations == registrations &&
        (entry.RawCode is null || (allowRawCode && entry.Shader.ScratchDwords >= rawScratchDwords && MatchesRawCode(codeAddress, entry.RawCode)));

    private bool MatchesRawCode(ulong address, ReadOnlySpan<byte> code)
    {
        if (_context.Memory.TryCompare(address, code, out var equal))
            return equal;

        Span<byte> buffer = stackalloc byte[256];
        while (!code.IsEmpty)
        {
            var count = Math.Min(code.Length, buffer.Length);
            var chunk = buffer[..count];
            if (!_context.Memory.TryRead(address, chunk) || !chunk.SequenceEqual(code[..count]))
                return false;
            code = code[count..];
            address += (uint)count;
        }
        return true;
    }

    private ShaderHeaderEntry ReadRawCode(ulong address, string label, long registrations, uint scratchDwords)
    {
        byte[] code;
        try
        {
            code = DecodeRawCode(address);
        }
        catch (InvalidDataException exception)
        {
            throw GpuFatal.Fatal($"The direct shader binary is invalid: label={label} shader=0x{address:X16} error={exception.Message}");
        }

        var shader = new RegisteredShader(address, 0, (uint)code.Length, scratchDwords, 0, 0, 0) { IsRawProgram = true };
        return new ShaderHeaderEntry(shader, registrations) { RawCode = code, IdentityHash = XxHash3.HashToUInt64(code) };
    }

    private byte[] DecodeRawCode(ulong address)
    {
        if (!Gen5ShaderTranslator.TryDecodeProgram(_context, address, out var program, out var error))
            throw new InvalidDataException(error);

        var lastInstruction = program.Instructions[^1];
        var size = lastInstruction.Pc + (uint)lastInstruction.Words.Count * sizeof(uint);
        var code = new byte[size];
        if (!_context.Memory.TryRead(address, code))
            throw new InvalidDataException($"The direct shader code is unreadable: size=0x{size:X8}.");
        return code;
    }

    private RegisteredShader Read(ulong codeAddress, string label, ReadOnlySpan<uint> userData = default)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ShaderHeaderLookup);
        var snapshot = _snapshotOf(codeAddress);
        if (_frontend is not null && snapshot is null)
        {
            try
            {
                return _frontend.ReadShader(_context, codeAddress, label, userData) with { Frontend = _frontend };
            }
            catch (InvalidDataException exception)
            {
                throw GpuFatal.Fatal($"The shader binary is invalid: label={label} shader=0x{codeAddress:X16} error={exception.Message}");
            }
        }
        if (snapshot is null)
        {
            throw GpuFatal.Fatal($"The shader has no registered header: label={label} shader=0x{codeAddress:X16}.");
        }

        var codeSize = RequireCodeSize(snapshot, codeAddress, label);
        var continuationAddress = 0ul;
        var continuationSize = 0u;
        uint continuationScratchDwords = 0;
        if (_fusedPartsOf(codeAddress) is { } parts)
        {
            continuationAddress = parts.ContinuationAddress;
            continuationSize = parts.ContinuationSizeBytes;
            if (continuationSize == 0 || continuationSize % sizeof(uint) != 0)
            {
                throw GpuFatal.Fatal($"The shader header carries an invalid code size: label={label} shader=0x{parts.ContinuationAddress:X16} size=0x{continuationSize:X8}.");
            }
            if (parts.ContinuationScratchDwords is not { } scratch)
            {
                throw GpuFatal.Fatal($"The continuation shader scratch size is unreadable: label={label} shader=0x{parts.ContinuationAddress:X16}.");
            }
            continuationScratchDwords = scratch;
        }

        // Every draw resolves its shaders again, so an unchanged descriptor hands back the record made from it last time
        // instead of a new one: the resolve memo revalidates a draw by record identity (ShaderPipelineCache.TryTakeResolveMemo),
        // so a registration of another shader, which bumps the global count and rebuilds this address's entry, keeps the
        // draw's memo (the fork's record reuse, kept over upstream's capture-at-create snapshots). A registration that
        // captures different descriptor contents gets a new record. The map is concurrent, so the hit takes no lock.
        var fused = continuationAddress == 0 ? (FusedProgramParts?)null : new FusedProgramParts(continuationAddress, continuationSize, continuationScratchDwords);
        if (_records.TryGetValue(codeAddress, out var recent) && recent.Fused == fused && SameDescriptor(recent.Snapshot, snapshot))
        {
            return recent.Shader;
        }

        var created = new RegisteredShader(
            codeAddress,
            snapshot.HeaderAddress,
            codeSize,
            snapshot.ScratchDwords,
            snapshot.InputSemanticsCount,
            continuationAddress,
            continuationSize)
        {
            ContinuationScratchDwords = continuationScratchDwords,
            InputSemantics = snapshot.InputSemantics,
            HasUserData = snapshot.HasUserData,
            UserDataReadable = snapshot.UserDataReadable,
            DirectResourceCount = snapshot.DirectResourceCount,
            DirectResourceOffsets = snapshot.DirectResourceOffsets,
        };

        // Bounded: dropping the records only costs rebuilding them.
        if (_records.Count >= MaxRecords && !_records.ContainsKey(codeAddress))
        {
            _records.Clear();
        }

        _records[codeAddress] = (snapshot, fused, created);

        CheckSplitVisibility(created);
        return created;
    }

    private static bool SameDescriptor(ShaderDescriptorSnapshot recent, ShaderDescriptorSnapshot snapshot) =>
        ReferenceEquals(recent, snapshot) ||
        (recent.HeaderAddress == snapshot.HeaderAddress && recent.CodeSizeBytes == snapshot.CodeSizeBytes &&
         recent.ScratchDwords == snapshot.ScratchDwords && recent.InputSemanticsCount == snapshot.InputSemanticsCount &&
         recent.HasUserData == snapshot.HasUserData && recent.UserDataReadable == snapshot.UserDataReadable &&
         recent.DirectResourceCount == snapshot.DirectResourceCount &&
         recent.InputSemantics.AsSpan().SequenceEqual(snapshot.InputSemantics) &&
         (recent.DirectResourceOffsets is null) == (snapshot.DirectResourceOffsets is null) &&
         recent.DirectResourceOffsets.AsSpan().SequenceEqual(snapshot.DirectResourceOffsets) &&
         recent.HeaderBytes.AsSpan().SequenceEqual(snapshot.HeaderBytes));

    // The two-process split's GPU process reads shader code from the shared backing (module .rodata,
    // direct memory); a new record names any that is not there. The header is not read on the GPU path:
    // its fields were captured when the shader was created (ShaderDescriptorSnapshot).
    private void CheckSplitVisibility(RegisteredShader shader)
    {
        if (!SharpEmu.HLE.GuestMemory.SplitPrivateAccess.Enabled)
        {
            return;
        }

        foreach (var (address, sizeBytes) in shader.CodeRanges)
        {
            SharpEmu.HLE.GuestMemory.SplitPrivateAccess.CheckGpuRead(_context.Memory, address, sizeBytes, "shader-code");
        }
    }

    // A bounded, nonfatal description for diagnostics of draws that remain rejected.
    internal bool TryGetDiagnosticCodeRanges(ulong address, out (ulong Address, uint SizeBytes)[] ranges)
    {
        ranges = [];
        static bool ValidSize(uint size) => size != 0 && size % sizeof(uint) == 0 && size <= 1024 * 1024;
        if (_snapshotOf(address) is not { } snapshot || !ValidSize(snapshot.CodeSizeBytes) ||
            address > ulong.MaxValue - snapshot.CodeSizeBytes) return false;
        var size = snapshot.CodeSizeBytes;
        if (_fusedPartsOf(address) is { } parts)
        {
            var continuationSize = parts.ContinuationSizeBytes;
            if (!ValidSize(continuationSize) ||
                parts.ContinuationAddress == 0 || parts.ContinuationAddress > ulong.MaxValue - continuationSize ||
                (ulong)size + continuationSize > 1024 * 1024) return false;
            ranges = [(address, size), (parts.ContinuationAddress, continuationSize)];
        }
        else ranges = [(address, size)];
        return true;
    }

    public RegisteredShader? RequireMergedHull(ulong localAddress, ulong hullAddress, ReadOnlySpan<uint> userData)
    {
        if (_frontend is null || _snapshotOf(localAddress) is not null)
            return null;
        try
        {
            return _frontend.ReadMergedHull(_context, localAddress, hullAddress, userData) is { } shader
                ? shader with { Frontend = _frontend }
                : null;
        }
        catch (InvalidDataException exception)
        {
            throw GpuFatal.Fatal($"The shader binary is invalid: label=merged-hull shader=0x{localAddress:X16} hull=0x{hullAddress:X16} error={exception.Message}");
        }
    }

    private static uint RequireCodeSize(ShaderDescriptorSnapshot snapshot, ulong codeAddress, string label)
    {
        var codeSize = snapshot.CodeSizeBytes;
        if (codeSize == 0 || codeSize % sizeof(uint) != 0)
        {
            var dump = Convert.ToHexString(snapshot.HeaderBytes);
            throw GpuFatal.Fatal($"The shader header carries an invalid code size: label={label} shader=0x{codeAddress:X16} size=0x{codeSize:X8} header=0x{snapshot.HeaderAddress:X16} bytes={dump}.");
        }

        return codeSize;
    }
}
