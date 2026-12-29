// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;

namespace SharpEmu.ShaderCompiler.Resources;

// Where a FLAT access can land: LDS or scratch when its high dword lies in the shared
// or private aperture, otherwise global memory.
public enum FlatAddressSpace : byte
{
    // No aperture reaches the address: an ordinary device address.
    Global,
    // The address is built from SHARED_BASE/SHARED_LIMIT.
    Shared,
    // The address is built from PRIVATE_BASE/PRIVATE_LIMIT.
    Private,
    // Both apertures reach the address; the aperture is chosen per lane.
    SharedOrPrivate,
}

public enum MemoryResourceKind : byte
{
    None,
    ScalarBuffer,
    ScalarAddress,
    Buffer,
    Flat,
    Global,
    Scratch,
    LocalDataShare,
    GlobalDataShare,
    Image,
    Sampler,
}

public enum MemoryAccess : byte
{
    None,
    Read,
    Write,
    Atomic,
}

public enum ImageDimension : byte
{
    Unknown,
    Dim1D,
    Dim1DArray,
    Dim2D,
    Dim3D,
    Dim2DArray,
    Dim2DMsaa,
    Dim2DMsaaArray,
}

public enum ImageResourceClass : byte
{
    None,
    Sampled,
    Storage,
}

[Flags]
public enum ImageSampleFlags : ushort
{
    None = 0,
    Compare = 1 << 3,
    Adjust = 1 << 10,
}

// The decoded facts of one memory access, one entry per accessed dword for scalar
// loads. The tracker fills Resource and Sampler; the planner sets PlanningOnly.
public sealed class MemoryAccessInfo
{
    public const uint NoResource = uint.MaxValue;

    public uint Pc { get; init; }
    public string Opcode { get; init; } = string.Empty;
    public MemoryResourceKind Kind { get; init; }
    public MemoryAccess Access { get; init; }
    public uint Resource { get; set; } = NoResource;
    public uint Sampler { get; set; } = NoResource;
    public uint Offset { get; init; }
    // Small numbers, held in a byte each: a title's programs have over a million accesses. One that does not fit throws.
    public uint Dmask { get => _dmask; init => _dmask = checked((byte)value); }
    public uint DataDwords { get => _dataDwords; init => _dataDwords = checked((byte)value); }
    public uint DataBits { get => _dataBits; init => _dataBits = checked((byte)value); }
    public uint ComponentIndex { get => _componentIndex; init => _componentIndex = checked((byte)value); }
    public uint ComponentCount { get => _componentCount; init => _componentCount = checked((byte)value); }
    public uint DataFormat { get => _dataFormat; init => _dataFormat = checked((byte)value); }
    public uint NumberFormat { get => _numberFormat; init => _numberFormat = checked((byte)value); }
    private readonly byte _dmask;
    private readonly byte _dataDwords = 1;
    private readonly byte _dataBits = 32;
    private readonly byte _componentIndex;
    private readonly byte _componentCount = 1;
    private readonly byte _dataFormat;
    private readonly byte _numberFormat;
    public ImageSampleFlags ImageSampleFlags { get; init; }
    public ImageDimension ImageDimension { get; init; }
    // DIM_CUBE: the access addresses faces, which only a cube descriptor has.
    public bool ImageCube { get => Has(Facts.ImageCube); init => Set(Facts.ImageCube, value); }
    public ImageResourceClass ImageClass { get => (ImageResourceClass)((uint)_facts >> ImageClassShift & 3); init => SetTwoBits(ImageClassShift, (uint)value); }
    public bool NeedsSampler { get => Has(Facts.NeedsSampler); init => Set(Facts.NeedsSampler, value); }
    public bool AddressIsFull { get => Has(Facts.AddressIsFull); init => Set(Facts.AddressIsFull, value); }
    public bool DataSigned { get => Has(Facts.DataSigned); init => Set(Facts.DataSigned, value); }
    public bool Typed { get => Has(Facts.Typed); init => Set(Facts.Typed, value); }
    public bool Formatted { get => Has(Facts.Formatted); init => Set(Facts.Formatted, value); }
    public bool ImageHasMip { get => Has(Facts.ImageHasMip); init => Set(Facts.ImageHasMip, value); }
    // A _PCK load or store: raw texel bits, which need the guest format to pack.
    public bool ImagePacked { get => Has(Facts.ImagePacked); init => Set(Facts.ImagePacked, value); }
    // IMAGE_LOAD_*_PCK*: the load returns the texel's raw component bits, so the compiled shader needs the descriptor's format.
    public bool ImageRawLoad { get => Has(Facts.ImageRawLoad); init => Set(Facts.ImageRawLoad, value); }
    public bool ImageR128 { get => Has(Facts.ImageR128); init => Set(Facts.ImageR128, value); }
    public bool Glc { get => Has(Facts.Glc); init => Set(Facts.Glc, value); }
    public bool Slc { get => Has(Facts.Slc); init => Set(Facts.Slc, value); }
    public bool IndexEnabled { get => Has(Facts.IndexEnabled); init => Set(Facts.IndexEnabled, value); }
    public bool OffsetEnabled { get => Has(Facts.OffsetEnabled); init => Set(Facts.OffsetEnabled, value); }
    public bool PlanningOnly { get => Has(Facts.PlanningOnly); set => Set(Facts.PlanningOnly, value); }
    // A scalar load of a word an earlier store of the same dispatch wrote: the shader loads it, the host's copy is older.
    internal bool ReadAfterWrite { get => Has(Facts.ReadAfterWrite); set => Set(Facts.ReadAfterWrite, value); }
    // A FLAT access whose address derives from an LDS/scratch aperture. Set by the
    // device-address planner; such an access is routed per lane like the hardware
    // and has no device-address range of its own.
    public FlatAddressSpace AddressSpace { get => (FlatAddressSpace)((uint)_facts >> AddressSpaceShift & 3); set => SetTwoBits(AddressSpaceShift, (uint)value); }
    // A store or atomic through the device-address page table (ResourceTracker.NoteDeviceAddresses).
    public bool DeviceWrite { get => Has(Facts.DeviceWrite); set => Set(Facts.DeviceWrite, value); }
    // A FLAT access the device-address planner found never addresses a guest page: its
    // address lies in an aperture, or past the 48 bits a guest address has. It gets no
    // range, and as a store it writes no guest memory.
    public bool OutsideGuestMemory { get => Has(Facts.OutsideGuestMemory); set => Set(Facts.OutsideGuestMemory, value); }
    // A scalar buffer load whose descriptor only exists on the device: the shader reads
    // through the descriptor in its registers instead of a host-bound buffer.
    public bool DeviceDescriptor { get => Has(Facts.DeviceDescriptor); set => Set(Facts.DeviceDescriptor, value); }

    // The guest V# behind a buffer access, filled in by the resource tracker.
    // Null until then. Its provenance tells the backend which lowering
    // strategy to pick; the access shape (Typed/Formatted/Access) completes
    // the choice via GuestBufferDescriptor.ChooseStrategy.
    public GuestBufferDescriptor? BufferDescriptor { get; set; }

    // The yes-or-no facts and the two enums of up to four values, in one word for the same reason: a byte each made the object a
    // quarter larger. The thread that builds the plan is the only one to write them.
    private Facts _facts;
    private const int ImageClassShift = 24;
    private const int AddressSpaceShift = 26;

    [Flags]
    private enum Facts : uint
    {
        ImageCube = 1 << 0,
        NeedsSampler = 1 << 1,
        AddressIsFull = 1 << 2,
        DataSigned = 1 << 3,
        Typed = 1 << 4,
        Formatted = 1 << 5,
        ImageHasMip = 1 << 6,
        ImagePacked = 1 << 7,
        ImageRawLoad = 1 << 8,
        ImageR128 = 1 << 9,
        Glc = 1 << 10,
        Slc = 1 << 11,
        IndexEnabled = 1 << 12,
        OffsetEnabled = 1 << 13,
        PlanningOnly = 1 << 14,
        DeviceWrite = 1 << 15,
        OutsideGuestMemory = 1 << 16,
        DeviceDescriptor = 1 << 17,
        ReadAfterWrite = 1 << 18,
    }

    private bool Has(Facts fact) => (_facts & fact) != 0;

    private void Set(Facts fact, bool value) => _facts = value ? _facts | fact : _facts & ~fact;

    private void SetTwoBits(int shift, uint value)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(value, 3u);
        _facts = (Facts)((uint)_facts & ~(3u << shift) | value << shift);
    }

    public bool IsAddressKind =>
        Kind is MemoryResourceKind.ScalarAddress or MemoryResourceKind.Flat or
            MemoryResourceKind.Global or MemoryResourceKind.Scratch;

    // The decoded facts of two accesses are the same when every field but the program
    // counter and the tracker's patches agree.
    public bool SameAccess(MemoryAccessInfo other) =>
        Kind == other.Kind && Access == other.Access && Offset == other.Offset && Dmask == other.Dmask &&
        DataDwords == other.DataDwords && DataBits == other.DataBits && ComponentIndex == other.ComponentIndex &&
        ComponentCount == other.ComponentCount && DataFormat == other.DataFormat && NumberFormat == other.NumberFormat &&
        ImageSampleFlags == other.ImageSampleFlags && ImageDimension == other.ImageDimension && ImageCube == other.ImageCube &&
        ImageClass == other.ImageClass && NeedsSampler == other.NeedsSampler && AddressIsFull == other.AddressIsFull &&
        DataSigned == other.DataSigned && Typed == other.Typed && Formatted == other.Formatted &&
        ImageHasMip == other.ImageHasMip && ImagePacked == other.ImagePacked && ImageRawLoad == other.ImageRawLoad && ImageR128 == other.ImageR128 && Glc == other.Glc && Slc == other.Slc &&
        IndexEnabled == other.IndexEnabled && OffsetEnabled == other.OffsetEnabled &&
        Resource == other.Resource && Sampler == other.Sampler && PlanningOnly == other.PlanningOnly &&
        DeviceDescriptor == other.DeviceDescriptor && AddressSpace == other.AddressSpace;
}

// Every memory access of a program, indexed by program counter and component.
public sealed class MemoryAccessTable
{
    private readonly List<MemoryAccessInfo> _entries = [];
    // Only for a table whose entries were not added in ascending order of program counter and component: a program's
    // instructions are in that order, and its table finds an entry by binary search.
    private Dictionary<(uint Pc, uint Component), int>? _indexByPc;

    public IReadOnlyList<MemoryAccessInfo> Entries => _entries;

    public int Count => _entries.Count;

    public MemoryAccessInfo this[int index] => _entries[index];

    public int Add(MemoryAccessInfo entry)
    {
        var index = _entries.Count;
        if (_indexByPc is null && index != 0 && Key(entry) <= Key(_entries[index - 1]))
        {
            _indexByPc = new(index + 1);
            for (var earlier = 0; earlier < index; earlier++)
            {
                _indexByPc[(_entries[earlier].Pc, _entries[earlier].ComponentIndex)] = earlier;
            }
        }

        _entries.Add(entry);
        if (_indexByPc is not null)
        {
            _indexByPc[(entry.Pc, entry.ComponentIndex)] = index;
        }

        return index;
    }

    private static ulong Key(MemoryAccessInfo entry) => Key(entry.Pc, entry.ComponentIndex);

    private static ulong Key(uint pc, uint component) => ((ulong)pc << 32) | component;

    // An entry added again under the same program counter and component replaces the earlier one here.
    public bool TryGetIndex(uint pc, uint component, out int index)
    {
        if (_indexByPc is { } indexByPc)
        {
            return indexByPc.TryGetValue((pc, component), out index);
        }

        var key = Key(pc, component);
        var low = 0;
        var high = _entries.Count - 1;
        while (low <= high)
        {
            var middle = (low + high) >>> 1;
            var found = Key(_entries[middle]);
            if (found == key)
            {
                index = middle;
                return true;
            }

            if (found < key) low = middle + 1;
            else high = middle - 1;
        }

        index = 0;
        return false;
    }

    public MemoryAccessInfo? Find(uint pc, uint component = 0) =>
        TryGetIndex(pc, component, out var index) ? _entries[index] : null;

    // One entry per memory instruction; scalar loads get one entry per loaded dword.
    public static MemoryAccessTable Build(Gen5ShaderProgram program, IReadOnlySet<uint>? fixedFunctionVertexLoads = null)
    {
        var table = new MemoryAccessTable();
        foreach (var instruction in program.Instructions)
        {
            if (instruction.Control is Gen5BufferMemoryControl && fixedFunctionVertexLoads?.Contains(instruction.Pc) == true)
                continue;
            switch (instruction.Control)
            {
                case Gen5ScalarMemoryControl scalar:
                    AddScalarLoad(table, instruction, scalar);
                    break;
                case Gen5BufferMemoryControl buffer:
                    table.Add(FromBuffer(instruction, buffer));
                    break;
                case Gen5GlobalMemoryControl global:
                    table.Add(FromGlobal(instruction, global));
                    break;
                case Gen5ImageControl image:
                    table.Add(FromImage(instruction, image));
                    break;
                case Gen5RayIntersectControl ray:
                    table.Add(FromRayIntersect(instruction, ray));
                    break;
                case Gen5DataShareControl share:
                    if (instruction.Opcode is "DsSwizzleB32" or "DsBpermuteB32" or "DsPermuteB32" or "DsNop")
                    {
                        break;
                    }
                    table.Add(new MemoryAccessInfo
                    {
                        Pc = instruction.Pc,
                        Opcode = instruction.Opcode,
                        Kind = share.Gds ? MemoryResourceKind.GlobalDataShare : MemoryResourceKind.LocalDataShare,
                        Access = DataShareAccess(instruction.Opcode),
                        Offset = instruction.Opcode == "DsBvhStackPush8Pop1RtnB32" ? 0 : share.SingleOffsetBytes,
                    });
                    break;
            }
        }

        table._entries.TrimExcess();
        return table;
    }

    private static void AddScalarLoad(MemoryAccessTable table, Gen5ShaderInstruction instruction, Gen5ScalarMemoryControl control)
    {
        var isBuffer = instruction.Opcode.StartsWith("SBufferLoad", StringComparison.Ordinal);
        for (uint component = 0; component < control.DestinationCount; component++)
        {
            table.Add(new MemoryAccessInfo
            {
                Pc = instruction.Pc,
                Opcode = instruction.Opcode,
                Kind = isBuffer ? MemoryResourceKind.ScalarBuffer : MemoryResourceKind.ScalarAddress,
                Access = MemoryAccess.Read,
                Offset = unchecked((uint)control.ImmediateOffsetBytes + component * sizeof(uint)),
                DataDwords = 1,
                ComponentIndex = component,
                ComponentCount = control.DestinationCount,
            });
        }
    }

    private static MemoryAccessInfo FromBuffer(Gen5ShaderInstruction instruction, Gen5BufferMemoryControl control)
    {
        var opcode = instruction.Opcode;
        var access = opcode.Contains("Atomic", StringComparison.Ordinal) ? MemoryAccess.Atomic
            : opcode.Contains("Store", StringComparison.Ordinal) ? MemoryAccess.Write
            : MemoryAccess.Read;
        var (bits, signed) = SubwordBits(opcode);
        uint dataFormat = 0;
        uint numberFormat = 0;
        if (control.Typed)
        {
            Gfx10UnifiedFormat.TryDecodeBuffer(control.TypedFormat, out dataFormat, out numberFormat);
        }

        return new MemoryAccessInfo
        {
            Pc = instruction.Pc,
            Opcode = opcode,
            Kind = MemoryResourceKind.Buffer,
            Access = access,
            Offset = unchecked((uint)control.OffsetBytes),
            // An atomic's DwordCount counts its data registers (CMPSWAP's comparator too);
            // the memory it reaches is one dword, or a pair for the X2 forms.
            DataDwords = access == MemoryAccess.Atomic
                ? (opcode.EndsWith("X2", StringComparison.Ordinal) ? 2u : 1u)
                : Math.Max(control.DwordCount, 1u),
            DataBits = bits,
            ComponentCount = Math.Max(control.DwordCount, 1u),
            DataFormat = dataFormat,
            NumberFormat = numberFormat,
            DataSigned = signed,
            Typed = control.Typed,
            Formatted = opcode.Contains("Format", StringComparison.Ordinal),
            Glc = control.Glc,
            Slc = control.Slc,
            IndexEnabled = control.IndexEnabled,
            OffsetEnabled = control.OffsetEnabled,
        };
    }

    private const uint NullScalarRegister = 125;

    private static MemoryAccessInfo FromGlobal(Gen5ShaderInstruction instruction, Gen5GlobalMemoryControl control)
    {
        var opcode = instruction.Opcode;
        var access = opcode.Contains("Atomic", StringComparison.Ordinal) ? MemoryAccess.Atomic
            : opcode.Contains("Store", StringComparison.Ordinal) ? MemoryAccess.Write
            : MemoryAccess.Read;
        var (bits, signed) = SubwordBits(opcode);
        return new MemoryAccessInfo
        {
            Pc = instruction.Pc,
            Opcode = opcode,
            Kind = opcode.StartsWith("Scratch", StringComparison.Ordinal)
                ? MemoryResourceKind.Scratch
                : control.UsesFlatAddress
                    ? MemoryResourceKind.Flat
                    : MemoryResourceKind.Global,
            Access = access,
            Offset = unchecked((uint)control.OffsetBytes),
            // GLOBAL_*_DWORD_ADDTID reaches one dword per lane past SADDR + offset.
            DataDwords = control.AddThreadId ? 64u : Math.Max(control.DwordCount, 1u),
            DataBits = bits,
            ComponentCount = Math.Max(control.DwordCount, 1u),
            DataSigned = signed,
            AddressIsFull = control.UsesFlatAddress || control.ScalarAddress == NullScalarRegister,
            Glc = control.Glc,
            Slc = control.Slc,
        };
    }

    // A BVH T# is not an image descriptor: the backend reads the nodes through device
    // addresses, so nothing is materialized here. The decoder gives the BVH opcodes a
    // Gen5RayIntersectControl, never a Gen5ImageControl. IMAGE_BVH8_INTERSECT_RAY returns
    // more dwords than the other forms (Gen5RayIntersectControl.DestinationDwords).
    private static MemoryAccessInfo FromRayIntersect(Gen5ShaderInstruction instruction, Gen5RayIntersectControl ray) => new()
    {
        Pc = instruction.Pc,
        Opcode = instruction.Opcode,
        Kind = MemoryResourceKind.None,
        Access = MemoryAccess.None,
        DataDwords = ray.DestinationDwords,
        ComponentCount = ray.DestinationDwords,
    };

    // A depth-reference (z-compare) access, from the opcode table: SAMPLE_CL, SAMPLE_CD and GATHER4_CL are not
    // comparisons, which a name-prefix test (ImageSampleC*, ImageGather4C*) would take them for.
    public static bool IsImageComparison(string opcode) => Gen5ImageOpcodes.Has(opcode, Gen5ImageOp.Compare);

    private static MemoryAccessInfo FromImage(Gen5ShaderInstruction instruction, Gen5ImageControl control)
    {
        var opcode = instruction.Opcode;
        var flags = Gen5ImageOpcodes.FlagsOf(opcode);
        var atomic = (flags & Gen5ImageOp.Atomic) != 0;
        var store = (flags & Gen5ImageOp.Store) != 0;
        var sampled = Gen5ImageOpcodes.UsesSampler(opcode);
        // SAMPLE_CL and SAMPLE_CD are not comparisons: only the opcode table's
        // z-compare operand makes a depth-reference access.
        var compare = (flags & Gen5ImageOp.Compare) != 0;
        var adjust = (flags & Gen5ImageOp.Adjust) != 0;
        return new MemoryAccessInfo
        {
            Pc = instruction.Pc,
            Opcode = opcode,
            Kind = MemoryResourceKind.Image,
            Access = atomic ? MemoryAccess.Atomic : store ? MemoryAccess.Write : MemoryAccess.Read,
            ImageClass = atomic || store ? ImageResourceClass.Storage : ImageResourceClass.Sampled,
            NeedsSampler = sampled,
            Dmask = control.Dmask,
            ImageDimension = DecodeImageDimension(control.Dimension),
            ImageCube = control.Dimension == 3,
            ImageSampleFlags =
                (compare ? ImageSampleFlags.Compare : ImageSampleFlags.None) |
                (adjust ? ImageSampleFlags.Adjust : ImageSampleFlags.None),
            ImageHasMip = (flags & Gen5ImageOp.Mip) != 0,
            ImagePacked = (flags & Gen5ImageOp.Packed) != 0,
            // IMAGE_LOAD_*_PCK* only; a PCK store packs but returns nothing.
            ImageRawLoad = (flags & (Gen5ImageOp.Load | Gen5ImageOp.Packed)) == (Gen5ImageOp.Load | Gen5ImageOp.Packed),
            ImageR128 = instruction.Words.Count != 0 && ((instruction.Words[0] >> 15) & 1) != 0,
            Glc = control.Glc,
            Slc = control.Slc,
        };
    }

    public static ImageDimension DecodeImageDimension(uint dimension) => dimension switch
    {
        0 => ImageDimension.Dim1D,
        1 => ImageDimension.Dim2D,
        2 => ImageDimension.Dim3D,
        3 => ImageDimension.Dim2DArray,
        4 => ImageDimension.Dim1DArray,
        5 => ImageDimension.Dim2DArray,
        6 => ImageDimension.Dim2DMsaa,
        7 => ImageDimension.Dim2DMsaaArray,
        _ => ImageDimension.Unknown,
    };

    private static (uint Bits, bool Signed) SubwordBits(string opcode)
    {
        if (opcode.Contains("byte", StringComparison.OrdinalIgnoreCase))
        {
            return (8, opcode.Contains("Sbyte", StringComparison.Ordinal));
        }

        if (opcode.Contains("short", StringComparison.OrdinalIgnoreCase))
        {
            return (16, opcode.Contains("Sshort", StringComparison.Ordinal));
        }

        return (32, false);
    }

    private static MemoryAccess DataShareAccess(string opcode) =>
        opcode == "DsBvhStackPush8Pop1RtnB32" || Gen5ShaderTranslator.IsDataShareAtomic(opcode) ||
        opcode is "DsCondxchg32RtnB64" or "DsOrderedCount" ||
        opcode.StartsWith("DsGws", StringComparison.Ordinal) ? MemoryAccess.Atomic
        : opcode.StartsWith("DsWrite", StringComparison.Ordinal) ? MemoryAccess.Write
        : MemoryAccess.Read;
}
