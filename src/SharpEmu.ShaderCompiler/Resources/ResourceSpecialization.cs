// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Generic;
using System.Linq;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Resources;

// The SPIR-V translator reads an indexed buffer's stride from the binding's V# at run time (BindingLayout.BufferStridesDword)
// and ignores PackedStride; the MSL translator addresses buffers by it (BufferResource.PackedStride), which PortableBufferWord
// narrows to the addressing-mode bits when the stride itself is shader data.
public readonly record struct BufferSpecialization(uint PackedStride, uint DescriptorFormat, uint DescriptorSwizzle)
{
    // No stride specialized: what a caller that leaves the stride to the run time records.
    public BufferSpecialization(uint descriptorFormat, uint descriptorSwizzle) : this(0, descriptorFormat, descriptorSwizzle)
    {
    }
}

// The module-affecting layout of one bounded runtime V# table. Candidate descriptors
// themselves are appended to Buffers; this names their contiguous run and the flattened
// key mapping, so the switch body does not have to embed per-draw addresses.
public readonly record struct BufferCandidateTableSpecialization(
    uint FirstCandidate,
    uint CandidateCount,
    uint MappingOffset,
    uint SearchIterations);

// The module-affecting state of one guest S# that a host sampler state cannot carry.
// LodBias says only whether the S# LOD_BIAS is not zero (0 or 1). Its value is shader data (RuntimeSamplerBias), never a
// permutation: a title with dynamic resolution sets another bias at every render size, and a program per bias recompiled
// every shader then. It keeps the name and type it had when it held the value, because the recorded lists are named after
// them (GraphicsPrewarmList's schema fingerprint) and hold such values: whatever is read becomes 0 or 1 here.
// MirrorOnceBorderAxes has bit 0, 1, 2 set for a CLAMP_X, _Y, _Z of MIRROR_ONCE_BORDER;
// BorderColorType is the S# BORDER_COLOR_TYPE when any is set. ForceDegamma is the S# FORCE_DEGAMMA (word 0, bit 20).
// Reduction is the FILTER_MODE (word 0, bits 30:29: 1 minimum, 2 maximum) of a sampler that filters linearly, and
// ReductionAcrossLevels says its mip filter is linear too, so the reduction spans the two levels.
public readonly record struct SamplerSpecialization(
    int LodBias, uint MirrorOnceBorderAxes = 0, uint BorderColorType = 0, bool ForceDegamma = false,
    uint Reduction = 0, bool ReductionAcrossLevels = false)
{
    private readonly int _lodBias = LodBias != 0 ? 1 : 0;

    public int LodBias { get => _lodBias; init => _lodBias = value != 0 ? 1 : 0; }
}

public readonly record struct ImageSpecialization(
    ImageNumericClass NumericClass,
    ImageDimension Dimension,
    uint MipCount,
    uint ConversionFormat,
    uint ShaderSwizzle,
    uint IndirectRoot,
    uint IndirectMappingOffset,
    uint IndirectSearchIterations,
    bool Cube,
    int EmulatedCompareFunction = -1,
    uint PackedFormat = DescriptorConstants.InvalidFormat,
    uint BindlessTable = 0,
    // The descriptor's 9-bit format when a PCK load reads the image (it needs the component widths and number type), else 0.
    uint RawFormat = 0)
{
    // BindlessTable is the slot plus one, so a specialization recorded before the field
    // existed (a corpus record, a persisted cache) reads as not bindless.
    [System.Text.Json.Serialization.JsonIgnore]
    public uint BindlessSlot => BindlessTable == 0 ? DescriptorConstants.NoIndex : BindlessTable - 1;
}

// The module-affecting resource state of one draw. Addresses and descriptor payloads
// stay in the snapshot, so they never create a permutation.
public sealed class ResourceSpecialization : IEquatable<ResourceSpecialization>
{
    // The plan's base buffer count; Buffers beyond it are materialized candidates.
    public int BaseBufferCount { get => _baseBufferCount; init => _baseBufferCount = value; }
    public bool StableImageBindings { get => _stableImageBindings; init => _stableImageBindings = value; }
    // The lists start empty on first read rather than in the constructor: every draw builds one
    // of these with all of them set, and eager initializers allocated six lists it replaced.
    public List<BufferSpecialization> Buffers { get => _buffers ??= []; init => _buffers = value; }
    public List<ImageSpecialization> Images { get => _images ??= []; init => _images = value; }
    public List<BufferCandidateTableSpecialization> BufferCandidateTables { get => _bufferCandidateTables ??= []; init => _bufferCandidateTables = value; }
    public List<uint> ImageDescriptorGroups { get => _imageDescriptorGroups ??= []; init => _imageDescriptorGroups = value; }
    public List<uint> SamplerDescriptorGroups { get => _samplerDescriptorGroups ??= []; init => _samplerDescriptorGroups = value; }

    // One entry per plan sampler, or none when every entry would be the default, so the
    // common case keeps the specialization (and the cache keys built from it) it had
    // before samplers were specialized.
    public List<SamplerSpecialization> Samplers { get => _samplers ??= []; init => _samplers = value; }

    private int _baseBufferCount;
    private bool _stableImageBindings;
    private List<BufferSpecialization>? _buffers;
    private List<ImageSpecialization>? _images;
    private List<BufferCandidateTableSpecialization>? _bufferCandidateTables;
    private List<uint>? _imageDescriptorGroups;
    private List<uint>? _samplerDescriptorGroups;
    private List<SamplerSpecialization>? _samplers;

    public bool Equals(ResourceSpecialization? other) =>
        ReferenceEquals(this, other) || other is not null && StableImageBindings == other.StableImageBindings &&
        BaseBufferCount == other.BaseBufferCount && Buffers.SequenceEqual(other.Buffers) &&
        Images.SequenceEqual(other.Images) && BufferCandidateTables.SequenceEqual(other.BufferCandidateTables) &&
        ImageDescriptorGroups.SequenceEqual(other.ImageDescriptorGroups) &&
        SamplerDescriptorGroups.SequenceEqual(other.SamplerDescriptorGroups) &&
        Samplers.SequenceEqual(other.Samplers);

    public override bool Equals(object? obj) => Equals(obj as ResourceSpecialization);

    // Diagnostics: the first list entry that differs from other's, with both values, or null when Equals holds.
    public string? DifferenceFrom(ResourceSpecialization other)
    {
        static string? First<T>(string name, List<T> left, List<T> right)
        {
            for (var index = 0; index < Math.Max(left.Count, right.Count); index++)
            {
                if (index >= left.Count || index >= right.Count || !EqualityComparer<T>.Default.Equals(left[index], right[index]))
                {
                    var a = index < left.Count ? left[index]?.ToString() : "none";
                    var b = index < right.Count ? right[index]?.ToString() : "none";
                    return $"{name}[{index}] {a} vs {b}";
                }
            }

            return null;
        }

        if (Equals(other)) return null;
        if (BaseBufferCount != other.BaseBufferCount) return $"base_buffers {BaseBufferCount} vs {other.BaseBufferCount}";
        return First("buffers", Buffers, other.Buffers) ?? First("images", Images, other.Images) ??
            First("candidate_tables", BufferCandidateTables, other.BufferCandidateTables) ??
            First("image_groups", ImageDescriptorGroups, other.ImageDescriptorGroups) ??
            First("sampler_groups", SamplerDescriptorGroups, other.SamplerDescriptorGroups) ??
            First("samplers", Samplers, other.Samplers) ?? "unequal";
    }

    /// <summary>Whether the two differ in nothing but how the plan's own buffers place their records (their PackedStride).</summary>
    public bool DiffersOnlyInBufferPlacement(ResourceSpecialization other)
    {
        if (Buffers.Count != other.Buffers.Count || Equals(other))
        {
            return false;
        }

        var placedAlike = other.Clone();
        for (var index = 0; index < Buffers.Count; index++)
        {
            placedAlike.Buffers[index] = other.Buffers[index] with { PackedStride = Buffers[index].PackedStride };
        }

        return Equals(placedAlike);
    }

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(BaseBufferCount);
        hash.Add(StableImageBindings);
        foreach (var buffer in Buffers)
        {
            hash.Add(buffer);
        }

        foreach (var image in Images)
        {
            hash.Add(image);
        }

        foreach (var table in BufferCandidateTables)
        {
            hash.Add(table);
        }

        foreach (var group in ImageDescriptorGroups) hash.Add(group);
        foreach (var group in SamplerDescriptorGroups) hash.Add(group);
        foreach (var sampler in Samplers) hash.Add(sampler);
        return hash.ToHashCode();
    }

    public ResourceSpecialization Clone() => new()
    {
        BaseBufferCount = BaseBufferCount,
        StableImageBindings = StableImageBindings,
        Buffers = [.. Buffers],
        Images = [.. Images],
        BufferCandidateTables = [.. BufferCandidateTables],
        ImageDescriptorGroups = [.. ImageDescriptorGroups],
        SamplerDescriptorGroups = [.. SamplerDescriptorGroups],
        Samplers = [.. Samplers],
    };

    // For the materializer's own scratch only (ResourceMaterializer.SpecializationScratch): everything but the buffers, images
    // and candidate tables, which it has filled in place.
    internal void Fill(int baseBufferCount, bool stableImageBindings, List<uint> imageGroups, List<uint> samplerGroups,
        List<SamplerSpecialization> samplers)
    {
        _baseBufferCount = baseBufferCount;
        _stableImageBindings = stableImageBindings;
        _imageDescriptorGroups = imageGroups;
        _samplerDescriptorGroups = samplerGroups;
        _samplers = samplers;
    }

    // As Clone into this scratch object, with the first images only and room for more.
    internal void FillFrom(ResourceSpecialization source, int images, int imageCapacity)
    {
        _baseBufferCount = source._baseBufferCount;
        _stableImageBindings = source._stableImageBindings;
        Refill(Buffers, source.Buffers);
        Refill(BufferCandidateTables, source.BufferCandidateTables);
        Refill(ImageDescriptorGroups, source.ImageDescriptorGroups);
        Refill(SamplerDescriptorGroups, source.SamplerDescriptorGroups);
        Refill(Samplers, source.Samplers);
        Images.Clear();
        Images.EnsureCapacity(imageCapacity);
        Images.AddRange(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(source.Images)[..images]);

        static void Refill<T>(List<T> list, List<T> from)
        {
            list.Clear();
            list.AddRange(from);
        }
    }

    // The specialization of a plan before any draw: raw buffers and the tracked image classes. An image every access of
    // which is a DIM_CUBE instruction is a cube: nothing else can be read through it (ImageResource.CubeAccess).
    // stableImageBindings: the plan's image binding policy (ShaderResourcePlan.StableImageBindings), which ApplyTo checks.
    public static ResourceSpecialization Default(ShaderResourceInfo info, bool stableImageBindings = false) => new()
    {
        BaseBufferCount = info.Buffers.Count,
        StableImageBindings = stableImageBindings,
        Buffers = info.Buffers.Select(_ => new BufferSpecialization(0, DescriptorConstants.InvalidFormat, DescriptorConstants.IdentityDestinationSelect)).ToList(),
        Images = info.Images.Select(image => new ImageSpecialization(
            image.NumericClass == ImageNumericClass.Unsupported
                ? (image.Atomic64 ? ImageNumericClass.Uint64 : image.Atomic ? ImageNumericClass.Uint : ImageNumericClass.Float)
                : image.NumericClass,
            image.Dimension == ImageDimension.Unknown ? ImageDimension.Dim2D : image.Dimension,
            image.MipCount, image.ConversionFormat, image.ShaderSwizzle,
            image.IndirectRoot, image.IndirectMappingOffset, image.IndirectSearchIterations, image.Cube || image.CubeAccess, image.EmulatedCompareFunction)).ToList(),
    };

    // What a dispatch or draw of the plan will most likely specialize it with, for work done before the first one: Default,
    // with the numeric class of a directly bound image taken from what the program does with its texels. An image the shader
    // picks at run time (a heap or call record, a table) has a fixed class here, and the shader asks for the real one.
    public static ResourceSpecialization Predict(ShaderResourcePlan plan)
    {
        var specialization = Default(plan.Info, plan.StableImageBindings);
        var classes = Gen5ImageLoadClassAnalysis.Analyze(plan.Graph.Program, plan.Graph.Memory.Entries, plan.Info.Images.Count);
        for (var index = 0; index < classes.Length; index++)
        {
            var image = plan.Info.Images[index];
            var source = plan.DescriptorSources[(int)image.Source];
            if (source.Heap is null && source.CallRecord is null && source.IndirectImage is null &&
                classes[index] is ImageNumericClass.Uint or ImageNumericClass.Sint && image.NumericClass == ImageNumericClass.Unsupported &&
                !image.Atomic && !image.DepthCompare && image.IndirectRoot == DescriptorConstants.NoIndex)
            {
                specialization.Images[index] = specialization.Images[index] with { NumericClass = classes[index] };
            }
        }

        return specialization;
    }
}

// A plan's resource tables with one draw's specialization applied, which the emitter
// compiles against. Sampler overrides name the point-filtering duplicate an access uses.
public sealed class SpecializedResourceInfo
{
    public ShaderResourceInfo Info { get; init; } = new();
    public IReadOnlyDictionary<int, uint> SamplerByMemoryIndex { get; init; } = new Dictionary<int, uint>();
}
