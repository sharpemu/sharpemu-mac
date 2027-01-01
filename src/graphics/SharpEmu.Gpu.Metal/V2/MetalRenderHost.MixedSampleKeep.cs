// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Runtime.InteropServices;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// The temporaries of a mixed-sample pass (MetalRenderHost.MixedSampleColor) kept as the current copy of its targets.
///
/// Ghost of Tsushima draws its checkerboard G-buffer in seven such passes a frame: a commit, or a dispatch that reads the
/// depth, ends each, and most are followed by the next with nothing between them that could look at the colour. Each filled
/// the temporaries from the real textures and wrote those again at its end, in every tile, for as few as five draws: about a
/// millisecond and a half a pass. So a pass now leaves its colour in the temporaries, and the next one that draws into the
/// same targets loads them; a tile neither draws into is then skipped, as in any pass that loads and stores a texture. The
/// real texture is owed the colour, and takes it (lands) before anything that could read or write it is encoded:
///
///   a pass        that attaches it at its own sample count, or in another format or area
///   a draw        whose stages bind it, or whose tables or heap hold it. Such a draw cannot stay in a pass that was itself
///                 continued from kept temporaries of the texture either: the pass ends, the colour lands, and a new one begins
///   a dispatch    likewise
///   a transfer    that names it, or names no texture at all
///   a clear       of it encoded on its own; one that is a pass's load action needs nothing of what was there
///   a flip        lands all
///
/// These are the places where a clear that waits for its pass is encoded (MaterializePendingClears), which has to come before
/// the same readers. A commit is none of them: the temporaries outlive it.
///
/// Only what sample 0 alone decides is kept (RenderingState.CoverageSamples): the kept sample 0 is then the texel, and what
/// the others hold does not matter. A texture that lies in guest memory itself is not kept, since a buffer reads it unseen.
///
/// SHARPEMU_METAL_V2_KEEP_MIXED=0 writes the real textures at the end of every pass. verify writes them too and compares them
/// with the temporaries whenever a pass goes on from those: a texel that differs was written by something this file did not
/// notice. poison paints the real textures magenta while they are owed their colour, so a reader it did not notice shows.
/// </summary>
internal sealed partial class MetalRenderHost
{
    internal enum KeptColorCheck
    {
        None,
        Verify,
        Poison,
    }

    private static readonly string? KeepMixedSetting = Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_KEEP_MIXED");

    // Per host, so tests can drive all of them in one process.
    internal bool KeepsMixedColor { get; set; } = KeepMixedSetting != "0";

    internal KeptColorCheck KeptColorChecks { get; set; } = KeepMixedSetting switch
    {
        "verify" => KeptColorCheck.Verify,
        "poison" => KeptColorCheck.Poison,
        _ => KeptColorCheck.None,
    };

    // A target owed its colour. View, with the level and slice in it, is what the pass attached and is written through; it is
    // retained. Root, with the level and layer in that, says which texels they are.
    private readonly record struct KeptColor(
        nint View, uint Level, uint Slice, nint Root, uint RootLevel, uint RootLayer,
        nint Temporary, ulong Format, uint Samples, uint Width, uint Height, bool Landed);

    private const int MaxKeptColors = 16;
    private readonly List<KeptColor> _keptColors = [];

    // The attachments of the open pass that it leaves in their temporaries, those it went on from, those whose real texture
    // does not hold what the pass began with, and those whose real texture it writes at its end in tile memory.
    private uint _mixedKept;
    private uint _mixedContinued;
    private uint _mixedStale;
    private uint _mixedWritten;

    private long _keptTargets;
    private long _keptContinued;
    private readonly long[] _keptLandings = new long[Enum.GetValues<KeptLanding>().Length];

    private enum KeptLanding : byte
    {
        Attachment,
        Draw,
        Dispatch,
        Transfer,
        Clear,
        Flip,
        Limit,
    }

    /// <summary>Targets left in their temporaries, those a later pass went on from, and those that landed, since the last call.</summary>
    internal (long Kept, long Continued, long Landed) TakeKeptColors()
    {
        var landed = 0L;
        for (var reason = 0; reason < _keptLandings.Length; reason++)
        {
            landed += Interlocked.Exchange(ref _keptLandings[reason], 0);
        }

        return (Interlocked.Exchange(ref _keptTargets, 0), Interlocked.Exchange(ref _keptContinued, 0), landed);
    }

    /// <summary>Targets that are owed their colour now (tests), and the commit of a flip, before which all land.</summary>
    internal int KeptColorCount => _keptColors.Count;

    internal void FlushForPresentForTest() => FlushCommandBuffer(PassEndCause.Present);

    private string TakeKeptColorReport()
    {
        var landings = string.Join(",", Enum.GetValues<KeptLanding>().Select(reason => string.Create(CultureInfo.InvariantCulture,
            $"{reason.ToString().ToLowerInvariant()}:{Interlocked.Exchange(ref _keptLandings[(int)reason], 0)}")));
        return string.Create(CultureInfo.InvariantCulture,
            $"mixed_kept=[targets:{Interlocked.Exchange(ref _keptTargets, 0)},continued:{Interlocked.Exchange(ref _keptContinued, 0)},{landings}]");
    }

    // Whether the attachment's colour may stay in its temporary: one TakeMixedColorTiles took, which has checked that it is one
    // layer and the whole level.
    private bool MayKeepMixedColor(nint real) =>
        KeepsMixedColor && _mixedColorCoverage == 1 && MetalNative.Send(RootTexture(real), SelTextureBuffer) == 0;

    private static readonly nint SelTextureBuffer = MetalNative.Selector("buffer");

    private int FindKeptColor(nint root, uint level, uint layer)
    {
        for (var index = 0; index < _keptColors.Count; index++)
        {
            if (_keptColors[index].Root == root && _keptColors[index].RootLevel == level && _keptColors[index].RootLayer == layer)
            {
                return index;
            }
        }

        return -1;
    }

    // The temporary the attachment goes on from, or zero. What it is owed otherwise lands, or is dropped where a clear
    // replaces every texel of it.
    private nint TakeKeptColor(int index, ulong format, uint samples, uint width, uint height, bool keeps, bool cleared)
    {
        var at = FindKeptColor(_attachmentTextures[index], _attachmentRealLevels[index], _attachmentRealLayers[index]);
        if (at < 0)
        {
            return 0;
        }

        var kept = _keptColors[at];
        if (keeps && cleared)
        {
            DropKeptColor(at);
            return 0;
        }

        if (!keeps || kept.Format != format || kept.Samples != samples || kept.Width != width || kept.Height != height)
        {
            LandKeptColors(KeptColorsOf(kept.Root), KeptLanding.Attachment);
            return 0;
        }

        DropKeptColor(at);
        Interlocked.Increment(ref _keptContinued);
        _mixedContinued |= 1u << index;
        if (KeptColorChecks == KeptColorCheck.Verify)
        {
            CompareKeptColor(in kept);
        }

        return kept.Temporary;
    }

    private void DropKeptColor(int at)
    {
        MetalNative.SendVoid(_keptColors[at].View, SelRelease);
        _keptColors.RemoveAt(at);
    }

    // A temporary that holds a target's colour, or that the pass being opened draws into already.
    private bool HoldsMixedColor(nint temporary, int opened)
    {
        for (var index = 0; index < opened; index++)
        {
            if (_mixedColorTemporary[index] == temporary)
            {
                return true;
            }
        }

        foreach (ref readonly var kept in CollectionsMarshal.AsSpan(_keptColors))
        {
            if (kept.Temporary == temporary)
            {
                return true;
            }
        }

        return false;
    }

    // At the end of a pass: its targets are owed what their temporaries hold.
    private void NoteKeptColors()
    {
        for (var index = 0; index < _mixedColorCount; index++)
        {
            if ((_mixedKept & (1u << index)) == 0)
            {
                continue;
            }

            var real = _mixedColorReal[index];
            MetalNative.Send(real, SelRetain);
            _keptColors.Add(new KeptColor(real, _mixedColorLevel[index], _mixedColorSlice[index], _passTextures[index],
                _passRealLevels[index], _passRealLayers[index], _mixedColorTemporary[index], _mixedColorFormat[index],
                _mixedColorSamples, _mixedColorWidth, _mixedColorHeight, Landed: KeptColorChecks == KeptColorCheck.Verify));
            Interlocked.Increment(ref _keptTargets);
            if (KeptColorChecks == KeptColorCheck.Poison)
            {
                EncodeMixedColorClear(EnsureCommandBuffer(), real, _mixedColorLevel[index], _mixedColorSlice[index],
                    new MtlClearColor { Red = 1, Green = 0, Blue = 1, Alpha = 1 });
            }
        }

        (_mixedKept, _mixedContinued, _mixedStale, _mixedWritten) = (0, 0, 0, 0);
        if (_keptColors.Count > MaxKeptColors)
        {
            LandAllKeptColors(KeptLanding.Limit);
        }
    }

    // Which of these textures the draw or dispatch about to be encoded could reach, one bit each: by the images of its stages,
    // by what its image tables and the heap hold of what some pass writes, and for a dispatch by whatever it declares.
    private ulong BindingsReach(ReadOnlySpan<MetalStageBindings?> stages, ReadOnlySpan<nint> roots, bool declared)
    {
        var reached = 0ul;
        foreach (var stage in stages)
        {
            for (var index = 0; index < (stage?.ImageCount ?? 0); index++)
            {
                // The cache knows the texture behind a binding; asking Metal takes ten times as long, at every draw.
                Reach(index < stage!.Images.Length && _imageCache.TryGetImage(stage.Images[index], out var image)
                    ? image.Texture : RootTexture(stage.Textures[index]), roots);
            }
        }

        foreach (var table in _bindlessDeclarations)
        {
            foreach (var texture in table.Declared)
            {
                Reach(RootTexture(texture), roots);
            }
        }

        for (var index = 0; declared && index < _usedResourceCount; index++)
        {
            if (IsTexture(_usedResources[index]))
            {
                Reach(RootTexture(_usedResources[index]), roots);
            }
        }

        return reached;

        void Reach(nint root, ReadOnlySpan<nint> roots)
        {
            for (var index = 0; index < roots.Length; index++)
            {
                reached |= root != 0 && roots[index] == root ? 1ul << index : 0;
            }
        }
    }

    /// <summary>
    /// Whether the draw about to be recorded reads a texture that is owed its colour, or one the open pass went on from without
    /// landing it: it cannot be recorded into the open pass then.
    /// </summary>
    private bool DrawReadsKeptColor()
    {
        Span<nint> roots = stackalloc nint[MaxKeptColors + (2 * MaxColorAttachments)];
        var count = 0;
        foreach (ref readonly var kept in CollectionsMarshal.AsSpan(_keptColors))
        {
            roots[count++] = kept.Landed ? 0 : kept.Root;
        }

        for (var index = 0; _mixedStale >> index != 0; index++)
        {
            roots[count++] = (_mixedStale & (1u << index)) != 0 ? _passTextures[index] : 0;
        }

        return BindingsReach(_joinStages, roots[..count], declared: false) != 0;
    }

    // Which of the owed textures a draw or dispatch reaches: the bits LandKeptColors takes.
    private ulong KeptColorsReached(ReadOnlySpan<MetalStageBindings?> stages, bool declared)
    {
        Span<nint> roots = stackalloc nint[MaxKeptColors + MaxColorAttachments];
        var count = 0;
        foreach (ref readonly var kept in CollectionsMarshal.AsSpan(_keptColors))
        {
            roots[count++] = kept.Root;
        }

        return BindingsReach(stages, roots[..count], declared);
    }

    private ulong KeptColorsOf(nint root)
    {
        var owed = 0ul;
        for (var index = 0; index < _keptColors.Count; index++)
        {
            owed |= _keptColors[index].Root == root ? 1ul << index : 0;
        }

        return owed;
    }

    /// <summary>Before a pass begins, with no encoder open: what its first draw reads, and what it attaches as it is.</summary>
    private void LandKeptColorsForPass(in SharpEmu.Libs.Gpu.Rendering.RenderingState opening)
    {
        if (_keptColors.Count == 0)
        {
            return;
        }

        LandKeptColors(KeptColorsReached(_joinStages, declared: false), KeptLanding.Draw);
        for (var index = 0; index < opening.ColorAttachmentCount && opening.SubstitutedColorSamples == 0; index++)
        {
            LandKeptColors(KeptColorsOf(_attachmentTextures[index]), KeptLanding.Attachment);
        }
    }

    /// <summary>Before a dispatch is recorded. Outside a resource preparation its bindings are not known, and all land.</summary>
    private void LandKeptColorsForCompute()
    {
        if (_keptColors.Count != 0)
        {
            LandKeptColors(_preparation is null ? ulong.MaxValue : KeptColorsReached(_computeStage, declared: true), KeptLanding.Dispatch);
        }
    }

    // The compute stage committed last (CommitBindings, and a replayed dispatch).
    private readonly MetalStageBindings?[] _computeStage = new MetalStageBindings?[1];

    /// <summary>Whether a texture, or what it is a view of, is owed its colour.</summary>
    private bool OwedKeptColor(nint texture)
    {
        if (_keptColors.Count == 0 || texture == 0)
        {
            return false;
        }

        return KeptColorsOf(RootTexture(texture)) != 0;
    }

    private void LandKeptColorsOf(nint texture, KeptLanding reason)
    {
        if (_keptColors.Count != 0 && texture != 0)
        {
            LandKeptColors(KeptColorsOf(RootTexture(texture)), reason);
        }
    }

    private void LandAllKeptColors(KeptLanding reason) => LandKeptColors(ulong.MaxValue, reason);

    // Writes sample 0 of the chosen temporaries (a bit for each of _keptColors) into their real textures, those of one size in
    // one encoder.
    private void LandKeptColors(ulong chosen, KeptLanding reason)
    {
        List<KeptColor>? landing = null;
        for (var index = _keptColors.Count - 1; index >= 0; index--)
        {
            if ((chosen & (1ul << index)) == 0)
            {
                continue;
            }

            var kept = _keptColors[index];
            _keptColors.RemoveAt(index);
            if (kept.Landed)
            {
                CompareKeptColor(in kept);
                MetalNative.SendVoid(kept.View, SelRelease);
                continue;
            }

            (landing ??= []).Add(kept);
        }

        if (landing is null)
        {
            return;
        }

        if (!_renderEncoder.IsNull || !_computeEncoder.IsNull)
        {
            EndEncoders(PassEndCause.Transfer);
        }

        Interlocked.Add(ref _keptLandings[(int)reason], landing.Count);
        while (landing.Count != 0)
        {
            var (width, height) = (landing[0].Width, landing[0].Height);
            var together = landing.Where(kept => kept.Width == width && kept.Height == height).Take(MaxColorAttachments).ToArray();
            EncodeStoredMixedColor(EnsureCommandBuffer(), together, "mixed-sample colour landed");
            foreach (var kept in together)
            {
                landing.Remove(kept);
                MetalNative.SendVoid(kept.View, SelRelease);
            }
        }

        NoteRecordedWork();
    }

    private readonly Dictionary<(char Class, bool Array), nint> _keptCompare = [];
    private long _keptFaults;
    private int _keptFaultsLogged;

    /// <summary>Texels that differed between a temporary and its real texture (verify), since the last call; the GPU has to be idle.</summary>
    internal long TakeKeptColorFaults() => Interlocked.Exchange(ref _keptFaults, 0);

    // verify: counts the texels whose sample 0 is not what the real texture holds. A NaN is every NaN.
    private unsafe void CompareKeptColor(in KeptColor kept)
    {
        if (!_renderEncoder.IsNull || !_computeEncoder.IsNull)
        {
            EndEncoders(PassEndCause.Transfer);
        }

        var array = (ulong)MetalV2Native.SendValue(kept.View, SelTextureType) == Mtl.TextureType2DArray;
        var counter = _guestMemory.CreateReportBuffer(sizeof(uint), "SharpEmu mixed-sample compare", out var contents, out _);
        *(uint*)contents = 0;
        var encoder = RetainEncoder(EnsureCommandBuffer().ComputeEncoder());
        WaitForPreviousEncoder(encoder, render: false);
        encoder.SetComputePipelineState(KeptComparePipeline(MixedColorClass(kept.Format), array));
        encoder.SetTexture(MetalStage.Compute, kept.View, 0);
        encoder.SetTexture(MetalStage.Compute, kept.Temporary, 1);
        encoder.SetBuffer(MetalStage.Compute, counter, 0, 0);
        var place = stackalloc uint[3] { kept.Level, kept.Slice, (uint)MixedChannels(kept.Format) };
        encoder.SetBytes(MetalStage.Compute, (nint)place, 3 * sizeof(uint), 1);
        encoder.DispatchThreads(
            new MtlSize { Width = kept.Width, Height = kept.Height, Depth = 1 }, new MtlSize { Width = 8, Height = 8, Depth = 1 });
        EndAndReleaseEncoder(encoder, render: false);
        var (width, height, format) = (kept.Width, kept.Height, kept.Format);
        _completions.Enqueue(_submissionSerial, () =>
        {
            var differs = *(uint*)contents;
            MetalNative.SendVoid(counter, SelRelease);
            if (differs != 0)
            {
                Interlocked.Add(ref _keptFaults, differs);
                if (Interlocked.Increment(ref _keptFaultsLogged) <= 32)
                {
                    ErrorLines.WriteLine($"[METAL-V2][ERROR] A mixed-sample target was written while its temporary was the current copy: " +
                        $"{differs} texels differ, {width}x{height} format={format}.");
                }
            }
        });
    }

    private nint KeptComparePipeline(char numericClass, bool array)
    {
        if (_keptCompare.TryGetValue((numericClass, array), out var existing))
        {
            return existing;
        }

        var texel = numericClass switch { 'u' => "uint", 'i' => "int", _ => "float" };
        var library = MixedTileLibrary($$"""
            #include <metal_stdlib>
            using namespace metal;

            static bool equal(float a, float b)
            {
                const uint x = as_type<uint>(a), y = as_type<uint>(b);
                return x == y || ((x & 0x7FFFFFFFu) > 0x7F800000u && (y & 0x7FFFFFFFu) > 0x7F800000u);
            }

            kernel void sharpemu_kept_compare({{(array ? "texture2d_array" : "texture2d")}}<{{texel}}> real [[texture(0)]],
                texture2d_ms<{{texel}}> kept [[texture(1)]], device atomic_uint& differs [[buffer(0)]],
                constant uint* place [[buffer(1)]], uint2 at [[thread_position_in_grid]])
            {
                const {{texel}}4 a = real.read(at, {{(array ? "place[1], " : "")}}place[0]), b = kept.read(at, 0);
                bool same = true;
                for (uint channel = 0; channel < place[2]; channel++)
                {
                    same &= {{(texel == "float" ? "equal(a[channel], b[channel])" : "a[channel] == b[channel]")}};
                }

                if (!same)
                {
                    atomic_fetch_add_explicit(&differs, 1u, memory_order_relaxed);
                }
            }
            """);
        var function = MetalNative.Send(library, MetalNative.Selector("newFunctionWithName:"), MetalNative.NsString("sharpemu_kept_compare"));
        nint error = 0;
        var pipeline = MetalCompilerService.Send(
            _device, MetalNative.Selector("newComputePipelineStateWithFunction:error:"), function, ref error);
        MetalNative.SendVoid(function, SelRelease);
        MetalNative.SendVoid(library, SelRelease);
        if (pipeline == 0)
        {
            throw Fatal($"The compare of kept mixed-sample colour did not build: {MetalNative.DescribeError(error)}.");
        }

        _keptCompare[(numericClass, array)] = pipeline;
        return pipeline;
    }

    // Shutdown.
    private void ForgetKeptColors()
    {
        while (_keptColors.Count != 0)
        {
            DropKeptColor(_keptColors.Count - 1);
        }
    }
}
