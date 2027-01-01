// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Gpu.Abstractions;
using SharpEmu.Libs.Gpu.Buffers;
using SharpEmu.Libs.Gpu.Images;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Gpu.Scheduling;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Metal;
using SharpEmu.ShaderCompiler.Resources;
using MslImageResourceClass = SharpEmu.ShaderCompiler.Resources.ImageResourceClass;

namespace SharpEmu.Gpu.Metal.V2;

// One Tier 2 argument buffer per stage, filled field by field in the layout's
// order: window pointers for buffers, gpuResourceIDs for textures and samplers.
// The argument buffer binds at index 0 and the shared push block at index 1.
internal sealed partial class MetalRenderHost
{
    private const int StageVertex = 0;
    private const int StageFragment = 1;
    private const int StageCompute = 2;
    private const int StageCount = 3;

    private static readonly nint SelGpuResourceId = MetalNative.Selector("gpuResourceID");
    private static readonly nint SelGpuAddress = MetalNative.Selector("gpuAddress");
    private static readonly nint SelNewSamplerState = MetalNative.Selector("newSamplerStateWithDescriptor:");

    // The host descriptors of one stage, reused across draws so a draw allocates nothing.
    internal sealed class MetalStageBindings : IPreparedBindings
    {
        public ShaderStageResources StageResources;
        public ShaderProgramInfo Program = null!;
        public ProgramPlan Plan = null!;
        public nint[] Textures = [];
        public uint[] TextureLevels = [];
        public ulong[] TextureIds = [];

        // A dynamic-mip storage image's views of its levels past the first, [mip - 1]:
        // image_store_mip and image_load_mip name the level, each a view of its own.
        public nint[]?[] MipTextures = [];
        public ulong[]?[] MipTextureIds = [];
        public nint[] Samplers = [];
        public ulong[] SamplerIds = [];
        public byte[] SamplerViewClasses = [];
        public ResourceSlotIdentifier[] Images = [];
        public ImageRequest[] Requests = [];
        public bool[] IsStorage = [];

        // Per image: the memo entry a sampled binding was found in while its stamp held, or null;
        // and for one resolved in full, whether it may be memoised, its key, and the owner-list
        // counts over the request read before its lookup.
        public TextureMemoEntry?[] MemoHits = [];
        public bool[] MemoWanted = [];
        public TextureMemoKey[] MemoKeys = [];
        public long[] MemoPages = [];
        public MetalGuestRange[] Buffers = [];
        public uint[] BufferLengths = [];
        public uint[] ShaderData = [];
        // A linked program's call record table and the memory its callees read through the records (MetalRenderHost.ShaderCalls.cs).
        public uint[] CallRecordWords = [];
        public DeviceAddressRange[] CallRecordRanges = [];
        public ulong[] BindlessTableAddresses = [];
        // The stage's heap views as shader data (MetalRenderHost.BindlessHeap.cs), found before its images.
        public uint[] HeapViews = [];
        public int ImageCount;
        public int SamplerCount;
        public int BufferCount;
        public bool Committed;

        // The images a host-decoded movie frame replaces in this stage, or -1.
        public int MovieLuma = -1;
        public int MovieChroma = -1;

        // The guest ranges the device-address program was ordered against the held label copies
        // over at bind time (an unplanned handle is the whole space), and the held copies that
        // ordering covered: DeviceRangesHeld of the copies held in epoch DeviceRangesEpoch. Not
        // ordered until BindDeviceAddressRanges has run for this binding (MetalRenderHost.DepthOnlyJoin.cs).
        public (ulong Base, ulong Size)[] DeviceRanges = [];
        public int DeviceRangeCount;
        public bool DeviceRangesOrdered;
        public uint DeviceRangesEpoch;
        public int DeviceRangesHeld;

        public ShaderStageResources Stage => StageResources;

        // The request of an image: a texture memo hit's own (TryTextureMemo copies none into Requests), else the one
        // resolved into Requests.
        public ref readonly ImageRequest RequestAt(int index) => ref MemoHits[index] is { } hit ? ref hit.Request : ref Requests[index];

        public void EnsureCapacity(int images, int samplers, int buffers, int shaderDwords)
        {
            if (Textures.Length < images)
            {
                Textures = new nint[images];
                TextureIds = new ulong[images];
                MipTextures = new nint[]?[images];
                MipTextureIds = new ulong[]?[images];
                TextureLevels = new uint[images];
                Images = new ResourceSlotIdentifier[images];
                Requests = new ImageRequest[images];
                IsStorage = new bool[images];
                MemoHits = new TextureMemoEntry?[images];
                MemoWanted = new bool[images];
                MemoKeys = new TextureMemoKey[images];
                MemoPages = new long[images];
            }

            if (Samplers.Length < samplers)
            {
                Samplers = new nint[samplers];
                SamplerIds = new ulong[samplers];
                SamplerViewClasses = new byte[samplers];
            }

            if (Buffers.Length < buffers)
            {
                Buffers = new MetalGuestRange[buffers];
                BufferLengths = new uint[buffers];
            }

            if (ShaderData.Length < shaderDwords)
            {
                ShaderData = new uint[shaderDwords];
            }

            ImageCount = images;
            SamplerCount = samplers;
            BufferCount = buffers;
        }
    }

    private sealed class MetalResourcePreparation(MetalRenderHost owner) : IResourcePreparation
    {
        public void Dispose() => owner.EndPreparation();
    }

    private readonly MetalStageBindings[] _stageBindings =
        [new MetalStageBindings(), new MetalStageBindings(), new MetalStageBindings()];

    // The argument layout of one binding layout, with the per-field resource indices that
    // a draw would otherwise look up by scanning the descriptors.
    internal sealed class ArgumentPlan(Gen5MslArgumentLayout layout, int[]?[] fieldResources, int[]?[] fieldMips)
    {
        public readonly Gen5MslArgumentLayout Layout = layout;

        // The layout's fields as an array: the per-draw fill walks them without interface calls.
        public readonly MslArgumentField[] Fields = [.. layout.Fields];
        public readonly int[]?[] FieldResources = fieldResources;

        // Per texture element, the mip it binds of its image: a dynamic-mip storage image
        // repeats its resource index once per level, in level order.
        public readonly int[]?[] FieldMips = fieldMips;
    }

    /// <summary>
    /// The level each element of a texture field binds: the k-th consecutive repeat of a
    /// resource index is mip k of that image, every other element mip 0.
    /// </summary>
    private static int[] ElementMips(IReadOnlyList<uint> resources)
    {
        var mips = new int[resources.Count];
        for (var index = 1; index < mips.Length; index++)
        {
            mips[index] = resources[index] == resources[index - 1] ? mips[index - 1] + 1 : 0;
        }

        return mips;
    }

    private readonly Dictionary<BindingLayout, ArgumentPlan> _argumentLayouts = new();

    // The same plans by layout instance: a program keeps its layout, so a draw finds its plan by
    // reference instead of comparing the layout field by field (BindingLayout.Equals).
    private readonly Dictionary<BindingLayout, ArgumentPlan> _argumentPlansByInstance = new(ReferenceEqualityComparer.Instance);

    private readonly Dictionary<(uint, uint, uint, uint, bool), (nint Handle, ulong ResourceId)> _samplers = new();
    private readonly nint[] _stageArgumentBuffers = new nint[StageCount];
    private readonly ulong[] _stageArgumentOffsets = new ulong[StageCount];
    private readonly bool[] _stageArgumentValid = new bool[StageCount];

    // Which prepared stages run a device-address program, whose encoder names the windows
    // the address table spans (NameDeviceAddressWindows).
    private readonly bool[] _stageUsesDeviceAddresses = new bool[StageCount];

    // The address table the stage's argument buffer names, where it names one.
    private readonly ulong[] _stagePointerTables = new ulong[StageCount];
    private nint _pushBuffer;
    private ulong _pushOffset;
    private bool _hasPushData;
    private nint[] _usedResources = new nint[64];
    private nuint[] _usedResourceUsage = new nuint[64];
    private int _usedResourceCount;

    // An open-addressed index over _usedResources (entry = position + 1), valid where its stamp is
    // the current draw's: a draw finds a resource it already noted without walking the list.
    private int[] _usedResourceSlots = new int[128];
    private uint[] _usedResourceStamps = new uint[128];
    private uint _usedResourceEpoch = 1;
    private MetalResourcePreparation? _preparation;
    private MetalResourcePreparation? _preparationHandle;
    private int _preparedStageMask;

    // Commands recorded into one command buffer before the next draw or dispatch commits it.
    private const long MaximumRecordedCommands = 2048;

    public IResourcePreparation BeginPreparation()
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DrawPreparationBegin);
        if (_preparation is not null)
        {
            throw Fatal("A Metal resource preparation is already open.");
        }

        PreparationProbe?.Invoke();
        // Acquire the decoded frame before any stage selects its movie planes.
        PumpHostMovieFrame();

        // Keep each submission's command buffer bounded so completions and flips are
        // not stuck behind a frame's worth of recording, and so the rings and staging
        // a draw's uploads borrowed return before the next draw borrows more.
        if (_recordedCommands >= MaximumRecordedCommands)
        {
            FlushCommandBuffer(MetalFlushCause.Budget);
        }
        else
        {
            CommitIfTransientOverBudget();
            // Not inside a render pass: ending one stores and reloads every attachment,
            // and the pass reaches a boundary of its own soon enough.
            if (_renderEncoder.IsNull)
            {
                CommitCoalescedIfOverdue();
            }

            // Inside a render pass too, like the Budget commit above, when the bars say the split pays.
            CommitIfGpuDry();
        }

        // Room for the pass this draw may open: made once the draw has taken its resources, it can commit the submission they
        // were taken in (MetalRenderHost.PreparationCommits.cs), when that submission alone holds every counter batch.
        NativeOcclusionMakeRoom();
        _ = EnsureCommandBuffer();
        RenewReplacedWindowViews();
        OpenPreparation();
        // The attachment subresources are recorded as the draw acquires them, which
        // happens inside this preparation.
        _acquisitionSequence++;
        _attachmentCount = 0;
        _depthAttachmentLevel = 0;
        _depthAttachmentSlice = 0;
        return _preparation!;
    }

    // What every preparation starts from; a delta opens one over the bindings the encoder has (BeginDrawDelta).
    private void OpenPreparation()
    {
        // The handle holds only the host, and a draw disposes it before the next one begins:
        // one serves them all instead of a new object per draw.
        _preparation ??= SharpEmu.ShaderCompiler.WorkerScratch.Enabled
            ? _preparationHandle ??= new MetalResourcePreparation(this)
            : new MetalResourcePreparation(this);
        _preparationSerial = _submissionSerial;
        _preparedStageMask = 0;
        ResetUsedResources();
        _bindlessDeclarations.Clear();
        _heapPrepared = false;
        Array.Clear(_stageArgumentValid);
        Array.Clear(_stageUsesDeviceAddresses);
        _hasPushData = false;
    }

    private void EndPreparation()
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.DrawPreparationEnd);
        // A draw that acquired its attachments and then never began its pass leaves no
        // upload waiting past its own preparation.
        _imageCache.DrainDeferredRefreshes();
        // The draw or dispatch is recorded, so the stores it makes into staged copies
        // can be written back at the next encoder boundary.
        _stagedStorageCopies?.Arm();
        _preparation = null;
        _preparedStageMask = 0;
    }

    public void ResetBindings()
    {
        _imageCache.DrainDeferredRefreshes();
        DisarmPendingCopy();
        _pendingGraphicsPipeline = null;
        _requestedGraphicsPipeline = null;
        _pendingComputePipeline = null;
        _pendingComputeState = 0;
        NoteBufferWordStages(null, null);
        NoteBufferWordComputeStage(null, []);
        _vertexBufferCount = 0;
        _indexBuffer = 0;
        _acquisitionSequence++;
        _attachmentCount = 0;
        _depthAttachmentLevel = 0;
        _depthAttachmentSlice = 0;
    }

    private static int StageIndexOf(ShaderStageKind kind) => kind switch
    {
        ShaderStageKind.Vertex => StageVertex,
        ShaderStageKind.Pixel => StageFragment,
        ShaderStageKind.Compute => StageCompute,
        _ => throw GpuFatal.Fatal($"The shader stage kind is unknown: stage={kind}."),
    };

    private static ShaderProgramInfo RequireProgram(in ShaderStageResources stage)
    {
        var program = stage.Program ?? throw GpuFatal.Fatal("The stage has no program.");
        if (program.Resources is null || program.Bindings is null)
        {
            throw GpuFatal.Fatal(
                $"The stage program has no resource plan: stage={program.Stage} hash=0x{program.Hash:X16}.");
        }

        return program;
    }

    internal static ShaderImageShape ShapeOf(ImageResource image) => new(
        Volume: image.Dimension == ImageDimension.Dim3D,
        Arrayed: image.Cube || image.Dimension is ImageDimension.Dim1DArray or ImageDimension.Dim2DArray or
            ImageDimension.Dim2DMsaaArray,
        Cube: image.Cube,
        Storage: image.ResourceClass == MslImageResourceClass.Storage,
        DynamicMip: image.MipMode == ImageMipMode.DynamicStorage,
        NumericClass: image.NumericClass switch
        {
            ImageNumericClass.Uint or ImageNumericClass.Uint64 => TextureNumericClass.Uint,
            ImageNumericClass.Sint => TextureNumericClass.Sint,
            _ => TextureNumericClass.Float,
        },
        OneDimensional: image.Dimension is ImageDimension.Dim1D or ImageDimension.Dim1DArray,
        R128: image.R128,
        Multisampled: image.Dimension is ImageDimension.Dim2DMsaa or ImageDimension.Dim2DMsaaArray,
        DepthCompare: image.DepthCompare,
        Atomic: image.Atomic,
        Atomic64: image.Atomic64);

    // A sampled binding whose T# and shape were resolved before takes the image, request and view it
    // got then while the stamp the image cache gave it holds (MetalImageCache.TryStampTextureLocked),
    // instead of looking them up and acquiring them again. SHARPEMU_METAL_V2_TEXTURE_MEMO=0 turns it off.
    private static readonly bool TextureMemoEnabled =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TEXTURE_MEMO") != "0";

    private const int TextureMemoLimit = 16384;

    internal readonly record struct TextureMemoKey(
        uint W0, uint W1, uint W2, uint W3, uint W4, uint W5, uint W6, uint W7, ShaderImageShape Shape);

    internal sealed class TextureMemoEntry
    {
        public TextureMemoKey Key;
        public ResourceSlotIdentifier Image;
        public ImageRequest Request;
        public nint Texture;
        public ulong ResourceId;
        public MetalImageCache.TextureMemoStamp Stamp;

        // Where the owner index stood when the stamp was last confirmed (MetalImageCache.TextureStampMayHold).
        public long OwnersAt = -1;

        // Of the null texture table, not of the memo (MetalRenderHost.NullTextures.cs).
        public bool Null;

        // The request brings DCC metadata, which changes without the cache counting it: each use scans it first
        // (MetalImageCache.ScanMemoisedDcc), and no replay or recipe, which would not, may stand on the entry.
        public bool ScansDcc;
    }

    private readonly Dictionary<TextureMemoKey, TextureMemoEntry> _textureMemo = new(TextureMemoKeyComparer.Instance);

    // The T# words alone pick the bucket: the record struct's own hash also walks the shape's dozen fields, for
    // every sampled binding of every draw. Equality still compares the whole key.
    private sealed class TextureMemoKeyComparer : IEqualityComparer<TextureMemoKey>
    {
        public static readonly TextureMemoKeyComparer Instance = new();

        public bool Equals(TextureMemoKey x, TextureMemoKey y) => x.Equals(y);

        public int GetHashCode(TextureMemoKey key)
        {
            var hash = ((key.W0 | ((ulong)key.W1 << 32)) * 0x9E3779B97F4A7C15UL) ^
                ((key.W2 | ((ulong)key.W3 << 32)) * 0xC2B2AE3D27D4EB4FUL) ^
                ((key.W4 | ((ulong)key.W5 << 32)) * 0x165667B19E3779F9UL) ^
                ((key.W6 | ((ulong)key.W7 << 32)) * 0x27D4EB2F165667C5UL);
            return (int)(hash ^ (hash >> 29));
        }
    }
    private long _textureMemoHits, _textureMemoLate, _textureMemoMisses, _textureMemoStores;

    // The bindings no stamp was given for, by why (MetalImageCache.MemoRefusal): each is looked up in full every time.
    private readonly long[] _textureMemoRefused = new long[(int)MetalImageCache.MemoRefusal.Count];

    private string TakeTextureMemoRefusals()
    {
        var text = string.Join(",", _textureMemoRefused.Select((count, reason) => (count, reason)).Where(by => by.count != 0)
            .Select(by => $"{(MetalImageCache.MemoRefusal)by.reason}:{by.count}"));
        Array.Clear(_textureMemoRefused);
        return text;
    }

    internal string TakeTextureMemoCounters()
    {
        var text = $"hits={_textureMemoHits} late={_textureMemoLate} misses={_textureMemoMisses} stores={_textureMemoStores} entries={_textureMemo.Count} dcc_scans={_textureMemoDccScans} " +
            $"unstamped_by=[{TakeTextureMemoRefusals()}] {TakeNullTextureCounters()}";
        _textureMemoHits = _textureMemoLate = _textureMemoMisses = _textureMemoStores = _textureMemoDccScans = 0;
        return text;
    }

    // A sampled binding found in the memo with a stamp that still holds; otherwise notes the key for
    // the full resolution, which reads the owner-list counts over the request before its lookup.
    // `found` is the entry the key maps to, whether or not its stamp holds (the stage plan keeps it).
    private bool TryTextureMemo(MetalStageBindings prepared, in PlannedImage slot, uint[] words, int index, MetalBindingPacket? packet,
        out TextureMemoEntry? found)
    {
        prepared.MemoHits[index] = null;
        prepared.MemoWanted[index] = false;
        found = null;
        if (!TextureMemoApplies(slot.Resource, words))
        {
            return false;
        }

        var key = packet is not null && packet.HasMemoKey(index)
            ? packet.MemoKey(index)
            : new TextureMemoKey(words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], slot.Shape);
        found = _textureMemo.TryGetValue(key, out var entry) ? entry : null;
        return TextureMemoAnswer(prepared, found, in key, index);
    }

    private static bool TextureMemoApplies(ImageResource image, uint[] words) =>
        TextureMemoEnabled && image.ResourceClass != MslImageResourceClass.Storage && words.Length >= 8;

    // A hit when the key's entry is there and its stamp may hold; otherwise notes the key for the full resolution.
    private bool TextureMemoAnswer(MetalStageBindings prepared, TextureMemoEntry? entry, in TextureMemoKey key, int index)
    {
        if (entry is not null && _imageCache.TextureStampMayHold(in entry.Stamp, entry.OwnersAt) &&
            (!entry.ScansDcc || MemoisedDccHolds(entry)))
        {
            // The request stays the entry's (MetalStageBindings.RequestAt): a copy is a quarter-kilobyte of
            // reference-holding struct per sampled binding per draw.
            prepared.Images[index] = entry.Image;
            prepared.IsStorage[index] = false;
            prepared.Textures[index] = 0;
            prepared.MemoHits[index] = entry;
            return true;
        }

        _textureMemoMisses++;
        prepared.MemoWanted[index] = true;
        prepared.MemoKeys[index] = key;
        return false;
    }

    private long _textureMemoDccScans;

    internal long TextureMemoDccScans => _textureMemoDccScans;

    // The lookup's scan of a DCC binding's metadata, and whether the stamp still holds after it.
    private bool MemoisedDccHolds(TextureMemoEntry entry)
    {
        if (LiveSwitches.DccTextureMemo.Value == 0)
        {
            return false;
        }

        _textureMemoDccScans++;
        return _imageCache.ScanMemoisedDcc(entry.Image, in entry.Request, in entry.Stamp) &&
            _imageCache.TextureStampMayHold(in entry.Stamp, entry.OwnersAt);
    }

    // Drops every entry; the stage plans made before it keep none of theirs (_textureMemoGeneration).
    internal void ClearTextureMemo()
    {
        _textureMemo.Clear();
        _textureMemoGeneration++;
    }

    private void RememberTexture(MetalStageBindings stage, int index, ResourceSlotIdentifier identifier, in ImageRequest request,
        in MetalImageCache.TextureMemoStamp stamp)
    {
        var scansDcc = request.Description.Metadata.Kind == MetadataKind.Dcc;
        if (!scansDcc)
        {
            NoteReplayStamped(stage, index);
        }

        var key = stage.MemoKeys[index];
        if (!_textureMemo.TryGetValue(key, out var entry))
        {
            if (_textureMemo.Count >= TextureMemoLimit)
            {
                ClearTextureMemo();
            }

            entry = new TextureMemoEntry { Key = key };
            _textureMemo[key] = entry;
        }

        entry.Image = identifier;
        entry.Request = request;
        entry.Texture = stage.Textures[index];
        entry.ResourceId = stage.TextureIds[index];
        entry.Stamp = stamp;
        entry.OwnersAt = -1;
        entry.ScansDcc = scansDcc;
        _textureMemoStores++;
    }

    public IPreparedBindings PrepareBindings(in ShaderStageResources stage)
    {
        var program = RequireProgram(stage);
        var resources = program.Resources!;
        var layout = program.Bindings!;
        var snapshot = stage.Resources;
        var info = resources.Info;
        if (snapshot.Images.Length != info.Images.Count || snapshot.Samplers.Length != info.Samplers.Count ||
            snapshot.Buffers.Length != info.Buffers.Count)
        {
            throw Fatal(
                $"The resource snapshot does not match the program: hash=0x{program.Hash:X16} " +
                $"images={snapshot.Images.Length}/{info.Images.Count} samplers={snapshot.Samplers.Length}/{info.Samplers.Count} " +
                $"buffers={snapshot.Buffers.Length}/{info.Buffers.Count}.");
        }

        var programPlan = PlanOf(program);
        var stageIndex = StageIndexOf(program.Stage);
        // What the resolving thread decoded of this stage already (MetalBindingPacket), when it stands for it.
        var packet = TakeBindingPacket(in stage, program, stageIndex == StageCompute);
        var prepared = _stageBindings[stageIndex];
        _drawStages[stageIndex] = prepared;
        prepared.StageResources = stage;
        prepared.Program = program;
        prepared.Plan = programPlan;
        prepared.Committed = false;
        BeginDeviceRangeOrdering(prepared);
        var shaderDwords = programPlan.ShaderDwords;
        prepared.EnsureCapacity(info.Images.Count, info.Samplers.Count, info.Buffers.Count, shaderDwords);
        _preparedStageMask |= 1 << stageIndex;
        _stagePrepares[stageIndex]++;
        var movie = FindHostMovieBindings(info, snapshot);
        if (MovieTrace is { } movieTrace && info.Images.Count != 0)
        {
            TraceMoviePlanes(movieTrace, program.Hash, info, snapshot);
        }

        prepared.MovieLuma = movie.Luma;
        prepared.MovieChroma = movie.Chroma;
        // The stage binding plan for these arrays (MetalRenderHost.StagePlan.cs), or whether to keep this one's answers.
        var plan = FindStagePlan(stageIndex, program, info, snapshot, movie, out var storePlan);
        // Where the stage's heap views have their elements, found before the stage's own images, as Vulkan does.
        if (layout.UsesBindlessHeap)
        {
            PrepareHeapViews(prepared, layout, snapshot);
        }

        if (storePlan && _stagePlanEntries.Length < info.Images.Count)
        {
            _stagePlanEntries = new TextureMemoEntry?[info.Images.Count];
        }

        var nullTextures = LiveSwitches.NullTextures.Value;
        var slots = programPlan.Images;
        var images = snapshot.Images;
        for (var index = 0; index < slots.Length; index++)
        {
            ref readonly var slot = ref slots[index];
            // The half of a run-time compare pair the shader does not sample for this T# binds null (DepthCompare.cs).
            var words = slot.ComparePair ? BoundImageWords(slot.Resource, images[index]) : images[index];
            if (index == movie.Luma || index == movie.Chroma)
            {
                prepared.MemoHits[index] = null;
                PrepareHostMovieBinding(prepared, slot.Resource, words, index);
                continue;
            }

            if (nullTextures != 0 && TryNullTexture(prepared, in slot, words, index, nullTextures))
            {
                if (storePlan)
                {
                    _stagePlanEntries[index] = null;
                }

                continue;
            }

            if (plan?.Entries[index] is { } planned)
            {
                if (StagePlanVerify)
                {
                    VerifyPlannedImage(prepared, slot.Resource, words, index, planned);
                }

                prepared.MemoHits[index] = null;
                prepared.MemoWanted[index] = false;
                if (TextureMemoAnswer(prepared, planned, in planned.Key, index))
                {
                    continue;
                }

                _stagePlanStaleImages++;
            }
            else
            {
                var hit = TryTextureMemo(prepared, in slot, words, index, packet, out var found);
                if (storePlan)
                {
                    _stagePlanEntries[index] = found;
                }
                else if (plan is not null && TextureMemoApplies(slot.Resource, words))
                {
                    // A memoisable key that had no entry when the plan was made: the plan takes the one found now.
                    _stagePlanImageLookups++;
                    plan.Entries[index] = found;
                }

                if (hit)
                {
                    continue;
                }
            }

            ResolveImageBinding(prepared, slot.Resource, words, index, packet);
        }

        // All image requests, including movie replacements and texture memo hits, are current.
        // Classify their sampler pairings once rather than scanning every pair for every sampler.
        MetalSamplerViewClasses.Resolve(info.SampledPairs, prepared,
            prepared.SamplerViewClasses.AsSpan(0, info.Samplers.Count));
        for (var index = 0; index < info.Samplers.Count; index++)
        {
            var integer = prepared.SamplerViewClasses[index] == MetalSamplerViewClasses.AllInteger;
            if (plan is not null && plan.SamplerInteger[index] == integer)
            {
                if (StagePlanVerify)
                {
                    VerifyPlannedSampler(prepared, info.Samplers[index], snapshot.Samplers[index], index, integer,
                        plan.SamplerHandles[index], plan.SamplerIds[index]);
                }

                prepared.Samplers[index] = plan.SamplerHandles[index];
                prepared.SamplerIds[index] = plan.SamplerIds[index];
                continue;
            }

            prepared.Samplers[index] = ResolveSampler(
                prepared, info.Samplers[index], snapshot.Samplers[index], index, integer, out prepared.SamplerIds[index], packet);
            if (plan is not null)
            {
                // The class moved with this draw's image requests: the plan takes the sampler for the new one.
                _stagePlanSamplerClass++;
                plan.SamplerInteger[index] = integer;
                plan.SamplerHandles[index] = prepared.Samplers[index];
                plan.SamplerIds[index] = prepared.SamplerIds[index];
            }
        }

        if (storePlan)
        {
            StoreStagePlan(stageIndex, program, info, snapshot, prepared);
        }

        var shaderData = prepared.ShaderData;
        if (packet is { HasShaderData: true })
        {
            Array.Copy(packet.ShaderData, shaderData, packet.ShaderDataCount);
        }
        else
        {
            Array.Clear(shaderData, 0, shaderDwords);
            if (!WriteStageShaderData(shaderData, program, layout, info, snapshot, stage.ShaderBase))
            {
                throw UserRegisterOutsideUserData(program, layout, snapshot);
            }
        }

        if (layout.HeapViewCount != 0)
        {
            prepared.HeapViews.AsSpan(0, checked((int)(layout.HeapViewCount * HeapView.DwordCount)))
                .CopyTo(shaderData.AsSpan((int)layout.HeapViewsDword));
        }

        stage.WriteDispatchThreadLimits(shaderData.AsSpan(0, shaderDwords));
        stage.WriteCallData(shaderData.AsSpan(0, shaderDwords));
        stage.WriteObjectId(shaderData.AsSpan(0, shaderDwords));
        stage.WriteQuadCoverage(shaderData.AsSpan(0, shaderDwords));
        PrepareCallRecords(prepared, program, stage);
        if (packet is not null)
        {
            RecyclePacket(packet);
        }

        return prepared;
    }

    // The stage's shader-data words from its program, snapshot and shader base, before the dispatch thread limits and
    // call data (ShaderStageResources.WriteDispatchThreadLimits, WriteCallData); shaderData starts cleared. False, with
    // the words partly written, when a user register lies outside the snapshot's user data. Pure: the resolving thread
    // runs it for a binding packet (MetalBindingPacket).
    internal static bool WriteStageShaderData(uint[] shaderData, ShaderProgramInfo program, BindingLayout layout, ShaderResourceInfo info,
        ResourceSnapshot snapshot, ulong shaderBase)
    {
        for (var index = 0; index < layout.UserDataRegisters.Count; index++)
        {
            var register = layout.UserDataRegisters[index];
            var userIndex = (int)(register - program.UserDataBase);
            if (register < program.UserDataBase || userIndex >= snapshot.UserData.Length)
            {
                return false;
            }

            shaderData[index] = snapshot.UserData[userIndex];
        }

        if (layout.UsesShaderBase)
        {
            shaderData[layout.ShaderBaseDword] = (uint)shaderBase;
            shaderData[layout.ShaderBaseDword + 1] = (uint)(shaderBase >> 32);
        }

        if (layout.BufferWordCount != 0)
        {
            // Portable buffers: the stride and word 3 of each V#, which the program reads
            // instead of a specialization (PortableBufferWord).
            var count = Math.Min(snapshot.Buffers.Length, (int)layout.MemoryOffsetCount);
            for (var index = 0; index < count; index++)
            {
                var (stride, word3) = PortableBufferWord.Pack(snapshot.Buffers[index]);
                var at = (int)layout.FirstBufferWordDword() + index * PortableBufferWord.DwordCount;
                shaderData[at] = stride;
                shaderData[at + 1] = word3;
            }
        }

        // Without portable buffers: word 3 of each buffer a compute program decodes at run time.
        layout.WriteBufferFormats(shaderData, info.Buffers, snapshot.Buffers);

        if (layout.MipStatisticsCount != 0)
        {
            // A materialization hit keeps the T# words its entry was built with and carries this draw's enable bit and
            // counter id in MipStatistics, so the words alone name the counter of an older report window.
            MipStatistics.WriteImageFields(shaderData, layout, info, snapshot.Images,
                CurrentLodCounterIds ? snapshot.MipStatistics : null);
        }

        // Each written image's store channel map, from its bound T# (RuntimeImageSwizzle).
        RuntimeImageSwizzle.WriteStoreMaps(shaderData, layout, info.Images, snapshot.Images);
        WriteStoreComponentWidths(shaderData, layout, info, snapshot.Images);
        // The LOD bias of each bound S# (RuntimeSamplerBias), refused as the compare words are when the draw binds fewer.
        if (!RuntimeSamplerBias.TryWrite(shaderData, layout, snapshot.Samplers))
        {
            return false;
        }

        // The compare function of each bound S# and the view each compare pair samples (MetalRenderHost.DepthCompare.cs).
        return WriteRuntimeDepthCompare(shaderData, layout, info, snapshot);
    }

    // A signed integer image a program only writes is stored through its unsigned view (upstream 99f9fe930). The MSL store
    // clamps each component to the signed range itself, from the width code its bound T# gives (Gen5MslTranslator
    // StoreComponentWidthCode): in bits 13-14 of the image's store channel map when it has one, in its width slot
    // (ImageStoreWidth) otherwise.
    internal static void WriteStoreComponentWidths(uint[] shaderData, BindingLayout layout, ShaderResourceInfo info,
        IReadOnlyList<uint[]> descriptors) =>
        SharpEmu.ShaderCompiler.Metal.Gen5MslTranslator.WriteStoreWidths(shaderData, layout, info.Images,
            info.UsesRuntimeImageSwizzles, descriptors);

    private Exception UserRegisterOutsideUserData(ShaderProgramInfo program, BindingLayout layout, ResourceSnapshot snapshot)
    {
        foreach (var register in layout.UserDataRegisters)
        {
            if (register < program.UserDataBase || (int)(register - program.UserDataBase) >= snapshot.UserData.Length)
            {
                return Fatal(
                    $"A user register is outside the draw's user data: register={register} base={program.UserDataBase} " +
                    $"count={snapshot.UserData.Length} hash=0x{program.Hash:X16}.");
            }
        }

        if (layout.SamplerBiasCount > (uint)snapshot.Samplers.Length)
        {
            return Fatal($"The sampler LOD biases name more samplers than the draw binds: hash=0x{program.Hash:X16} " +
                $"sampler_biases={layout.SamplerBiasCount}/{snapshot.Samplers.Length}.");
        }

        if (RuntimeDepthCompareMismatch(layout, program.Resources!.Info, snapshot) is { } compare)
        {
            return Fatal($"The run-time depth compare words name more resources than the draw binds: hash=0x{program.Hash:X16} {compare}.");
        }

        return Fatal($"The shader data could not be written: hash=0x{program.Hash:X16}.");
    }

    // Direct T#s that described no texture and were bound as null (ResolveDirectTexture): read by tests and the
    // [METAL-V2][WARN] line of each one.
    internal long DirectTextureNullBindings;

    // Storage V#s that started in unmapped memory and were bound as null (BindUnmappedBufferAsNull), read by tests.
    internal long UnmappedBufferNullBindings;

    // One warning per distinct shader, image slot and descriptor (upstream's ReportSkippedTexture), up to a total cap:
    // garbage T#s that vary per frame would otherwise grow the set for the whole session. Past the cap the bindings are
    // still counted (DirectTextureNullBindings) and one line says the warnings stopped.
    internal const int SkippedTextureWarningCap = 4096;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, int Image, string Words), byte>
        _skippedTextureWarnings = new();

    // Whether a key is new and under the cap (then it is kept). Static for tests, with their own set.
    internal static bool TakeBoundedWarning<TKey>(
        System.Collections.Concurrent.ConcurrentDictionary<TKey, byte> seen, TKey key, int cap) where TKey : notnull
    {
        if (seen.ContainsKey(key))
        {
            return false;
        }

        if (seen.Count >= cap)
        {
            MetalV2Diagnostics.WarnOnce(
                $"bounded-warnings:{typeof(TKey).Name}:{cap}",
                $"More than {cap} distinct null direct texture descriptors: further ones are counted, not printed.");
            return false;
        }

        return seen.TryAdd(key, 0);
    }

    // A direct binding is held to the rule the bindless heap applies (RejectInvalidDescriptors): the console reads a T#
    // only when an image instruction runs, and games leave words that describe no texture in slots their shaders skip.
    // Such a descriptor binds as null, counted and warned once per shader, slot and words; a shader that did sample it
    // would fault on the console too. The port of upstream's VulkanVideoPresenter.ResolveDirectTexture (ad3cecef7).
    private TextureRequestResolution ResolveDirectTexture(uint[] words, in ShaderImageShape shape, ulong hash, int index)
    {
        try
        {
            using (ImageRequestBuilders.RejectInvalidDescriptors())
            {
                var resolution = ImageRequestBuilders.Texture(words, shape);
                resolution.Request.Description.Validate();
                return resolution;
            }
        }
        catch (TextureDescriptorRejectedException rejection)
        {
            Interlocked.Increment(ref DirectTextureNullBindings);
            if (SharpEmu.HLE.BranchPathCounters.Enabled)
            {
                SharpEmu.HLE.BranchPathCounters.Add(SharpEmu.HLE.BranchPathCounters.Path.NullDirectTextureSkips);
            }

            var text = string.Join(",", words.Select(static word => word.ToString("X8")));
            if (TakeBoundedWarning(_skippedTextureWarnings, (hash, index, text), SkippedTextureWarningCap))
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] Texture descriptor that describes no texture binds as null: hash=0x{hash:X16} " +
                    $"image={index} words={text} reason={rejection.Message}");
            }

            return ImageRequestBuilders.Texture(new uint[8], shape);
        }
    }

    // Finds the cache image of one shader image descriptor; the view follows in BindResources.
    private void ResolveImageBinding(MetalStageBindings prepared, ImageResource image, uint[] words, int index, MetalBindingPacket? packet = null)
    {
        if (words.Length < 4)
        {
            throw Fatal(
                $"An image descriptor is too short: image={index} words={words.Length} hash=0x{prepared.Program.Hash:X16}.");
        }

        words = BoundImageWords(image, words);
        var storage = image.ResourceClass == MslImageResourceClass.Storage;
        var resolution = packet is not null && packet.HasResolution(index)
            ? packet.Resolution(index)
            : ResolveDirectTexture(words, ShapeOf(image), prepared.Program.Hash, index);
        var request = resolution.Request;
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteImage(request.Description.Data.Address, (ulong)request.Description.Data.Size, image.Written);
        }

        if (prepared.MemoWanted[index])
        {
            prepared.MemoPages[index] = _imageCache.RequestPageVersions(in request);
        }

        if (storage && MetalImageCache.TraceStencilTwins && request.Description.PixelFormat == GpuFormat.R8Uint &&
            request.Description.Samples > 1)
        {
            _imageCache.TraceStencilTwin(in request, storage: true);
        }

        if (!storage && _imageCache.TryFindStencilTwin(
                in request, compute: prepared.Program.Stage == ShaderStageKind.Compute, out var stencilTwin))
        {
            // A depth image's stencil read as 8-bit integers: its own stencil view (MetalImageCache.StencilTwin.cs).
            prepared.Images[index] = stencilTwin;
            prepared.Requests[index] = request;
            prepared.IsStorage[index] = false;
            prepared.Textures[index] = 0;
            return;
        }

        var imageIdentifier = _imageCache.FindImage(ref request, resolution.ExactFormat);
        resolution = resolution with { Request = request };
        var found = _imageCache.GetImage(imageIdentifier);
        imageIdentifier = ImageRequestBuilders.ValidateTextureOwner(
            found.Description, ResourceSlotIdentifier.Invalid, imageIdentifier, resolution);
        prepared.Images[index] = imageIdentifier;
        prepared.Requests[index] = request;
        prepared.IsStorage[index] = storage;
        prepared.Textures[index] = 0;
        TraceImageBinding(prepared, index, words, in request);
    }

    // SHARPEMU_TRACE_IMAGE_BINDINGS=<hash>[,...]: what each image of those programs resolves to, once per
    // image and address, for checking the texture a culling or lighting pass actually samples.
    private static readonly HashSet<ulong> _traceImageBindingHashes = ParseDumpBufferHashesFrom("SHARPEMU_TRACE_IMAGE_BINDINGS");
    private readonly HashSet<(ulong, int, ulong)> _tracedImageBindings = new();
    // SHARPEMU_TRACE_IMAGE_BINDINGS_MAX=<n>: lines before the trace stops (default 256), for tracing a whole corpus.
    private static readonly int _traceImageBindingsMax =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_IMAGE_BINDINGS_MAX"), out var max) && max > 0 ? max : 256;

    private void TraceImageBinding(MetalStageBindings prepared, int index, uint[] words, in ImageRequest request)
    {
        if (_traceImageBindingHashes.Count == 0 || !_traceImageBindingHashes.Contains(prepared.Program.Hash) ||
            _tracedImageBindings.Count >= _traceImageBindingsMax || !_tracedImageBindings.Add((prepared.Program.Hash, index, request.Description.Data.Address)))
        {
            return;
        }

        Console.Error.WriteLine(
            $"[METAL-V2][IMAGE-BINDING] flip={_flips} hash=0x{prepared.Program.Hash:X16} image={index} " +
            $"words=[{string.Join(',', words.Select(word => $"{word:X8}"))}] at=0x{request.Description.Data.Address:X} size=0x{request.Description.Data.Size:X} " +
            $"format={request.Description.PixelFormat}/{request.Description.GuestFormat} extent={request.Description.Extent.Width}x{request.Description.Extent.Height} " +
            $"tile={request.Description.TileMode} resources={request.Description.Resources} view={request.View} role={request.Role}");
    }

    private nint ResolveSampler(
        MetalStageBindings prepared,
        SamplerResource sampler,
        uint[] words,
        int index,
        bool integerViews,
        out ulong resourceId,
        MetalBindingPacket? packet = null)
    {
        if (words.Length < 4)
        {
            throw Fatal(
                $"A sampler descriptor is too short: sampler={index} words={words.Length} hash=0x{prepared.Program.Hash:X16}.");
        }

        // The program reduces a min/max S# only when it was specialized for it (SamplerSpecialization.Reduction).
        NoteSamplerReduction(new SamplerDescriptorWords(words), integerViews, sampler.Reduction);
        if (packet is not null && packet.HasSampler(index))
        {
            return GetSampler(in packet.Sampler(index), integerViews, out resourceId);
        }

        var descriptor = NativeSamplerWords(sampler, words);
        return GetSampler(in descriptor, integerViews, out resourceId);
    }

    // The S# the host samples with: depth compare off unless the program compares, point filtering when it is forced.
    internal static SamplerDescriptorWords NativeSamplerWords(SamplerResource sampler, uint[] words)
    {
        Span<uint> native = stackalloc uint[4] { words[0], words[1], words[2], words[3] };
        if (!sampler.DepthCompare)
        {
            native[0] &= ~(0x7u << 12);
        }

        if (sampler.ForcePointFiltering)
        {
            var mipmapped = ((native[2] >> 26) & 0x3u) != 0;
            native[2] &= ~(0xFFu << 20);
            native[2] |= 1u << 24;
            if (mipmapped)
            {
                native[2] |= 1u << 26;
            }
        }

        return new SamplerDescriptorWords(native);
    }

    // The binding layout gives a dynamic-mip storage image one element per level of its
    // descriptor (BASE_LEVEL..LAST_LEVEL), and the shader picks the element from the mip
    // operand. The first element is the base view; each later one needs the view of its
    // own level, or a downsampler that writes a level and the next through one T# writes
    // both into the base and leaves the next level stale.
    private static int _storageMipsPastChain;
    // Diagnostic for a storage buffer whose base reads as garbage: with every GPU submission done, the first 0x80 bytes
    // behind each user-data pointer pair, so a table read too early tells itself from one that never held the base.
    private void DumpUserDataTableAfterGpu(ResourceSnapshot snapshot)
    {
        try
        {
            FlushAndWaitForGpu();
            var userData = snapshot.UserData;
            for (var word = 0; word + 1 < userData.Length && word < 16; word += 2)
            {
                var pointer = userData[word] | ((ulong)userData[word + 1] << 32);
                if (pointer < 0x1_0000_0000UL || pointer >= 0x100_0000_0000UL)
                    continue;
                Span<byte> bytes = stackalloc byte[0x80];
                var read = TryReadGuest(pointer, bytes);
                Console.Error.WriteLine(
                    $"[METAL-V2][TABLE-AFTER-GPU] user_data[{word}]=0x{pointer:X} read={read} " +
                    $"bytes={(read ? Convert.ToHexString(bytes) : "-")}");
            }
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"[METAL-V2][TABLE-AFTER-GPU] failed: {exception.GetType().Name}: {exception.Message}");
        }
    }
    private static int _unbackedPrtBufferBinds;

    // A PRT aperture or the AMM area.
    private static bool InPartiallyResidentRange(ulong address) => SharpEmu.Libs.Gpu.GuestBackingServices.ContainsPrtRange(address, 1);

    private void BindStorageMipViews(
        MetalStageBindings stage, ImageResource image, ResourceSlotIdentifier identifier, in ImageRequest request, int index)
    {
        var extra = image.MipMode == ImageMipMode.DynamicStorage && stage.IsStorage[index]
            ? (int)image.MipCount - 1
            : 0;
        if (extra <= 0)
        {
            stage.MipTextures[index] = null;
            stage.MipTextureIds[index] = null;
            return;
        }

        var description = _imageCache.GetImage(identifier).Description;
        var levels = description.Resources.Levels;
        if (request.View.BaseLevel + image.MipCount > levels)
        {
            // Host images drop the levels past the chain's 1x1 level (ImageRequestBuilders.Texture), so only those may
            // be missing. A downsampler that writes its whole guest chain (one title: 12 levels named for a
            // 10-level image) writes them from a 1x1 level, which stays the same texel: they share the last level.
            var host = description.HostExtent;
            var fullChain = ImageDescription.FullChainLevels(host.Width, host.Height, description.IsVolume ? host.Depth : 1);
            if (levels < fullChain || request.View.BaseLevel >= levels)
            {
                throw Fatal(
                    $"A storage image's mips run past its levels: image={index} base={request.View.BaseLevel} " +
                    $"mips={image.MipCount} levels={levels} full_chain={fullChain} hash=0x{stage.Program.Hash:X16}.");
            }

            if (Interlocked.Increment(ref _storageMipsPastChain) <= 4)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] Storage mips past the 1x1 level share the last level: image={index} base={request.View.BaseLevel} " +
                    $"mips={image.MipCount} levels={levels} extent={host.Width}x{host.Height} hash=0x{stage.Program.Hash:X16}.");
            }
        }

        var textures = stage.MipTextures[index] is { } held && held.Length == extra ? held : new nint[extra];
        var ids = stage.MipTextureIds[index] is { } heldIds && heldIds.Length == extra ? heldIds : new ulong[extra];
        for (var mip = 1; mip <= extra; mip++)
        {
            var mipRequest = request with
            {
                View = request.View with { BaseLevel = Math.Min(request.View.BaseLevel + (uint)mip, levels - 1), LevelCount = 1 },
            };
            textures[mip - 1] = _imageCache.AcquireTextureView(identifier, mipRequest, out ids[mip - 1]);
            NotePendingInputDump(textures[mip - 1], identifier, index, ImageRole.StorageImage);
        }

        stage.MipTextures[index] = textures;
        stage.MipTextureIds[index] = ids;
    }

    public void PrepareDeviceAddresses()
    {
        // Guest memory is the GPU's memory, so a device-address program needs no page
        // table upload: the pointers the shader reads already address the windows.
        // BeforeDeviceAddressPreparation has already given single-copy chunks back; under the
        // global fallback this only counts a program that reached here without it (the
        // evaluated ranges are checked again as they are bound, BindDeviceAddressRanges).
        if (_singleCopy is { DeviceAddressSeen: true } singleCopy)
        {
            singleCopy.NoteDeviceAddressUse(late: true);
        }
    }

    private Func<ulong, ulong, ulong>? _mappedDeviceAddressBytes;
    private ulong _singleCopyDeviceAddressSerial;

    // The mapped bytes of a device-address range from its base, 0 when its first byte is not.
    private ulong MappedDeviceAddressBytes(ulong address, ulong size) => TryClampMappedSize(address, size, out var mapped) ? mapped : 0;

    private static long DeviceAddressMappingVersion() =>
        SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.Current?.SpanVersion ?? 0;

    /// <summary>
    /// A device-address program can reach any mapped guest page through the page table, past
    /// every window resolve. Before one is prepared, single-copy textures pin and give back
    /// every chunk the ranges evaluated for its handles cover (MetalSingleCopy.BeforeDeviceAddressProgram),
    /// a program whose reach cannot be bounded takes the global fallback (every released chunk
    /// back, nothing released from then on), and the trap hits reported so far are taken. A
    /// command buffer whose windows still map a hole over restored bytes ends here, between
    /// preparations, so the program runs in the next one and reads the guest's bytes.
    /// </summary>
    void IRenderHost.BeforeDeviceAddressPreparation(ReadOnlySpan<ShaderStageResources> stages)
    {
        if (_singleCopy is not { } singleCopy)
        {
            return;
        }

        singleCopy.KillSwitch ??= MetalSingleCopyKillSwitch.Open(TitleProfileDirectory());
        if (_singleCopyDeviceAddressSerial != _submissionSerial)
        {
            _singleCopyDeviceAddressSerial = _submissionSerial;
            singleCopy.NoteDeviceAddressSubmission();
        }

        TakeSingleCopyTrapHits();
        var mappingVersion = DeviceAddressMappingVersion();
        _mappedDeviceAddressBytes ??= MappedDeviceAddressBytes;
        foreach (var stage in stages)
        {
            if (stage.Program is { UsesDeviceAddresses: true } program)
            {
                singleCopy.BeforeDeviceAddressProgram(
                    program.WritesDeviceAddresses, DeviceRangesToBind(program, stage.Resources), mappingVersion,
                    _mappedDeviceAddressBytes, late: _preparation is not null);
            }
        }

        if (_preparation is null && !_commandBuffer.IsNull && _guestMemory.HasStaleSingleCopyWindows)
        {
            FlushCommandBuffer(MetalFlushCause.Other);
        }
    }

    bool IRenderHost.OwesStoresBeforePreparation => Volatile.Read(ref _imageCache.PendingCompletionStores) != 0;

    /// <summary>
    /// A draw or dispatch is about to be prepared while a completion-landed command-processor store is owed
    /// (MetalCommandStream.LandCompletionStores): every store into a range it reads lands here, before
    /// BeginPreparation, where committing the open command buffer is the between-draws commit the code makes
    /// anyway. Inside the preparation the draw has taken ring space (a transient index upload, staged bytes) that
    /// retires with the open buffer; a commit and wait there retire it while the draw, recorded into the next buffer,
    /// still reads it, and the next ring wrap writes over it (CompletionLandedWriteSceneTests.APreparation...). The
    /// readers inside the preparation keep their own wait, which then finds the store landed. The ranges are the
    /// stage's buffers (V# footprint), its images (the texture request's data and stencil planes, as the bind
    /// builds it), device-address ranges and bindless image tables (each descriptor as BindBindlessImages resolves it),
    /// and the draw's vertex, index, indirect and target ranges. A stage that reads the bindless heap or call records
    /// lands every owed store instead: the textures it reaches are known only inside the preparation (the heap views
    /// are acquired by WriteHeapViews, their records read by ReadHeapRecord and resolved by ResolveMarkedRecords and
    /// ResolveHeapEntry, all under PrepareHeapViews, MetalRenderHost.BindlessHeap.cs), and only while a store is owed.
    /// A wait inside the preparation that still commits is an error line (MetalCommandStream.cs).
    /// </summary>
    void IRenderHost.LandOwedStoresBeforePreparation(
        ReadOnlySpan<ShaderStageResources> stages, ReadOnlySpan<(ulong Address, ulong Size)> ranges)
    {
        if (_preparation is not null)
        {
            throw Fatal("Owed stores are landed before a preparation opens, not inside one.");
        }

        foreach (var stage in stages)
        {
            if (stage.Program is { } program &&
                (program.Bindings?.UsesBindlessHeap == true || program.CallRecordCallees.Count != 0 ||
                 stage.Resources is { Heaps.Length: > 0 } ||
                 (program.Resources is { } stageResources && stage.Resources is { } stageSnapshot &&
                  StoresWithoutAKnownRange(stageResources.Info.WritesDeviceAddresses, stageSnapshot.DeviceAddressRanges,
                      _deviceRangeIsMapped ??= DeviceRangeIsMapped))))
            {
                // A stage whose device-address stores have no known range is recorded as an unbounded writer
                // (BindDeviceAddressRanges -> NoteUnboundedGuestMemoryWrite): every store owed before it lands first,
                // so the shader's bytes end up on top of each, and none is still held in the overlay when the unbounded
                // write clears it.
                LandAllCompletionStores();
                return;
            }
        }

        IMetalImageCacheOwner owner = this;
        foreach (var (address, size) in ranges)
        {
            LandBeforePreparation(owner, address, size);
        }

        foreach (var stage in stages)
        {
            if (stage.Program is not { Resources: { } resources })
            {
                continue;
            }

            var info = resources.Info;
            var snapshot = stage.Resources;
            for (var index = 0; index < info.Buffers.Count && index < snapshot.Buffers.Length; index++)
            {
                if (snapshot.Buffers[index] is { Length: >= 4 } words &&
                    BufferDescriptorWords.From(words) is { Address: not 0 } descriptor &&
                    descriptor.Footprint() is { } footprint)
                {
                    LandBeforePreparation(owner, descriptor.Address, footprint);
                }
            }

            for (var index = 0; index < info.Images.Count && index < snapshot.Images.Length; index++)
            {
                var words = BoundImageWords(info.Images[index], snapshot.Images[index]);
                if (words.Length < 8)
                {
                    continue;
                }

                TextureRequestResolution resolution;
                try
                {
                    using (ImageRequestBuilders.RejectInvalidDescriptors())
                    {
                        resolution = ImageRequestBuilders.Texture(words, ShapeOf(info.Images[index]));
                    }
                }
                catch (TextureDescriptorRejectedException)
                {
                    // Binds as null (ResolveDirectTexture): it reads nothing.
                    continue;
                }

                ref readonly var description = ref resolution.Request.Description;
                LandBeforePreparation(owner, description.Data.Address, description.Data.Size);
                LandBeforePreparation(owner, description.Stencil.Address, description.Stencil.Size);
            }

            // The same ranges the bind orders after the stores (BindDeviceAddressRanges), so it finds each one landed.
            foreach (var range in DeviceRangesToBind(stage.Program, snapshot))
            {
                LandBeforePreparation(owner, range.Base, range.Size);
                NoteOwedPastRange(stage.Program, in range);
            }

            foreach (var table in snapshot.BindlessImages)
            {
                // Each descriptor through its variant's shape, as ResolveBindlessEntry resolves it (the same memo).
                for (var index = 0; index < table.Descriptors.Length && index < table.DescriptorVariants.Length; index++)
                {
                    var variant = table.DescriptorVariants[index];
                    if (variant >= table.VariantImages.Length || table.VariantImages[variant] >= (uint)info.Images.Count ||
                        table.Descriptors[index] is not { Length: >= 8 } words)
                    {
                        // The bind refuses a malformed entry itself; a short one reads nothing.
                        continue;
                    }

                    var resolution = ResolveBindlessTexture(words, ShapeOf(info.Images[(int)table.VariantImages[variant]]));
                    ref readonly var description = ref resolution.Request.Description;
                    LandBeforePreparation(owner, description.Data.Address, description.Data.Size);
                    LandBeforePreparation(owner, description.Stencil.Address, description.Stencil.Size);
                }
            }
        }
    }

    private void LandBeforePreparation(IMetalImageCacheOwner owner, ulong address, ulong size)
    {
        if (address != 0 && size != 0 && size <= ulong.MaxValue - address)
        {
            owner.LandCompletionStores(address, size);
            // An acquire of an image lands the stores under the whole image, which can reach past the request.
            _imageCache.LandCompletionStoresUnderImagesOver(address, size);
        }
    }

    private readonly List<ulong> _singleCopyTrapPages = new();

    // The trap hits submissions reported (resource_prelude.msl): their chunks back and pinned.
    private void TakeSingleCopyTrapHits()
    {
        if (_singleCopy is not { } singleCopy || _reach is not { } reach)
        {
            return;
        }

        _singleCopyTrapPages.Clear();
        var hits = reach.TakeTrapHits(_singleCopyTrapPages);
        if (hits != 0 || _singleCopyTrapPages.Count != 0)
        {
            singleCopy.OnTrapHits(hits, _singleCopyTrapPages);
        }
    }

    // The memoised sampled bindings from `first` on that still hold, confirmed under one hold of the
    // image cache lock (MetalImageCache.HoldForReacquire) rather than one hold each. Stops at the
    // first binding that is a movie plane, has no memo entry or whose stamp no longer holds, so every
    // binding is still looked at in order, after the ones before it have taken effect. Returns how
    // many it bound; zero means the binding at `first` is stale.
    private int ReacquireMemoRun(MetalStageBindings stage, int first)
    {
        var count = 0;
        var serial = _submissionSerial;
        // The empty slots of a stage mostly bind one null texture: confirmed once under this hold, nothing moves it.
        TextureMemoEntry? confirmed = null;
        using (var held = _imageCache.HoldForReacquire())
        {
            for (var index = first; index < stage.ImageCount; index++)
            {
                if (index == stage.MovieLuma || index == stage.MovieChroma ||
                    stage.MemoHits[index] is not { } hit ||
                    (!ReferenceEquals(hit, confirmed) && !(hit.Null
                        ? _imageCache.TryReacquireNullTextureHeld(hit.Image, in hit.Stamp, serial)
                        : _imageCache.TryReacquireTextureViewHeld(hit.Image, in hit.Request, in hit.Stamp, ref hit.OwnersAt))))
                {
                    break;
                }

                if (hit.Null)
                {
                    confirmed = hit;
                }

                stage.Textures[index] = hit.Texture;
                stage.TextureIds[index] = hit.ResourceId;
                stage.MipTextures[index] = null;
                stage.MipTextureIds[index] = null;
                count++;
            }
        }

        for (var index = first; DumpTargetsEnabled && index < first + count; index++)
        {
            var hit = stage.MemoHits[index]!;
            NotePendingInputDump(hit.Texture, hit.Image, index, ImageRole.Texture);
        }

        _textureMemoHits += count;
        return count;
    }

    // A storage binding gave its image another texture (a view over guest memory, or one without the storage usage, cannot
    // be stored to), and a binding before it may have taken a view of the old one: the program would load what the image
    // held before it, whatever it stores itself. Such a binding takes its view again.
    private void RebindReadsOfStoredImages(MetalStageBindings stage)
    {
        for (var index = 0; index < stage.ImageCount; index++)
        {
            if (stage.IsStorage[index] || index == stage.MovieLuma || index == stage.MovieChroma)
            {
                continue;
            }

            for (var stored = 0; stored < stage.ImageCount; stored++)
            {
                if (stage.IsStorage[stored] && stage.Images[stored] == stage.Images[index])
                {
                    stage.Textures[index] = _imageCache.AcquireTextureView(
                        stage.Images[index], stage.RequestAt(index) with { Role = ImageRole.Texture }, out stage.TextureIds[index]);
                    break;
                }
            }
        }
    }

    public void BindResources(IPreparedBindings prepared)
    {
        // A dispatch that bound a written guest view and was never encoded stored nothing through it.
        _writtenViewRanges.Clear();
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ResourceBinding);
        var stage = (MetalStageBindings)prepared;
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
        {
            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteOpProgram(stage.Program.Hash);
        }

        var info = stage.Program.Resources!.Info;
        var snapshot = stage.StageResources.Resources;
        NoteBindShape(stage, snapshot);
        NoteReplayBindStart(stage);
        // A staged label read checks the stage's other bindings for writes over it (MetalRenderHost.LabelStagedReads.cs).
        BeginLabelStagedStage(stage.Program.Stage == ShaderStageKind.Compute ? stage : null);
        var retextured = false;
        for (var index = 0; index < stage.ImageCount; index++)
        {
            if (index == stage.MovieLuma || index == stage.MovieChroma)
            {
                stage.Textures[index] = AcquireHostMovieView(index == stage.MovieLuma ? 0 : 1);
                stage.TextureIds[index] = MetalNative.SendGpuResourceId(stage.Textures[index], SelGpuResourceId);
                continue;
            }

            if (stage.MemoHits[index] is { } hit)
            {
                var reacquired = ReacquireMemoRun(stage, index);
                if (reacquired > 0)
                {
                    index += reacquired - 1;
                    continue;
                }

                // The stamp stopped holding after the preparation found it: the image and request
                // it gave are looked up again, then acquired and memoised as on a miss.
                stage.MemoHits[index] = null;
                stage.MemoWanted[index] = true;
                stage.MemoKeys[index] = hit.Key;
                ResolveImageBinding(stage, info.Images[index], snapshot.Images[index], index);
                _textureMemoLate++;
            }

            var request = stage.Requests[index];
            var identifier = stage.Images[index];
            MetalCachedImage? image;
            using (var resolveScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingImageResolve))
            {
                if (!_imageCache.TryGetImage(identifier, out image))
                {
                    ResolveImageBinding(stage, info.Images[index], snapshot.Images[index], index);
                    request = stage.Requests[index];
                    identifier = stage.Images[index];
                }
            }

            var textureBefore = image?.Texture ?? 0;

            var role = stage.IsStorage[index] ? ImageRole.StorageImage : ImageRole.Texture;
            if (stage.IsStorage[index])
            {
                _storageImageBinds++;
                request = request with { View = request.View with { LevelCount = 1 } };
                stage.Requests[index] = request;
            }

            using (var acquireScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingTextureAcquire))
            {
                if (stage.MemoWanted[index] && !stage.IsStorage[index])
                {
                    stage.Textures[index] = _imageCache.AcquireTextureViewForMemo(
                        identifier, request with { Role = role }, stage.MemoPages[index], out stage.TextureIds[index], out var stamp,
                        scansDcc: LiveSwitches.DccTextureMemo.Value != 0);
                    if (stamp is { } held)
                    {
                        RememberTexture(stage, index, identifier, in request, in held);
                    }
                    else
                    {
                        _textureMemoRefused[(int)_imageCache.LastStampRefusal]++;
                        if (LiveSwitches.NullTextures.Value != 0)
                        {
                            RememberNullTexture(stage, info.Images[index], index, identifier, in request);
                        }
                    }
                }
                else
                {
                    stage.Textures[index] = _imageCache.AcquireTextureView(
                        identifier, request with { Role = role }, out stage.TextureIds[index]);
                }

                retextured |= stage.IsStorage[index] && image?.Texture != textureBefore;
                NotePendingInputDump(stage.Textures[index], identifier, index, role, stage.Program.Stage == ShaderStageKind.Compute);
                BindStorageMipViews(stage, info.Images[index], identifier, request with { Role = role }, index);
            }
        }

        if (retextured)
        {
            RebindReadsOfStoredImages(stage);
        }

        DumpDispatchInputs(stage, snapshot);
        BeginWriteWatch(stage, info, snapshot);
        ProbeDispatch(stage, snapshot);
        TraceBufferUsers(stage, info, snapshot);
        BindStorageBuffers(stage, info, snapshot);

        using (var deviceScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingDeviceAddresses))
        {
            BindDeviceAddressRanges(stage, info, snapshot);
        }
        if (snapshot.BindlessImages.Length != 0 || stage.Program.Bindings!.BindlessImageTableCount != 0)
        {
            BindBindlessImages(stage, info, snapshot);
        }

        if (stage.Program.Bindings!.UsesBindlessHeap)
        {
            BindBindlessHeap();
        }
    }

    // The console reads a V# only when an instruction uses it, so a slot the shader skips can name memory that is not
    // mapped, and an access to a page of a partly resident buffer that has no memory reads zero and drops writes. Both are
    // the null buffer; the port of upstream's VulkanVideoPresenter.IsUnmappedBufferStart (b9fefb9b8).
    private void BindUnmappedBufferAsNull(
        MetalStageBindings stage, int index, in BufferDescriptorWords descriptor, ulong requested, BufferResource resource, ResourceSnapshot snapshot)
    {
        Interlocked.Increment(ref UnmappedBufferNullBindings);
        stage.Buffers[index] = default;
        stage.BufferLengths[index] = 0;
        if (TakeBoundedWarning(_unmappedBufferWarnings, (stage.Program.Hash, index), SkippedTextureWarningCap))
        {
            Console.Error.WriteLine(
                $"[METAL-V2][WARN] A buffer descriptor starts in unmapped memory and binds as a null buffer: " +
                $"address=0x{descriptor.Address:X16} size=0x{requested:X16} " +
                $"stage={stage.Program.Stage} hash=0x{stage.Program.Hash:X16} shader=0x{stage.StageResources.ShaderBase:X16} " +
                $"buffer={index} source={resource.Source} pc=0x{resource.FirstUsePc:X} written={resource.Written} " +
                $"descriptor=[{string.Join(',', snapshot.Buffers[index].Select(word => $"{word:X8}"))}] " +
                $"user_data=[{string.Join(',', snapshot.UserData.ToArray().Select(word => $"{word:X8}"))}].");
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong Hash, int Buffer), byte>
        _unmappedBufferWarnings = new();

    // Whether an invalid range stands for a V# that names memory (BindUnmappedBufferAsNull) rather than for a null V#.
    private static bool IsUnmappedBufferDescriptor(uint[] words) =>
        BufferDescriptorWords.From(words) is { Address: not 0 } descriptor && descriptor.Footprint() is not 0;

    // One storage buffer of a stage, as BindResources binds it: a read-only range the binding before it answered
    // (MetalRenderHost.ReadBindingMemo.cs), or the whole chain (flush, resolve, and for a written range its
    // invalidation and write record). A replayed dispatch that writes takes it again for every buffer (MetalRenderHost.Replay.cs).
    // The caller has planned the stage's shared copies (PlanSharedStaging).
    private void BindStageStorageBuffer(MetalStageBindings stage, int index, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        _storageBindHash = stage.Program.Hash;
        BindStageStorageBuffer(stage, index, info, snapshot, stage.Program.Stage == ShaderStageKind.Compute,
            _spans.Count == 0 && !SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled);
    }

    // The same for a caller that has set _storageBindHash; memoAsked: nothing of the stage keeps a read-only range from the memo.
    private void BindStageStorageBuffer(
        MetalStageBindings stage, int index, ShaderResourceInfo info, ResourceSnapshot snapshot, bool computeStage, bool memoAsked)
    {
        var words = snapshot.Buffers[index];
        if (words.Length < 4)
        {
            throw Fatal(
                $"A buffer descriptor is too short: buffer={index} words={words.Length} hash=0x{stage.Program.Hash:X16}.");
        }

        var descriptor = BufferDescriptorWords.From(words);
        var requested = descriptor.Footprint() ?? throw Fatal(
            $"A storage buffer descriptor footprint overflows: buffer={index} stride={descriptor.Stride} " +
            $"records={descriptor.RecordCount} hash=0x{stage.Program.Hash:X16}.");
        if (descriptor.Address == 0 || requested == 0)
        {
            stage.Buffers[index] = default;
            stage.BufferLengths[index] = 0;
            return;
        }

        // Nearly every buffer is read only and answered here, tens of thousands a frame; the frame of the method below, with its
        // scopes and messages, cost each of them more than its answer.
        var asked = memoAsked && !stage.Plan.WrittenBuffers[index];
        if (asked)
        {
            _readOnlyBufferBinds++;
            if (TryBindReadAgain(stage, index, descriptor.Address, requested, computeStage))
            {
                return;
            }
        }

        BindStageStorageBufferInFull(stage, index, info, snapshot, in descriptor, requested, asked);
    }

    // A range bound read-only before, whose binding still stands (MetalRenderHost.ReadBindingMemo.cs): mapped whole, nothing to
    // flush or order, the same window.
    private bool TryBindReadAgain(MetalStageBindings stage, int index, ulong address, ulong requested, bool computeStage)
    {
        if (!TryReadBindingMemo(address, requested, computeStage, out var memo))
        {
            return false;
        }

        if (ReadBindingMemoVerify)
        {
            VerifyReadBinding(address, requested, computeStage, MetalWritebackCause.StorageDescriptor, memo);
        }

        stage.Buffers[index] = memo;
        stage.BufferLengths[index] = BoundBufferBytes(requested, memo);
        return true;
    }

    // asked: a read-only binding the memo has no answer for.
    private void BindStageStorageBufferInFull(
        MetalStageBindings stage, int index, ShaderResourceInfo info, ResourceSnapshot snapshot, in BufferDescriptorWords descriptor,
        ulong requested, bool asked)
    {
        var written = info.Buffers[index].Written;
        var computeStage = stage.Program.Stage == ShaderStageKind.Compute;
        if (written && computeStage && RefusesAfterCap(requested))
        {
            BindAsNullAfterCap(stage, index, descriptor.Address, requested);
            return;
        }

        using var overlapTag = SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Tag(
            written ? SharpEmu.HLE.GpuMemory.OverlapTag.StorageWritten
            : info.Buffers[index].Scalar ? SharpEmu.HLE.GpuMemory.OverlapTag.Constant
            : SharpEmu.HLE.GpuMemory.OverlapTag.StorageRead);
        // A range that overlaps another of the stage's, with no window for what the stage writes there: a part of the copy
        // they share (MetalRenderHost.SharedStaging.cs).
        MetalGuestRange sharedRange = default;
        var isShared = _spans.Count != 0 && TryBindSharedStaging(descriptor.Address, requested, computeStage, out sharedRange);
        if (written)
        {
            _writtenBufferBinds++;
        }
        else if (!asked)
        {
            _readOnlyBufferBinds++;
            if (!isShared && TryBindReadAgain(stage, index, descriptor.Address, requested, computeStage))
            {
                return;
            }
        }

        // A range mapped whole - nearly every binding - is answered by one query; ClampMappedSize
        // asks again from its first byte only for a range that runs past its mapping.
        bool readable;
        bool mappedWhole;
        using (var checkScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingBufferCheck))
        {
            var inRange = requested <= ulong.MaxValue - descriptor.Address;
            mappedWhole = inRange && IsMappedWhole(descriptor.Address, requested);
            readable = mappedWhole || (inRange && _memory.CanRead(descriptor.Address, 1));
        }

        if (!readable && InPartiallyResidentRange(descriptor.Address))
        {
            // An unbacked page of a PRT aperture or the AMM area (one title maps its whole AMM area as PRT and
            // backs it piece by piece): the GPU reads zeros there and drops stores, as a null descriptor does.
            if (Interlocked.Increment(ref _unbackedPrtBufferBinds) <= 8)
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][WARN] A storage buffer starts in an unbacked PRT page and binds as null: address=0x{descriptor.Address:X16} " +
                    $"size=0x{requested:X} written={info.Buffers[index].Written} hash=0x{stage.Program.Hash:X16}.");
            }

            FreezeDispatchInputs(stage.Program.Hash, $"buffer {index} starts in an unbacked PRT page (0x{descriptor.Address:X})");
            ReportWritersOfSmallBuffers(stage, snapshot, index, descriptor.Address);

            stage.Buffers[index] = default;
            stage.BufferLengths[index] = 0;
            return;
        }

        if (!readable)
        {
            FreezeDispatchInputs(stage.Program.Hash, $"buffer {index} starts in unmapped memory (0x{descriptor.Address:X})");
            ReportWritersOfSmallBuffers(stage, snapshot, index, descriptor.Address);
            BindUnmappedBufferAsNull(stage, index, in descriptor, requested, info.Buffers[index], snapshot);
            return;
        }

        var size = mappedWhole ? requested : ClampMappedSize(descriptor.Address, requested);
        var memoed = !written && !isShared && mappedWhole && ReadBindingMemoEnabled;
        var memoStamp = memoed ? ReadBindingStamp() : default;
        // A command-processor store the CPU lands at completion is in guest memory before the binding reads it.
        OrderAfterCompletionStores(descriptor.Address, size);
        var flushFoundImage = _imageCache.FlushGpuWrites(descriptor.Address, size, MetalWritebackCause.StorageDescriptor, written);
        var inPlaceAlias = 0UL;
        MetalWindowPartition.Window? inPlaceWindow = null;
        var range = isShared
            ? sharedRange
            : ResolveStorageBuffer(descriptor.Address, size, written, computeStage, out inPlaceAlias, out inPlaceWindow);
        if (memoed)
        {
            StoreReadBinding(descriptor.Address, size, computeStage, memoStamp, flushFoundImage, inPlaceAlias, inPlaceWindow, range);
        }

        // The text is built only when the trace is on: this runs per storage buffer per draw.
        if (_traceBufferUserAddress != 0)
        {
            TraceBufferUser(stage, $"storage[{index}]{(written ? " written" : string.Empty)}", descriptor.Address, size);
        }

        TraceRecordChain(stage, index, descriptor.Address, size);
        TraceBufferAtCompletion(stage, index, descriptor.Address, size);
        if (written)
        {
            using var writtenScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenBuffer);
            // The text is built only when the trace prints it: this runs per written buffer per draw.
            if (MetalImageCache.TracesDccWriter(descriptor.Address, size))
            {
                _imageCache.TraceDccWriter(
                    descriptor.Address, size,
                    $"program=0x{stage.Program.Hash:X16} buffer={index} stride={descriptor.Stride} records={descriptor.RecordCount} " +
                    $"format={descriptor.Format} buffers={stage.BufferCount} user_data=[{string.Join(',', snapshot.UserData.ToArray().Select(word => $"{word:X8}"))}]");
            }

            using (var invalidateScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenInvalidate))
            {
                // Held unless the range this bind resolved (ResolveStorageBuffer) is a window's own bytes: a shared or a
                // fresh staged copy (SHARPEMU_METAL_V2_STAGE_ALL stages every one), a guest view or a GPU-staged range
                // reaches the window view's bytes only when it is written back.
                _imageCache.InvalidateMemoryFromGpu(descriptor.Address, size, held: !_guestMemory.IsInPlace(range));
            }

            using (var noteScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingWrittenNote))
            {
                if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
                {
                    SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.SetWriter(stage.Program.Hash);
                }

                NoteStorageBufferWrite(stage, index, in descriptor, size, in range);
            }
        }

        using var reportScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.BindingReport);
        _slotTrap?.NoteBinding(
            $"storage[{index}] hash=0x{stage.Program.Hash:X16}{(written ? " written" : string.Empty)}",
            descriptor.Address, size, (ulong)range.Buffer, range.Offset, range.GpuAddress);
        stage.Buffers[index] = range;
        stage.BufferLengths[index] = BoundBufferBytes(size, range);
        ReportBufferBinding(stage, index, in descriptor, requested, size, range);
    }

    /// <summary>
    /// The guest ranges a device-address program reaches without a descriptor binding:
    /// a flat or global access, or a V# the shader loads out of guest memory when it
    /// runs. The resource planner evaluates each handle's base and extent for the draw,
    /// which is what lets these be named at all.
    ///
    /// They are not bindings here — guest memory is the GPU's memory, so the pointer in
    /// the page table already addresses the window — but they carry the same obligations
    /// a storage binding does, and without them the backend has a hole its own rules
    /// forbid: an image that owns the bytes never publishes them before the shader reads
    /// them, a shader store never invalidates the image or records its range, and a
    /// later command-processor poll or host read of those bytes does not wait for the
    /// submission still writing them. The twin of the Vulkan presenter's
    /// <c>BindDeviceAddressRanges</c>.
    /// </summary>
    // SHARPEMU_METAL_V2_TRACE_BIG_DEVICE_RANGES=<MB> (diagnostic): each program's device-address range of at least that
    // size, once per program and handle (a range over a GPU-written image writes the whole image back first).
    private static readonly ulong _traceBigDeviceRangeBytes =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_BIG_DEVICE_RANGES"), out var bigRangeMegabytes)
            ? bigRangeMegabytes << 20 : 0;

    private readonly HashSet<(ulong, uint)> _tracedBigDeviceRanges = new();

    // SHARPEMU_METAL_V2_TRACE_DEVICE_RANGE_OVERLAP=<hex base>:<hex size>: with the above set, the ranges that overlap these
    // bytes instead, of any size.
    private static readonly (ulong Base, ulong Size) _traceDeviceRangeOverlap = ParseRangeOverlap(
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_TRACE_DEVICE_RANGE_OVERLAP"));

    private static (ulong, ulong) ParseRangeOverlap(string? text)
    {
        var parts = (text ?? string.Empty).Split(':');
        return parts.Length == 2 &&
            ulong.TryParse(parts[0], System.Globalization.NumberStyles.HexNumber, null, out var start) &&
            ulong.TryParse(parts[1], System.Globalization.NumberStyles.HexNumber, null, out var length)
            ? (start, length) : (0, 0);
    }

    // Whether BindDeviceAddressRanges records the stage as an unbounded writer: a handle nothing evaluated, or a program
    // that stores through the page table with no written range the bind declares (planned, not empty, mapped). Asked
    // before the preparation (LandOwedStoresBeforePreparation); a call record's ranges are not known then, but a stage
    // with call records lands every owed store anyway.
    internal static bool StoresWithoutAKnownRange(
        bool writesDeviceAddresses, ReadOnlySpan<DeviceAddressRange> ranges, Func<ulong, bool> isMapped)
    {
        var declared = false;
        foreach (var range in ranges)
        {
            if (!range.Planned)
            {
                return true;
            }

            declared |= range.Written && range.Size != 0 && isMapped(range.Base);
        }

        return writesDeviceAddresses && !declared;
    }

    private Func<ulong, bool>? _deviceRangeIsMapped;

    // A pointer to an unmapped page resolves to null in the shader, which drops the access.
    private bool DeviceRangeIsMapped(ulong address) => address != 0 && IsMappedWhole(address, 1);

    private void BindDeviceAddressRanges(
        MetalStageBindings stage, ShaderResourceInfo info, ResourceSnapshot snapshot)
    {
        // A linked program's call records add the memory their callees read through the records (PrepareCallRecords).
        var deviceRanges = stage.CallRecordRanges.Length == 0
            ? snapshot.DeviceAddressRanges
            : [.. snapshot.DeviceAddressRanges, .. stage.CallRecordRanges];
        var unplanned = false;
        var unplannedReach = false;
        // The unplanned written range a device-descriptor table that could not be evaluated adds, past the address handles.
        var unplannedTable = false;
        var handleCount = stage.Program.DeviceAddressHandleCount;
        var declaredWrite = false;
        // A planned written range left out below (empty, null or starting on an unmapped page).
        var skippedWrite = false;
        if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled && (stage.Program.UsesDeviceAddresses || deviceRanges.Length != 0))
        {
            // An encoder running a device-address program: its reach is evaluated only when every handle is planned.
            var planned = true;
            foreach (var range in deviceRanges)
            {
                planned &= range.Planned;
            }

            SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.NoteDeviceAddressProgram(planned);
        }

        BeginDeviceRangeOrdering(stage);
        // The proofs do not cover a linked program's callees: its ranges stay as they are.
        var boundRanges = stage.CallRecordRanges.Length == 0 ? DeviceRangesToBind(stage.Program, snapshot) : deviceRanges;
        CountDeviceRanges(deviceRanges, boundRanges);
        if (deviceRanges.Length != 0 && _singleCopy is { } singleCopy)
        {
            // Counted, and given back, only if the program got past BeforeDeviceAddressPreparation:
            // ranges it pinned are known and cost a lookup each.
            _mappedDeviceAddressBytes ??= MappedDeviceAddressBytes;
            singleCopy.BeforeDeviceAddressProgram(
                info.WritesDeviceAddresses, boundRanges, DeviceAddressMappingVersion(),
                _mappedDeviceAddressBytes, late: true);
        }

        foreach (var range in boundRanges)
        {
            if (!range.Planned)
            {
                // Nothing evaluated this handle, so the store's destination is unknown, and
                // so is what it reads: every copy still owed lands first.
                OrderDeviceRange(stage, 0, ulong.MaxValue);
                if (range.Base != 0 && DeviceRangeIsMapped(range.Base))
                {
                    // Where a V# with a record count the GPU writes begins is known (DeviceBindingPlan).
                    NameDeviceAddressRangeReach(range.Base, range.Size);
                }

                if (range.Written && handleCount >= 0 && range.Handle >= (uint)handleCount)
                {
                    unplannedTable = true;
                }
                else
                {
                    unplanned |= range.Written;
                }

                unplannedReach = true;
                continue;
            }

            if (range.Size == 0)
            {
                skippedWrite |= range.Written;
                continue;
            }

            // An evaluated range past the guest address space the caches track is refused, as the
            // Vulkan presenter refuses it (ObtainDeviceAddressRanges), not read as an unmapped page.
            if (range.Base >= MetalImagePageOwners.AddressSpaceSize || range.Size > MetalImagePageOwners.AddressSpaceSize - range.Base)
            {
                throw Fatal($"A device-address range is outside the cache: handle={range.Handle} base=0x{range.Base:X16} " +
                    $"size=0x{range.Size:X} hash=0x{stage.Program.Hash:X16}.");
            }

            // A pointer to an unmapped page resolves to null in the shader, which drops
            // the access; there is nothing to publish, invalidate or wait for.
            if (!DeviceRangeIsMapped(range.Base))
            {
                skippedWrite |= range.Written;
                continue;
            }

            var size = ClampMappedSize(range.Base, range.Size);
            // The granules the range spans are named by this submission before the program reads the table.
            NameDeviceAddressRangeReach(range.Base, size);
            if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
            {
                SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.MarkGpuRead(range.Base, size, SharpEmu.HLE.GpuMemory.OverlapRead.DeviceAddress, stage.Program.Hash);
            }

            if (_traceBufferUserAddress != 0)
            {
                TraceBufferUser(stage, $"device_address h{range.Handle}{(range.Written ? " written" : string.Empty)}", range.Base, size);
            }

            if (_traceBigDeviceRangeBytes != 0 &&
                (_traceDeviceRangeOverlap.Size != 0
                    ? range.Base < _traceDeviceRangeOverlap.Base + _traceDeviceRangeOverlap.Size && _traceDeviceRangeOverlap.Base < range.Base + size
                    : size >= _traceBigDeviceRangeBytes) &&
                _tracedBigDeviceRanges.Count < 64 && _tracedBigDeviceRanges.Add((stage.Program.Hash, range.Handle)))
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][BIG-DEVICE-RANGE] stage={stage.Program.Stage} hash=0x{stage.Program.Hash:X16} h{range.Handle} " +
                    $"base=0x{range.Base:X} size=0x{size:X} planned_size=0x{range.Size:X}{(range.Written ? " written" : string.Empty)}");
            }
            OrderDeviceRange(stage, range.Base, size);
            OrderAfterStagedStores(range.Base, size);
            var bigWritebacks = _imageCache.BigWritebacks;
            OrderAfterCompletionStores(range.Base, size);
            FlushGpuWrites(range.Base, size, MetalWritebackCause.StorageDescriptor, range.Written);
            if (_imageCache.BigWritebacks != bigWritebacks && _tracedBigDeviceRanges.Count < 64 &&
                _tracedBigDeviceRanges.Add((stage.Program.Hash, range.Handle | 0x8000_0000u)))
            {
                Console.Error.WriteLine(
                    $"[METAL-V2][BIG-WRITEBACK-RANGE] stage={stage.Program.Stage} hash=0x{stage.Program.Hash:X16} h{range.Handle} " +
                    $"base=0x{range.Base:X} size=0x{size:X}{(range.Written ? " written" : string.Empty)} ranges={deviceRanges.Length}");
            }
            if (!range.Written)
            {
                continue;
            }

            // Never held: the page table the shader stores through addresses the windows themselves (MetalDeviceAddressTable
            // entries are window GPU addresses, staged or not), so the store is in guest memory in stream order.
            _imageCache.InvalidateMemoryFromGpu(range.Base, size, held: false);
            if (SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.Enabled)
            {
                SharpEmu.HLE.GpuMemory.FrameOverlapDiagnostic.SetWriter(stage.Program.Hash);
            }

            NoteGuestMemoryWrite(range.Base, size, MetalGpuWriteOrigin.DeviceAddress);
            NoteWriteProvenance(range.Base, size, stage.Program.Hash, 1);
            _slotTrap?.NoteBinding(
                $"device_address handle={range.Handle} hash=0x{stage.Program.Hash:X16} written",
                range.Base, size, 0, 0, 0);
            declaredWrite = true;
        }

        EndDeviceRangeOrdering(stage);
        if (unplannedReach || (stage.Program.UsesDeviceAddresses && deviceRanges.Length == 0))
        {
            NoteUnplannedDeviceAddressReach();
        }

        if (!unplanned && !unplannedTable && (!info.WritesDeviceAddresses || declaredWrite))
        {
            return;
        }

        // Every store goes through a device-descriptor table, every table was evaluated and none added a written range: each
        // V# the dispatch can select is null or empty, and the hardware drops a store through such a V#. Treating these as
        // unbounded made every later guest read wait for them (66 of one title's programs, whose tables hold empty V#s).
        if (!unplanned && !unplannedTable && !declaredWrite && !skippedWrite && stage.Program.DeviceWritesOnlyThroughTables)
        {
            _nullTableWriteDispatches++;
            return;
        }

        // The program stores through the page table and no evaluated range says where.
        // Conservative is the only correct answer: every later read of any guest address
        // waits for this submission - unless the stores' V#s all come from record tables, whose
        // described buffers are then all they can reach (MetalRenderHost.RecordTableReach.cs).
        _unboundedProducer = stage.Program.Hash;
        DumpLargeStageBuffers(stage, snapshot);
        if (!unplanned && unplannedTable && RecordTableReach(stage, snapshot) is { } reach)
        {
            NoteReachUnboundedGuestMemoryWrite(reach);
            _deviceAddressWrites++;
            return;
        }

        NoteUnboundedGuestMemoryWrite();
        _deviceAddressWrites++;
        // Asked by the hash: every one of these dispatches built the key and the whole message, which is one string by now.
        if (!_unboundedStoresReported.Add(stage.Program.Hash))
        {
            return;
        }

        MetalV2Diagnostics.WarnOnce(
            $"device-address-unbounded-{stage.Program.Hash:X16}",
            $"A shader stores through the device-address page table with no evaluated range, so every " +
            $"later guest read waits for its submission: hash=0x{stage.Program.Hash:X16} " +
            $"unplanned={unplanned} ranges={deviceRanges.Length} [" +
            string.Join(", ", deviceRanges.Select(static range =>
                $"h{range.Handle} {(range.Planned ? "planned" : "unplanned")} {(range.Written ? "written" : "read")} " +
                $"0x{range.Base:X}+0x{range.Size:X}")) + "].");
    }

    private readonly HashSet<ulong> _unboundedStoresReported = new();

    // SHARPEMU_TRACE_BUFFER_USER=<hex>: each program that binds a buffer or device range over that address,
    // once per program and binding, for naming the shader behind a GPU-written table the CPU reads back.
    private static readonly ulong _traceBufferUserAddress =
        ulong.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_TRACE_BUFFER_USER"),
            System.Globalization.NumberStyles.HexNumber, null, out var traced) ? traced : 0;
    private readonly HashSet<(ulong, string)> _tracedBufferUsers = new();

    // SHARPEMU_TRACE_RECORD_CHAIN=<hash>:<buffer>:<stride>:<count>:<pointer offset>:<target offset> (hex): for the
    // first flips that bind it, each record's pointer and the eight dwords at pointer + target offset, for reading
    // the descriptor a program loads through a per-record object it selects at run time.
    private static readonly ulong[] _traceRecordChain =
        (Environment.GetEnvironmentVariable("SHARPEMU_TRACE_RECORD_CHAIN") ?? string.Empty)
            .Split(':', StringSplitOptions.RemoveEmptyEntries)
            .Select(part => ulong.TryParse(part, System.Globalization.NumberStyles.HexNumber, null, out var value) ? value : 0)
            .ToArray();
    private int _tracedRecordChains;

    private void TraceRecordChain(MetalStageBindings stage, int index, ulong address, ulong size)
    {
        if (_traceRecordChain.Length != 6 || stage.Program.Hash != _traceRecordChain[0] || (ulong)index != _traceRecordChain[1] ||
            _tracedRecordChains >= 6)
        {
            return;
        }

        _tracedRecordChains++;
        var text = new System.Text.StringBuilder($"[METAL-V2][RECORD-CHAIN] flip={_flips} hash=0x{stage.Program.Hash:X16} buffer={index} base=0x{address:X} size=0x{size:X}");
        Span<byte> pointer = stackalloc byte[8];
        Span<byte> target = stackalloc byte[32];
        for (ulong record = 0; record < _traceRecordChain[3] && (record + 1) * _traceRecordChain[2] <= size; record++)
        {
            var at = address + record * _traceRecordChain[2] + _traceRecordChain[4];
            var value = _guestMemory.TryPeek(at, pointer) ? BitConverter.ToUInt64(pointer) : 0;
            text.Append($"\n  record {record} ptr=0x{value:X}");
            if (value != 0 && _guestMemory.TryPeek(value + _traceRecordChain[5], target))
            {
                text.Append(" words=[");
                for (var word = 0; word < 8; word++)
                {
                    text.Append($"{BitConverter.ToUInt32(target[(word * 4)..]):X8}{(word < 7 ? "," : "]")}");
                }
            }
        }

        Console.Error.WriteLine(text.ToString());
    }

    // SHARPEMU_TRACE_BUFFER_AT_COMPLETION=<hash>:<buffer>:<bytes>:<dir> (bytes hex): once the submission that binds it
    // completes, that buffer's first bytes as guest memory then holds them, to <dir>/<hash>-buf<n>-flip<f>-<k>.bin -
    // what a GPU pass left in a list another pass reads, which a bind-time dump cannot show.
    private static readonly string[] _traceBufferAtCompletion =
        (Environment.GetEnvironmentVariable("SHARPEMU_TRACE_BUFFER_AT_COMPLETION") ?? string.Empty).Split(':');
    private int _tracedBuffersAtCompletion;

    private void TraceBufferAtCompletion(MetalStageBindings stage, int index, ulong address, ulong size)
    {
        if (_traceBufferAtCompletion.Length != 4 || _tracedBuffersAtCompletion >= 400 ||
            !ulong.TryParse(_traceBufferAtCompletion[0], System.Globalization.NumberStyles.HexNumber, null, out var hash) ||
            hash != stage.Program.Hash || _traceBufferAtCompletion[1] != index.ToString(System.Globalization.CultureInfo.InvariantCulture) ||
            !ulong.TryParse(_traceBufferAtCompletion[2], System.Globalization.NumberStyles.HexNumber, null, out var bytes))
        {
            return;
        }

        EnqueueBufferAtCompletion(index, address, hash, (int)Math.Min(bytes, size));
    }

    // Apart from the check above: the closure's captures would otherwise be allocated on every
    // call, armed or not (some 15 MB a second of them on the draw path).
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private void EnqueueBufferAtCompletion(int index, ulong address, ulong hash, int length)
    {
        var serial = _tracedBuffersAtCompletion++;
        var flip = Interlocked.Read(ref _flips);
        var directory = _traceBufferAtCompletion[3];
        _completions.Enqueue(SubmissionSerial, () =>
        {
            var contents = new byte[length];
            if (_guestMemory.TryPeek(address, contents))
            {
                Directory.CreateDirectory(directory);
                File.WriteAllBytes(Path.Combine(directory, $"{hash:X16}-buf{index}-flip{flip}-{serial}.bin"), contents);
            }
        });
    }

    private void TraceBufferUser(MetalStageBindings stage, string what, ulong address, ulong size)
    {
        if (_traceBufferUserAddress == 0 || _traceBufferUserAddress < address || _traceBufferUserAddress - address >= size ||
            _tracedBufferUsers.Count >= 256 || !_tracedBufferUsers.Add((stage.Program.Hash, what)))
        {
            return;
        }

        Console.Error.WriteLine(
            $"[METAL-V2][BUFFER-USER] flip={_flips} stage={stage.Program.Stage} hash=0x{stage.Program.Hash:X16} {what} " +
            $"base=0x{address:X} size=0x{size:X} offset=0x{_traceBufferUserAddress - address:X}");
    }

    // SHARPEMU_METAL_V2_DUMP_BUFFERS=<hash>[,<hash>...]: what one program's scalar and
    // storage buffers actually resolve to. A translated loop whose trip count comes out
    // of a constant buffer is only as right as the descriptor behind it, and the listing
    // alone cannot say whether the dword it loads is the guest's count or a stale window.
    private static readonly HashSet<ulong> _dumpBufferHashes = ParseDumpBufferHashes();
    private readonly Dictionary<(ulong Hash, int Buffer), int> _dumpedBufferCounts = new();
    // SHARPEMU_METAL_V2_DUMP_BUFFER_COUNT=<n>: reports per binding, for a program that
    // draws a whole HUD one quad batch after another.
    private static readonly int MaxBufferDumpsPerBinding =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_BUFFER_COUNT"), out var dumps) && dumps > 0
            ? dumps
            : 4;

    // How much of each buffer to print. The head alone says nothing about the matrix a
    // vertex program loads from the middle of a constant buffer.
    private static readonly int _dumpBufferBytes =
        int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_BUFFER_BYTES"), out var bytes) &&
        bytes is > 0 and <= 4096
            ? (bytes + 3) & ~3
            : 32;

    // SHARPEMU_METAL_V2_DUMP_BUFFER_BIN=<dir>: also writes each reported binding whole (up to
    // 64 MiB, as the CPU sees guest memory) to <dir>/<hash>-buf<index>-<n>.bin.
    private static readonly string? _dumpBufferBinDirectory =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_BUFFER_BIN");

    private static HashSet<ulong> ParseDumpBufferHashes() => ParseDumpBufferHashesFrom("SHARPEMU_METAL_V2_DUMP_BUFFERS");

    // SHARPEMU_METAL_V2_DUMP_BUFFER_AFTER=1 (with DUMP_BUFFER_BIN): each reported binding is written again once its
    // dispatch has run (<hash>-buf<index>-<n>-after.bin): the dispatch commits and the host waits for the GPU, so the
    // file holds what the GPU wrote, where the bind-time dump holds what the CPU saw before work still queued ran.
    private static readonly bool DumpBuffersAfterDispatch =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DUMP_BUFFER_AFTER") == "1";

    private readonly List<(ulong Hash, int Index, ulong Address, ulong Size, int Seen)> _buffersToDumpAfterDispatch = new();

    // After a dispatch whose bindings were noted for an after-dump: wait for the GPU, then write them.
    private void DumpBuffersAfterGpu()
    {
        if (_buffersToDumpAfterDispatch.Count == 0 || _dumpBufferBinDirectory is null)
        {
            return;
        }

        FlushAndWaitForGpu(MetalWaitReason.Other);
        Directory.CreateDirectory(_dumpBufferBinDirectory);
        foreach (var (hash, index, address, size, seen) in _buffersToDumpAfterDispatch)
        {
            var whole = new byte[(int)Math.Min(size, 64UL << 20)];
            if (_guestMemory.TryPeek(address, whole))
            {
                File.WriteAllBytes(Path.Combine(_dumpBufferBinDirectory, $"{hash:X16}-buf{index}-{seen}-after.bin"), whole);
            }
        }

        Console.Error.WriteLine(
            $"[METAL-V2][BUF] after-dispatch dump of 0x{_buffersToDumpAfterDispatch[0].Hash:X16}: {_buffersToDumpAfterDispatch.Count} binding(s), flip={Interlocked.Read(ref _flips)}");
        _buffersToDumpAfterDispatch.Clear();
    }

    // A comma-separated list of program hashes (hex, 0x optional) from an environment variable.
    private static HashSet<ulong> ParseDumpBufferHashesFrom(string variable)
    {
        var value = Environment.GetEnvironmentVariable(variable);
        var hashes = new HashSet<ulong>();
        if (string.IsNullOrWhiteSpace(value))
        {
            return hashes;
        }

        foreach (var part in value.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var text = part.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? part[2..] : part;
            if (ulong.TryParse(text, System.Globalization.NumberStyles.HexNumber,
                    System.Globalization.CultureInfo.InvariantCulture, out var hash))
            {
                hashes.Add(hash);
            }
        }

        return hashes;
    }

    /// <summary>
    /// The byte count the shader bounds a storage binding by: what the bound buffer
    /// holds, never more. A range too large for one window binds only its window prefix
    /// (and one too large to stage only the ring's cap), and the shader checks its
    /// accesses against this count, not the bound buffer's end; with the guest's whole
    /// size an access past the prefix would read and write whatever follows the window
    /// in the GPU address space. Past it a load reads zero and a store is dropped.
    /// </summary>
    internal static uint BoundBufferBytes(ulong size, in MetalGuestRange range) =>
        (uint)Math.Min(Math.Min(size, range.Size), uint.MaxValue);

    private void ReportBufferBinding(
        MetalStageBindings stage,
        int index,
        in BufferDescriptorWords descriptor,
        ulong requested,
        ulong size,
        in MetalGuestRange range)
    {
        var hash = stage.Program.Hash;
        // SHARPEMU_METAL_V2_DUMP_AFTER_SECONDS holds these back too, so a program the
        // menus also run reports the level's bindings rather than the title screen's.
        if (_dumpBufferHashes.Count == 0 || !_dumpBufferHashes.Contains(hash) || !DumpWindowOpen)
        {
            return;
        }

        // Under a dump trigger, the bindings of the dumped frame, beside its snapshots.
        if (_dumpTriggerPath is not null && !_dumpThisFlip)
        {
            return;
        }

        var key = (hash, index);
        _dumpedBufferCounts.TryGetValue(key, out var seen);
        if (seen >= MaxBufferDumpsPerBinding)
        {
            return;
        }

        _dumpedBufferCounts[key] = seen + 1;
        if (_dumpBufferBinDirectory is not null && DumpBuffersAfterDispatch)
        {
            _buffersToDumpAfterDispatch.Add((hash, index, descriptor.Address, size, seen));
        }

        if (_dumpBufferBinDirectory is not null)
        {
            var whole = new byte[(int)Math.Min(size, 64UL << 20)];
            if (_guestMemory.TryPeek(descriptor.Address, whole))
            {
                Directory.CreateDirectory(_dumpBufferBinDirectory);
                File.WriteAllBytes(Path.Combine(_dumpBufferBinDirectory, $"{hash:X16}-buf{index}-{seen}.bin"), whole);
            }
        }

        var count = (int)Math.Min((ulong)_dumpBufferBytes, Math.Max(size, 4));
        var host = new byte[count];
        var read = _guestMemory.TryPeek(descriptor.Address, host);
        var windowed = _guestMemory.ResolveWritable(descriptor.Address, size).IsValid;

        // What the shader will actually read: the bytes behind the pointer the argument
        // buffer carries. A window aliases guest memory, so the two agree; an upload ring
        // holds a copy taken when the binding was prepared, and a guest write after that
        // never reaches it. Printing both is the only way to tell those apart.
        var device = ReadDeviceBytes(range, count);

        Console.Error.WriteLine(string.Format(
            System.Globalization.CultureInfo.InvariantCulture,
            "[METAL-V2][BUF] flip={17} pending={18} hash=0x{0:X16} stage={1} buf={2} addr=0x{3:X16} stride={4} records={5} " +
            "fmt={6} req=0x{7:X} size=0x{8:X} window={9} resolved={10} read={11} " +
            "buffer=0x{12:X}+0x{13:X} same={14}\n  cpu={15}\n  gpu={16}",
            hash,
            stage.Program.Stage,
            index,
            descriptor.Address,
            descriptor.Stride,
            descriptor.RecordCount,
            descriptor.Format,
            requested,
            size,
            windowed,
            range.IsValid,
            read,
            range.Buffer,
            range.Offset,
            device is not null && host.AsSpan().SequenceEqual(device),
            DescribeDwords(host),
            device is null ? "private" : DescribeDwords(device),
            Interlocked.Read(ref _flips),
            PendingSerialHinted(descriptor.Address, size)));
    }

    /// <summary>The first bytes the GPU sees behind a resolved range, or null when the
    /// buffer has no host-visible contents.</summary>
    private static unsafe byte[]? ReadDeviceBytes(in MetalGuestRange range, int count)
    {
        if (!range.IsValid)
        {
            return null;
        }

        var contents = MetalNative.Send(range.Buffer, MetalNative.Selector("contents"));
        if (contents == 0)
        {
            return null;
        }

        return new ReadOnlySpan<byte>((byte*)contents + range.Offset, count).ToArray();
    }

    private static string DescribeDwords(ReadOnlySpan<byte> bytes)
    {
        var dwords = new System.Text.StringBuilder();
        for (var offset = 0; offset + 3 < bytes.Length; offset += sizeof(uint))
        {
            if (offset % 64 == 0)
            {
                dwords.Append(System.Globalization.CultureInfo.InvariantCulture, $"\n    +{offset:X3}:");
            }

            dwords.Append(
                System.Globalization.CultureInfo.InvariantCulture,
                $" {BinaryPrimitives.ReadUInt32LittleEndian(bytes[offset..]):X8}");
        }

        return dwords.ToString();
    }

    public void CommitBindings(GpuBindPoint bindPoint, in PipelineHandle pipeline, ReadOnlySpan<IPreparedBindings> stages)
    {
        ResourcesPreparedForTest?.Invoke();
        var committed = RequirePipelineEntry(in pipeline);
        if (bindPoint == GpuBindPoint.Graphics)
        {
            NoteJoinStages(stages);
            NoteBufferWordStages(stages);
            NoteVertexStores(stages);
        }
        else
        {
            _computeStage[0] = stages.Length != 0 ? stages[0] as MetalStageBindings : null;
            // The stage whose words BindPipeline(Compute) chooses this dispatch's state by.
            NoteBufferWordComputeStage(committed, stages);
        }

        Span<uint> pushData = stackalloc uint[(int)PushData.DwordCount];
        pushData.Clear();
        var hasPushData = false;
        // Thread limits the GPU writes (TryDispatchThreadsIndirect): their block is this
        // dispatch's own, neither found by content nor offered to later bindings.
        var gpuLimitsPushDword = -1;
        if (bindPoint == GpuBindPoint.Compute)
        {
            _threadLimitsTarget = default;
        }

        foreach (var prepared in stages)
        {
            var stage = (MetalStageBindings)prepared;
            var stageIndex = StageIndexOf(stage.Program.Stage);
            if ((bindPoint == GpuBindPoint.Graphics && stageIndex == StageCompute) ||
                (bindPoint == GpuBindPoint.Compute && stageIndex != StageCompute))
            {
                throw Fatal($"A stage does not belong to the bind point: stage={stage.Program.Stage} bindPoint={bindPoint}.");
            }

            WriteArgumentBuffer(stage, stageIndex);
            if (stageIndex == StageCompute)
            {
                NoteConstantReader(stage.Program);
            }

            var layout = stage.Program.Bindings!;
            if (layout.UsesPushData)
            {
                var shaderDwords = stage.Plan.ShaderDwords;
                stage.ShaderData.AsSpan(0, shaderDwords).CopyTo(pushData[(int)layout.PushDataStartDword..]);

                hasPushData = true;
                if (HasGpuThreadLimits(stage))
                {
                    gpuLimitsPushDword = (int)(layout.PushDataStartDword + layout.DispatchThreadLimitsDword);
                }
            }

            stage.Committed = true;
        }

        if (hasPushData)
        {
            PublishPushData(pushData, gpuLimitsPushDword);
        }

        CaptureBindingReplay(bindPoint, stages, gpuLimitsPushDword);
    }

    // The push-data block of the committed stages as one buffer range (_pushBuffer, _pushOffset): one this command
    // buffer already holds when its bytes are the same (ArgumentBufferReuse), else a new ring range. A dispatch whose
    // thread limits the GPU writes gets a range of its own. A replayed draw or dispatch publishes its block here too.
    private void PublishPushData(ReadOnlySpan<uint> pushData, int gpuLimitsPushDword)
    {
        var pushBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(pushData);
        MetalGuestRange range;
        if (gpuLimitsPushDword >= 0)
        {
            range = _guestMemory.Allocate(PushData.ByteSize, 256, out var span);
            pushBytes.CopyTo(span);
            _threadLimitsTarget = range with
            {
                Offset = range.Offset + ((ulong)gpuLimitsPushDword * sizeof(uint)),
                GpuAddress = range.GpuAddress + ((ulong)gpuLimitsPushDword * sizeof(uint)),
                Size = 3 * sizeof(uint),
            };
        }
        else if (ArgumentBufferReuse && _pushRegions.TryFind(pushBytes, _submissionSerial, out var found))
        {
            range = found;
        }
        else
        {
            range = _guestMemory.Allocate(PushData.ByteSize, 256, out var span);
            pushBytes.CopyTo(span);
            if (ArgumentBufferReuse)
            {
                _pushRegions.Add(span[..pushBytes.Length], _submissionSerial, in range);
            }
        }

        _pushBuffer = range.Buffer;
        _pushOffset = range.Offset;
        _hasPushData = true;
    }

    // The stage's Tier 2 argument buffer, mirroring the binding layout in descriptor order.
    private void WriteArgumentBuffer(MetalStageBindings stage, int stageIndex)
    {
        using var phaseScope = SharpEmu.Libs.VideoOut.RenderPhaseProfile.MeasureDetail(SharpEmu.Libs.VideoOut.RenderPhaseProfile.Phase.ArgumentBufferWrite);
        var plan = stage.Plan.Arguments;
        var argumentLayout = plan.Layout;
        var fields = plan.Fields;
        if (fields.Length == 0)
        {
            _stageArgumentValid[stageIndex] = false;
            return;
        }

        // Filled in host scratch first: a draw whose argument buffer comes out the same as one this
        // command buffer already wrote binds that range (ArgumentBufferReuse) instead of reserving,
        // clearing and filling a new one. Every side effect of the fill (the textures it names, the
        // tables it uploads, the device-address use) still happens on every draw.
        var argumentBytes = (int)Math.Max(argumentLayout.ByteSize, 16u);
        if (_argumentScratch.Length < argumentBytes)
        {
            _argumentScratch = new byte[Math.Max(argumentBytes, _argumentScratch.Length * 2)];
        }

        var argument = _argumentScratch.AsSpan(0, argumentBytes);
        argument.Clear();
        var imageCursor = 0;
        for (var fieldIndex = 0; fieldIndex < fields.Length; fieldIndex++)
        {
            var field = fields[fieldIndex];
            var span = argument.Slice((int)field.ByteOffset, (int)field.ByteSize);
            switch (field.FieldKind)
            {
                case MslArgumentFieldKind.BufferPointers:
                {
                    var pointers = BufferFieldCount(field, stage, sizeof(ulong), span.Length);
                    var addresses = MemoryMarshal.Cast<byte, ulong>(span)[..pointers];
                    var buffers = stage.Buffers.AsSpan(0, pointers);
                    for (var index = 0; index < addresses.Length; index++)
                    {
                        addresses[index] = buffers[index].GpuAddress;
                    }

                    break;
                }
                case MslArgumentFieldKind.BufferByteCounts:
                {
                    var counts = BufferFieldCount(field, stage, sizeof(uint), span.Length);
                    stage.BufferLengths.AsSpan(0, counts).CopyTo(MemoryMarshal.Cast<byte, uint>(span));
                    break;
                }
                case MslArgumentFieldKind.Textures:
                    WriteTextureField(
                        stage, field, plan.FieldResources[fieldIndex], plan.FieldMips[fieldIndex], span, ref imageCursor, stageIndex);
                    break;
                case MslArgumentFieldKind.Samplers:
                    // The layout lists only canonical samplers (equal descriptors share one
                    // element), so each element names the resource it binds.
                    var samplerResources = plan.FieldResources[fieldIndex];
                    for (var index = 0; index < field.Count; index++)
                    {
                        var resource = samplerResources is not null && index < samplerResources.Length
                            ? samplerResources[index]
                            : index;
                        if (resource >= stage.SamplerCount)
                        {
                            continue;
                        }

                        var sampler = stage.Samplers[resource];
                        if (sampler != 0)
                        {
                            BinaryPrimitives.WriteUInt64LittleEndian(
                                span[(index * sizeof(ulong))..],
                                stage.SamplerIds[resource]);
                        }
                    }

                    break;
                case MslArgumentFieldKind.Pointer:
                    BinaryPrimitives.WriteUInt64LittleEndian(span, PointerFieldValue(stage, field.Kind));
                    if (field.Kind == DescriptorBindingKind.DeviceAddressPageTable)
                    {
                        _stageUsesDeviceAddresses[stageIndex] = true;
                        _stagePointerTables[stageIndex] = _deviceAddressTableVersion;
                    }

                    break;
                case MslArgumentFieldKind.StepReport:
                    BinaryPrimitives.WriteUInt64LittleEndian(
                        span, StepReportAddress(stage.Plan, stage.Program.Hash, stageIndex));
                    break;
                case MslArgumentFieldKind.PairLocks:
                    // One table for every program, resident with the windows, so two programs
                    // reaching the same guest qword take the same lock.
                    BinaryPrimitives.WriteUInt64LittleEndian(span, _guestMemory.PairLockTableGpuAddress);
                    break;
                case MslArgumentFieldKind.BindlessHeapElements:
                    BinaryPrimitives.WriteUInt64LittleEndian(span, RequireHeapAddress(_heapElementsAddress, stage));
                    break;
                case MslArgumentFieldKind.BindlessHeapFeedback:
                    BinaryPrimitives.WriteUInt64LittleEndian(span, RequireHeapAddress(_heapFeedbackAddress, stage));
                    break;
                case MslArgumentFieldKind.CallFaults:
                    BinaryPrimitives.WriteUInt64LittleEndian(span, CallFaultsAddress());
                    break;
                case MslArgumentFieldKind.BindlessImageTables:
                    for (var index = 0; index < field.Count; index++)
                    {
                        if (index >= stage.BindlessTableAddresses.Length || stage.BindlessTableAddresses[index] == 0)
                        {
                            throw Fatal(
                                $"A bindless image table was not bound: slot={index} hash=0x{stage.Program.Hash:X16}.");
                        }

                        BinaryPrimitives.WriteUInt64LittleEndian(
                            span[(index * sizeof(ulong))..], stage.BindlessTableAddresses[index]);
                    }

                    break;
                default:
                    BinaryPrimitives.WriteUInt32LittleEndian(span, WordFieldValue(stage, field.Kind));
                    break;
            }
        }

        var range = ArgumentBufferReuse ? CommitArgumentBytes(stageIndex, argument) : WriteArgumentRange(argument, out _);
        _stageArgumentBuffers[stageIndex] = range.Buffer;
        _stageArgumentOffsets[stageIndex] = range.Offset;
        _stageArgumentValid[stageIndex] = true;
    }

    // The elements a buffer field fills: the bound buffers it has room for (little-endian host).
    private static int BufferFieldCount(MslArgumentField field, MetalStageBindings stage, int elementBytes, int spanBytes) =>
        Math.Min(Math.Min((int)Math.Min(field.Count, int.MaxValue), stage.BufferCount), spanBytes / elementBytes);

    // SHARPEMU_METAL_V2_ARGUMENT_REUSE=0 reserves and fills a ring range for every stage of every draw.
    private static readonly bool ArgumentBufferReuse =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_ARGUMENT_REUSE");

    private static readonly bool ArgumentReuseVerify =
        SharpEmu.ShaderCompiler.PerfSwitches.Verify("SHARPEMU_METAL_V2_ARGUMENT_REUSE");

    private byte[] _argumentScratch = new byte[512];

    // Four recent argument buffers per stage: draws alternate between a few materials.
    private readonly MetalRegionMemo[] _argumentRegions = CreateRegionMemos(StageCount, slots: 4);

    // The push-data block of a draw: the shader data of its stages, as one buffer.
    private readonly MetalRegionMemo _pushRegions = new(slots: 4);

    // The uploaded tables (flattened resource table, shader data) of every stage.
    private readonly MetalRegionMemo _uploadedTables = new(slots: 8);

    private static MetalRegionMemo[] CreateRegionMemos(int count, int slots)
    {
        var memos = new MetalRegionMemo[count];
        for (var index = 0; index < memos.Length; index++)
        {
            memos[index] = new MetalRegionMemo(slots);
        }

        return memos;
    }

    /// <summary>Argument buffers a draw bound from an earlier draw of its command buffer.</summary>
    internal long ArgumentBufferReuses => _argumentRegions.Sum(memo => memo.Hits) + _pushRegions.Hits;

    /// <summary>Argument buffers written to a new ring range.</summary>
    internal long ArgumentBufferWrites => _argumentRegions.Sum(memo => memo.Misses) + _pushRegions.Misses;

    private MetalGuestRange WriteArgumentRange(ReadOnlySpan<byte> bytes, out Span<byte> span)
    {
        var range = _guestMemory.Allocate((ulong)bytes.Length, 256, out span);
        bytes.CopyTo(span);
        span[bytes.Length..].Clear();
        return range;
    }

    private MetalGuestRange CommitArgumentBytes(int stageIndex, ReadOnlySpan<byte> bytes)
    {
        var memo = _argumentRegions[stageIndex];
        if (memo.TryFind(bytes, _submissionSerial, out var found))
        {
            if (ArgumentReuseVerify && !_guestMemory.RingSpan(in found).SequenceEqual(bytes))
            {
                throw Fatal($"A reused argument buffer no longer holds what the draw wrote: stage={stageIndex}.");
            }

            return found;
        }

        var range = WriteArgumentRange(bytes, out var written);
        memo.Add(written[..bytes.Length], _submissionSerial, in range);
        return range;
    }

    // A binding lists one resource index per declared element; a dynamic-mip storage
    // image lists the same index once per mip, and each occurrence takes its own view.
    private void WriteTextureField(
        MetalStageBindings stage,
        MslArgumentField field,
        int[]? bindingResources,
        int[]? bindingMips,
        Span<byte> span,
        ref int imageCursor,
        int stageIndex)
    {
        for (var index = 0; index < field.Count; index++)
        {
            var resource = bindingResources is not null && index < bindingResources.Length
                ? bindingResources[index]
                : imageCursor + index;
            if (resource < 0 || resource >= stage.ImageCount)
            {
                continue;
            }

            var mip = bindingMips is not null && index < bindingMips.Length ? bindingMips[index] : 0;
            var texture = stage.Textures[resource];
            var textureId = stage.TextureIds[resource];
            if (mip > 0)
            {
                if (stage.MipTextures[resource] is not { } mipTextures || mip > mipTextures.Length)
                {
                    throw Fatal(
                        $"A storage image element has no view of its mip: image={resource} mip={mip} " +
                        $"hash=0x{stage.Program.Hash:X16}.");
                }

                texture = mipTextures[mip - 1];
                textureId = stage.MipTextureIds[resource]![mip - 1];
            }

            if (texture == 0)
            {
                continue;
            }

            var dummy = TinyPassDummyTexture(texture, resource);
            if (dummy != 0)
            {
                _tinyPassDummies++;
                BinaryPrimitives.WriteUInt64LittleEndian(
                    span[(index * sizeof(ulong))..], MetalNative.SendGpuResourceId(dummy, SelGpuResourceId));
                NoteUsedResource(dummy, Mtl.ResourceUsageRead);
                continue;
            }

            BinaryPrimitives.WriteUInt64LittleEndian(
                span[(index * sizeof(ulong))..], textureId);
            var usage = Mtl.ResourceUsageRead | (stage.IsStorage[resource] ? Mtl.ResourceUsageWrite : 0);
            NoteUsedResource(texture, usage);
        }

        _ = stageIndex;
        imageCursor += (int)field.Count;
    }

    // Under SHARPEMU_METAL_V2_TRACE_INDIRECT_DISPATCH, the scalar words a traced program reads from
    // its flattened table: what the host evaluated from guest memory when it bound the program.
    private int _tracedFlattenedTables;
    private long _flattenedTableBinds;

    private void TraceFlattenedTable(MetalStageBindings stage)
    {
        if (_traceIndirectDispatchHashes.Count == 0 || stage.Program is not { } program ||
            !_traceIndirectDispatchHashes.Contains(program.Hash) || _tracedFlattenedTables >= 40 ||
            _flattenedTableBinds++ % 50 != 0)
        {
            return;
        }

        _tracedFlattenedTables++;
        var words = stage.StageResources.Resources.FlattenedResourceTable;
        Console.Error.WriteLine(
            $"[METAL-V2][INDIRECT-DISPATCH] table hash=0x{program.Hash:X16} words={words.Length} " +
            string.Join(",", words.Select(word => word.ToString("X", System.Globalization.CultureInfo.InvariantCulture))));
    }

    private ulong PointerFieldValue(MetalStageBindings stage, DescriptorBindingKind kind)
    {
        switch (kind)
        {
            case DescriptorBindingKind.GlobalDataShare:
                return MetalNative.SendGpuAddress(_guestMemory.GdsBuffer, SelGpuAddress);
            case DescriptorBindingKind.DeviceAddressPageTable:
                return UploadDeviceAddressTable();
            case DescriptorBindingKind.FaultBuffer:
                // The fault-bitmap words stay at zero (WordFieldValue); the buffer takes the
                // reach feedback instead, which also takes the single-copy trap's reports.
                return DeviceAddressReachEnabled || _singleCopy is not null
                    ? ReachFeedbackAddress()
                    : MetalNative.SendGpuAddress(_guestMemory.NullBuffer, SelGpuAddress);
            case DescriptorBindingKind.FlattenedResourceTable:
                TraceFlattenedTable(stage);
                return UploadFlattenedTable(stage.StageResources.Resources.FlattenedResourceTable, stage.Program.FlattenedTableMinimumWords);
            case DescriptorBindingKind.ShaderData:
                if (HasGpuThreadLimits(stage) && !stage.Program.Bindings!.UsesPushData)
                {
                    return UploadShaderDataForGpuLimits(stage);
                }

                return UploadDwords(stage.ShaderData.AsSpan(0, stage.Plan.ShaderDwords));
            case DescriptorBindingKind.MipStatistics:
                return LodStatisticsAddress();
            case DescriptorBindingKind.CallRecords:
                return UploadDwords(stage.CallRecordWords);
            case DescriptorBindingKind.CallMarks:
                return CallMarksAddress();
            case DescriptorBindingKind.LocalDataShareSpill:
                return LocalDataShareSpillAddress();
            default:
                throw Fatal($"The argument layout has a pointer field of an unknown kind: kind={kind}.");
        }
    }

    private uint WordFieldValue(MetalStageBindings stage, DescriptorBindingKind kind) => kind switch
    {
        DescriptorBindingKind.GlobalDataShare => (uint)MetalGuestMemory.GdsBytes,
        DescriptorBindingKind.DeviceAddressPageTable => _deviceAddressEntryCount | MetalDeviceAddressIndex.IndexedFlag,
        DescriptorBindingKind.FaultBuffer => 0,
        DescriptorBindingKind.FlattenedResourceTable =>
            (uint)stage.StageResources.Resources.FlattenedResourceTable.Length,
        DescriptorBindingKind.ShaderData => (uint)stage.Plan.ShaderDwords,
        DescriptorBindingKind.CallRecords => (uint)stage.CallRecordWords.Length,
        _ => throw Fatal($"The argument layout has a word field of an unknown kind: kind={kind}."),
    };

    private const int MaxAddressRanges = (int)Gen5MslTranslator.MaxAddressRangeCount;
    private long _deviceAddressSpanVersion = long.MinValue;

    private long _deviceAddressWrites;

    /// <summary>How many bound stages could store through the device-address page table.</summary>
    internal long DeviceAddressWrites => _deviceAddressWrites;

    private ulong _deviceAddressTable;
    private uint _deviceAddressEntryCount;
    private ulong _deviceAddressTableSerial;
    private readonly MetalDeviceAddressTable _deviceAddressTableBuilder = new();
    // Names the table at _deviceAddressTable, whose address may have held another one before.
    private ulong _deviceAddressTableVersion;
    private MetalDeviceAddressTableVersions? _deviceAddressTableVersions;
    private bool _deviceAddressTableKept;
    private MetalFlatAddressTable? _flatAddressTable;

    private void HoldPreparedDeviceAddressTable()
    {
        if (_preparation is not null && _submissionSerial != _preparationSerial)
        {
            _deviceAddressTableVersions?.HoldSince(_preparationSerial, _submissionSerial);
            _flatAddressTable?.HoldSince(_preparationSerial, _submissionSerial);
        }
    }

    /// <summary>
    /// The sorted range table the shader binary-searches (<see cref="MetalDeviceAddressTable"/>),
    /// written once per submission: its runs change only when the mapped spans do, its
    /// entries when the windows are cut differently, its reach flags with the submission's
    /// named windows.
    /// </summary>
    private ulong UploadDeviceAddressTable()
    {
        // The table is the registry's mapped spans. Without a registry it would be empty,
        // and every load through a raw guest pointer would read zero and every store and
        // atomic would be dropped without a word.
        var gpuMemory = SharpEmu.HLE.GpuMemory.GuestGpuMemoryHook.Current ??
            throw Fatal("A device-address program needs the guest GPU memory registry to build its page table.");
        var spanVersion = gpuMemory.SpanVersion;
        // One table per command buffer, unless the mapped spans moved since it was built: a mapping added while the
        // buffer is open (a new mapping does not drain the GPU) must reach the dispatches recorded after it, or their
        // lookups find no entry, loads read zero and stores are dropped. The new table is a new allocation, so the
        // dispatches already recorded keep reading the one they were given.
        if (_deviceAddressTable != 0 && _deviceAddressTableSerial == _submissionSerial &&
            spanVersion == _deviceAddressSpanVersion)
        {
            return _deviceAddressTable;
        }

        // A draw prepared in a submission a commit ended meanwhile is encoded in this one, with the kept table it was given.
        HoldPreparedDeviceAddressTable();
        if (spanVersion != _deviceAddressSpanVersion)
        {
            RebuildDeviceAddressEntries(gpuMemory);
            _deviceAddressSpanVersion = spanVersion;
        }
        else if (_deviceAddressTableBuilder.PartitionVersion != _guestMemory.PartitionVersion ||
            _deviceAddressTableBuilder.TrapVersion != _guestMemory.TrapVersion)
        {
            _deviceAddressTableBuilder.Recut(_guestMemory);
        }

        BeginDeviceAddressReach();
        CheckDeadPieces(gpuMemory);
        var table = _deviceAddressTableBuilder;
        if (_singleCopy is { } singleCopy)
        {
            // Trap cuts take entries: arming waits while a quarter of the table is all that is left.
            singleCopy.ArmingPaused = table.Count >= MaxAddressRanges - (MaxAddressRanges / 4);
            if (table.TrapOverflowed)
            {
                // No entry could be flagged: nothing released may stay a hole.
                singleCopy.NoteDeviceAddressUse(late: true, "the device-address table has no room for the trap cuts");
            }
        }
        var namedWindows = DeviceAddressReachEnabled ? _deviceAddressNamedWindows : null;
        if (MetalFlatAddressTable.Enabled)
        {
            // SHARPEMU_MSL_FLAT_ADDRESSES: the shaders look addresses up in a flat table, which is kept while it stands.
            var flat = _flatAddressTable ??= new MetalFlatAddressTable(_guestMemory, Reach.FlatFeedback);
            var version = flat.Version;
            _deviceAddressTable = flat.Take(table, namedWindows, _submissionSerial, CompletedSerial);
            _deviceAddressTableVersion += flat.Version != version ? 1UL : 0;
            _deviceAddressEntryCount = (uint)table.Count;
            _deviceAddressTableSerial = _submissionSerial;
            return _deviceAddressTable;
        }

        // SHARPEMU_METAL_V2_DA_FINE_INDEX: a table that stands gets a fine index and is kept; until then, or with 0, every
        // submission has its own copy with a coarse one.
        var fineIndex = SharpEmu.HLE.Diagnostics.LiveSwitches.DeviceAddressFineIndex.Value;
        var before = _deviceAddressTableVersions?.Version ?? 0;
        if (fineIndex != 0 && (_deviceAddressTableVersions ??= new MetalDeviceAddressTableVersions(_guestMemory)).TryTake(
            table, namedWindows, _submissionSerial, CompletedSerial, verify: fineIndex == 2, out var kept))
        {
            _deviceAddressTable = kept;
            _deviceAddressTableVersion += _deviceAddressTableVersions.Version != before || !_deviceAddressTableKept ? 1UL : 0;
            _deviceAddressTableKept = true;
        }
        else
        {
            var range = _guestMemory.Allocate((ulong)table.ByteSize, 256, out var span);
            WriteDeviceAddressTable(table, span, namedWindows);
            _deviceAddressTable = range.GpuAddress;
            _deviceAddressTableVersion++;
            _deviceAddressTableKept = false;
        }

        _deviceAddressEntryCount = (uint)table.Count;
        _deviceAddressTableSerial = _submissionSerial;
        return _deviceAddressTable;
    }

    // SHARPEMU_METAL_V2_DEVICE_ADDRESS_TABLE_MEMO (on unless "0"): the table a submission uploads is the bytes the last
    // one wrote, copied, while the table's entries (MetalDeviceAddressTable.Generation) and the named windows that flag
    // them are the same; Write runs again only when one of them moved. Demon's Souls writes it ~25 times a frame,
    // almost always unchanged.
    internal bool DeviceAddressTableMemo { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_METAL_V2_DEVICE_ADDRESS_TABLE_MEMO") != "0";

    private readonly MetalDeviceAddressTableMemo _deviceAddressTableMemo = new();

    private void WriteDeviceAddressTable(MetalDeviceAddressTable table, Span<byte> span, MetalWindowSet? namedWindows) =>
        _deviceAddressTableMemo.Write(table, span, namedWindows, DeviceAddressTableMemo);

    private int _deviceAddressGranulesLogged = -1;

    // Each guest span becomes the fewest runs that cover it inside one granule and one
    // window. A span whose backing is not contiguous (fragmented flexible memory) or crosses
    // a granule or window edge splits into several entries; pages with no window are left
    // out, never copied.
    private void RebuildDeviceAddressEntries(SharpEmu.HLE.GpuMemory.GuestGpuMemory gpuMemory)
    {
        var table = _deviceAddressTableBuilder;
        table.Rebuild(_guestMemory, gpuMemory.ForEachSpan, MaxAddressRanges);
        MetalGpuReferenceCensus.SetDeviceAddressSpans(table.Entries.Select(entry =>
            (entry.FirstPage << DeviceAddressPaging.PageBits, entry.PageCount << DeviceAddressPaging.PageBits)));
        // The granules the table spans are what an encoder running a device-address program
        // would name without the reach set; say when that set grows so a wired-memory jump can
        // be read against it.
        var granules = table.Granules.Count;
        if (granules != _deviceAddressGranulesLogged)
        {
            _deviceAddressGranulesLogged = granules;
            Console.Error.WriteLine(
                $"[METAL-V2][INFO] device-address table: spans={table.SpanCount} entries={table.Count} " +
                $"span_mb={table.SpanBytes / (1024 * 1024)} granules={granules} " +
                $"granule_mb={_guestMemory.GranuleBytes >> 20} " +
                $"granule_span_mb={_guestMemory.GranuleSetBytes(table.Granules) / (1024 * 1024)} " +
                $"windows={table.Windows.Count} window_span_mb={_guestMemory.WindowSetBytes(table.Windows) / (1024 * 1024)}");
        }
    }

    /// <summary>Adds one run to a table; see <see cref="MetalDeviceAddressTable.AddEntry"/>.</summary>
    internal static void AddDeviceAddressEntry(
        List<(ulong FirstPage, ulong PageCount, ulong Base)> entries,
        (ulong FirstPage, ulong PageCount, ulong Base) entry,
        int spanCount) =>
        MetalDeviceAddressTable.AddEntry(entries, entry, spanCount, MaxAddressRanges);

    // The program reads the table's fixed slots below minimumWords without a bounds check
    // (Gen5MslCodegenOptions.ConstantTableSlots), so a shorter table goes up zero-padded:
    // those slots read the 0 the check gave. The padded words are part of the reuse key.
    // The padded copy is written whole (the table, then a zero tail), so its stack memory is not zeroed first.
    [System.Runtime.CompilerServices.SkipLocalsInit]
    private ulong UploadFlattenedTable(uint[] table, uint minimumWords)
    {
        if ((uint)table.Length >= minimumWords)
        {
            return UploadDwords(table);
        }

        Span<uint> padded = minimumWords <= 1024 ? stackalloc uint[(int)minimumWords] : new uint[minimumWords];
        table.CopyTo(padded);
        padded[table.Length..].Clear();
        return UploadDwords(padded);
    }

    // A compute stage whose thread limits the GPU writes (DispatchThreadLimits.FromIndirectArguments).
    private static bool HasGpuThreadLimits(MetalStageBindings stage) =>
        stage.Program.Stage == ShaderStageKind.Compute &&
        stage.Program.Bindings is { UsesDispatchThreadLimits: true } &&
        stage.StageResources.ThreadLimits is { FromIndirectArguments: true };

    // The shader-data block of such a stage: a region of its own, whose limits the GPU writes.
    private ulong UploadShaderDataForGpuLimits(MetalStageBindings stage)
    {
        var layout = stage.Program.Bindings!;
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(
            stage.ShaderData.AsSpan(0, (int)layout.ShaderDataDwordCount));
        var range = _guestMemory.Allocate((ulong)Math.Max(bytes.Length, 16), 256, out var span);
        bytes.CopyTo(span);
        span[bytes.Length..].Clear();
        _threadLimitsTarget = range with
        {
            Offset = range.Offset + ((ulong)layout.DispatchThreadLimitsDword * sizeof(uint)),
            GpuAddress = range.GpuAddress + ((ulong)layout.DispatchThreadLimitsDword * sizeof(uint)),
            Size = 3 * sizeof(uint),
        };
        return range.GpuAddress;
    }

    private ulong UploadDwords(ReadOnlySpan<uint> words)
    {
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(words);
        if (ArgumentBufferReuse && _uploadedTables.TryFind(bytes, _submissionSerial, out var found))
        {
            return found.GpuAddress;
        }

        // The range is the table's bytes and a zero tail up to the 16-byte minimum, each written once.
        var range = _guestMemory.Allocate((ulong)Math.Max(bytes.Length, 16), 256, out var span);
        bytes.CopyTo(span);
        span[bytes.Length..].Clear();
        if (ArgumentBufferReuse)
        {
            _uploadedTables.Add(span[..bytes.Length], _submissionSerial, in range);
        }

        return range.GpuAddress;
    }

    private void RememberPlanInstance(BindingLayout layout, ArgumentPlan plan)
    {
        // Bounded: layouts of programs since evicted would otherwise stay reachable.
        if (_argumentPlansByInstance.Count >= 8192)
        {
            _argumentPlansByInstance.Clear();
        }

        _argumentPlansByInstance[layout] = plan;
    }

    private ArgumentPlan ArgumentPlanOf(BindingLayout layout)
    {
        if (_argumentPlansByInstance.TryGetValue(layout, out var known))
        {
            return known;
        }

        if (_argumentLayouts.TryGetValue(layout, out var found))
        {
            RememberPlanInstance(layout, found);
            return found;
        }

        var built = Gen5MslArgumentLayout.Build(layout);
        var fieldResources = new int[]?[built.Fields.Count];
        var fieldMips = new int[]?[built.Fields.Count];
        for (var index = 0; index < fieldResources.Length; index++)
        {
            var field = built.Fields[index];
            IReadOnlyList<uint>? resources = field.FieldKind switch
            {
                MslArgumentFieldKind.Textures => layout.Find(field.Kind)?.Resources,
                MslArgumentFieldKind.Samplers => layout.Find(DescriptorBindingKind.Samplers)?.Resources,
                _ => null,
            };
            if (resources is null)
            {
                continue;
            }

            var converted = new int[resources.Count];
            for (var item = 0; item < converted.Length; item++)
            {
                converted[item] = (int)resources[item];
            }

            fieldResources[index] = converted;
            if (field.FieldKind == MslArgumentFieldKind.Textures)
            {
                fieldMips[index] = ElementMips(resources);
            }
        }

        var plan = new ArgumentPlan(built, fieldResources, fieldMips);
        _argumentLayouts[layout] = plan;
        RememberPlanInstance(layout, plan);
        return plan;
    }

    private void ResetUsedResources()
    {
        _usedResourceCount = 0;
        if (++_usedResourceEpoch == 0)
        {
            Array.Clear(_usedResourceStamps);
            _usedResourceEpoch = 1;
        }
    }

    // Each resource once, in first-use order, with the union of its usages.
    internal void NoteUsedResource(nint resource, nuint usage)
    {
        var slots = _usedResourceSlots;
        var stamps = _usedResourceStamps;
        var mask = slots.Length - 1;
        var slot = UsedResourceHash(resource) & mask;
        while (stamps[slot] == _usedResourceEpoch)
        {
            var position = slots[slot] - 1;
            if (_usedResources[position] == resource)
            {
                _usedResourceUsage[position] |= usage;
                return;
            }

            slot = (slot + 1) & mask;
        }

        if (_usedResourceCount == _usedResources.Length)
        {
            Array.Resize(ref _usedResources, _usedResources.Length * 2);
            Array.Resize(ref _usedResourceUsage, _usedResourceUsage.Length * 2);
        }

        _usedResources[_usedResourceCount] = resource;
        _usedResourceUsage[_usedResourceCount] = usage;
        _usedResourceCount++;
        stamps[slot] = _usedResourceEpoch;
        slots[slot] = _usedResourceCount;
        // At most half full, so a probe always reaches a free slot.
        if (_usedResourceCount * 2 > slots.Length)
        {
            GrowUsedResourceIndex();
        }
    }

    private static int UsedResourceHash(nint resource) =>
        (int)(((ulong)resource * 0x9E3779B97F4A7C15UL) >> 33);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void GrowUsedResourceIndex()
    {
        _usedResourceSlots = new int[_usedResourceSlots.Length * 2];
        _usedResourceStamps = new uint[_usedResourceSlots.Length];
        var mask = _usedResourceSlots.Length - 1;
        for (var position = 0; position < _usedResourceCount; position++)
        {
            var slot = UsedResourceHash(_usedResources[position]) & mask;
            while (_usedResourceStamps[slot] == _usedResourceEpoch)
            {
                slot = (slot + 1) & mask;
            }

            _usedResourceStamps[slot] = _usedResourceEpoch;
            _usedResourceSlots[slot] = position + 1;
        }
    }

    // Argument-buffer references are indirect, so the encoder is told which textures
    // the draw touches. The guest windows live in the residency set instead.
    private void ApplyStageBindings(bool graphics)
    {
        CheckPreparationSubmission(graphics);
        if (!graphics && _labelStagedPending.Count != 0)
        {
            // Every compute dispatch path fills them first (EncodeStagedLabelReads); one that does not would read the ring.
            throw Fatal("A dispatch binds staged label reads that were never filled.");
        }

        if (graphics)
        {
            // A mesh pipeline has no vertex stage: the primitive shader's resources
            // bind to the mesh stage, and so does the residency of the windows it
            // fetches its own attributes through.
            var meshStage = _pendingGraphicsPipeline?.Mesh is not null;
            var stages = meshStage
                ? Mtl.RenderStageMesh | Mtl.RenderStageFragment
                : Mtl.RenderStageVertex | Mtl.RenderStageFragment;
            BindStageBuffers(_renderEncoder, StageVertex, meshStage ? MetalStage.Mesh : MetalStage.Vertex);
            BindStageBuffers(_renderEncoder, StageFragment, MetalStage.Fragment);
            NameSubmissionResidents(_renderEncoder, stages, ResidentMarkGraphics);

            for (var index = 0; index < _usedResourceCount; index++)
            {
                if (TryNoteResident(_usedResources[index], _usedResourceUsage[index], stages))
                {
                    _renderEncoder.UseResource(_usedResources[index], _usedResourceUsage[index], stages);
                }
            }

            if (_stageUsesDeviceAddresses[StageVertex] || _stageUsesDeviceAddresses[StageFragment])
            {
                NameDeviceAddressWindows(_renderEncoder, stages);
            }

            DeclareBindlessImages(_renderEncoder, graphics: true, stages);
            return;
        }

        BindStageBuffers(_computeEncoder, StageCompute, MetalStage.Compute);
        NameSubmissionResidents(_computeEncoder, stages: 0, ResidentMarkCompute);

        for (var index = 0; index < _usedResourceCount; index++)
        {
            if (TryNoteResident(_usedResources[index], _usedResourceUsage[index], stages: 0))
            {
                _computeEncoder.UseResource(_usedResources[index], _usedResourceUsage[index]);
            }
        }

        if (_stageUsesDeviceAddresses[StageCompute])
        {
            NameDeviceAddressWindows(_computeEncoder, stages: 0);
        }

        DeclareBindlessImages(_computeEncoder, graphics: false, stages: 0);
    }

    // -useResource: is encoder state, not draw state: a resource named once stays
    // resident for the rest of the encoder. Naming every window and every texture
    // again on every draw was four to a dozen message sends per draw for nothing.
    private nint[] _encoderResidentResources = new nint[64];
    private nuint[] _encoderResidentUsage = new nuint[64];
    private nuint[] _encoderResidentStages = new nuint[64];
    private int _encoderResidentCount;
    // The resources' positions by hash, open addressing, at most half full: a slot is live when its stamp is the
    // current one (moved with every encoder), so a new encoder starts empty without a clear. Looked up for every used
    // resource of every draw.
    private int[] _encoderResidentSlots = new int[128];
    private long[] _encoderResidentSlotStamps = new long[128];
    private long _encoderResidentStamp = 1;
    private long _residencyCallsSkipped;
    // Resources an encoder was told (not skipped), and compute encoders opened: what re-declaring the submission's
    // residents to every new compute encoder costs (the WAITS line's residency_named and compute_encoders).
    private long _residencyCallsNamed;
    private long _computeEncodersOpened;

    private void ForgetResidentResources()
    {
        _encoderEpoch++;
        _encoderResidentStamp++;
        _encoderResidentCount = 0;
    }

    /// <summary>How many -useResource: calls the encoder cache skipped.</summary>
    public long TakeSkippedResidencyCalls() => Interlocked.Exchange(ref _residencyCallsSkipped, 0);

    private string TakeResidencyNameCounters() =>
        $" residency_named={Interlocked.Exchange(ref _residencyCallsNamed, 0)} compute_encoders={Interlocked.Exchange(ref _computeEncodersOpened, 0)}" +
        $" residency=[mode={_guestMemory.Residency} named_submission={Interlocked.Exchange(ref _namedSubmissionResidents, 0)}" +
        $" named_device_address={Interlocked.Exchange(ref _namedDeviceAddressWindows, 0)} {_guestMemory.TakeResidencyCounters()}]";

    // Buffers of the submission's resident list and of the device-address windows handed to Metal, per encoder
    // (useResources) or per command buffer (its residency set): the two lists the residency rule is about.
    private long _namedSubmissionResidents;
    private long _namedDeviceAddressWindows;

    /// <summary>Buffers of the submission list and of the device-address windows named so far (tests; not reset).</summary>
    internal (long Submission, long DeviceAddress) ResidencyNamedTotals =>
        (Volatile.Read(ref _namedSubmissionTotal), Volatile.Read(ref _namedDeviceAddressTotal));

    private long _namedSubmissionTotal;
    private long _namedDeviceAddressTotal;

    // A device-address program can dereference any mapped guest page, so the encoder that
    // runs one names the windows the address table spans, whether or not anything resolved
    // a range through them - or, with the reach profile, those holding the granules the
    // title's programs are known to reach. Only that encoder: the rest of the submission
    // names the windows its own bindings resolved.
    private void NameDeviceAddressWindows(MetalEncoder encoder, nuint stages)
    {
        // The named windows are settled with the submission's table; a program bound
        // without one (nothing read the table field) still names this submission's set.
        if (_deviceAddressTableSerial != _submissionSerial)
        {
            UploadDeviceAddressTable();
        }

        var named = DeviceAddressNamedWindows();
        if (SharpEmu.Logging.MemoryTelemetry.Enabled)
        {
            _commandBufferReachWindows.UnionWith(named);
        }

        if (DeviceAddressBufferReuse)
            _deviceAddressBufferReuses++;
        else
            ResolveDeviceAddressBuffers();

        NameDeviceAddressBuffers(
            encoder, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_deviceAddressBuffers), _deviceAddressBuffersVersion, stages);
    }

    // The device-address windows (a list that is one set while its version holds) named for an encoder that runs a
    // device-address program: in the command buffer's set once per command buffer and version, or on the encoder.
    private void NameDeviceAddressBuffers(MetalEncoder encoder, ReadOnlySpan<nint> buffers, long version, nuint stages)
    {
        if (_guestMemory.NamesWindowsPerCommandBuffer)
        {
            // Once per command buffer and list version, for every encoder and stage of it.
            ref var submissionMark = ref _residentMarks[ResidentMarkDeviceAddressSubmission];
            if (ResidentWatermark && submissionMark.Matches((long)_submissionSerial, version, 0))
            {
                _residentWalksSkipped++;
                return;
            }

            _guestMemory.NameDeviceAddressWindowsForCommandBuffer(buffers);
            _namedDeviceAddressWindows += buffers.Length;
            _namedDeviceAddressTotal += buffers.Length;
            submissionMark = new ResidentMark((long)_submissionSerial, version, 0);
            return;
        }

        ref var mark = ref _residentMarks[ResidentMarkDeviceAddress];
        if (ResidentWatermark && mark.Matches(_encoderEpoch, version, stages))
        {
            _residentWalksSkipped++;
            return;
        }

        var namedWindows = NameResidentBuffers(encoder, buffers, stages);
        _namedDeviceAddressWindows += namedWindows;
        _namedDeviceAddressTotal += namedWindows;
        mark = new ResidentMark(_encoderEpoch, version, stages);
    }

    // BeginDeviceAddressReach pins the table's window cuts for this submission.
    // Resolve their buffers there once; encoder residency still accounts for every stage.
    private static readonly bool DeviceAddressBufferReuse =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_DA_BUFFER_REUSE");
    private long _deviceAddressBufferBuilds;
    private long _deviceAddressBufferReuses;
    private long _deviceAddressBufferLookups;
    private readonly List<nint> _deviceAddressBuffers = new();

    private void ResolveDeviceAddressBuffers()
    {
        _deviceAddressBufferBuilds++;
        _deviceAddressBuffersVersion++;
        _deviceAddressBuffers.Clear();
        foreach (var id in DeviceAddressNamedWindows())
        {
            _deviceAddressBufferLookups++;
            var buffer = _guestMemory.WindowBuffer(id);
            if (buffer != 0)
                _deviceAddressBuffers.Add(buffer);
        }
    }

    private long _deviceAddressBuffersVersion;

    /// <summary>
    /// Names a device-address window list on the open render encoder, as a draw of a device-address program names the
    /// table's windows (tests: building the table needs the process-wide guest GPU memory registry).
    /// </summary>
    internal void NameDeviceAddressBuffersOnRenderEncoder(nint[] buffers, long version) =>
        NameDeviceAddressBuffers(_renderEncoder, buffers, version, Mtl.RenderStageVertex | Mtl.RenderStageFragment);

    // What an encoder was last told about a list of buffers: the list is the same set while its
    // version holds, and a name sticks to the encoder for its life, so a draw that finds the
    // encoder, the version and the stages unchanged has nothing to name and need not walk the
    // list (one dictionary probe per window per draw otherwise). SHARPEMU_METAL_V2_RESIDENT_WATERMARK=0
    // walks it every draw.
    private static readonly bool ResidentWatermark =
        SharpEmu.ShaderCompiler.PerfSwitches.Enabled("SHARPEMU_METAL_V2_RESIDENT_WATERMARK");

    private const int ResidentMarkGraphics = 0;
    private const int ResidentMarkCompute = 1;
    private const int ResidentMarkDeviceAddress = 2;
    // The same two lists named in the command buffer's residency set: marks keyed by the submission serial.
    private const int ResidentMarkSubmission = 3;
    private const int ResidentMarkDeviceAddressSubmission = 4;

    // Count: how many of the list's buffers the encoder has been told, for a list that only grows while its version holds.
    private readonly record struct ResidentMark(long Epoch, long Version, nuint Stages, int Count = 0)
    {
        public bool Matches(long epoch, long version, nuint stages) =>
            Epoch == epoch && Version == version && Stages == stages;
    }

    private readonly ResidentMark[] _residentMarks = new ResidentMark[5]
    {
        new(-1, -1, 0), new(-1, -1, 0), new(-1, -1, 0), new(-1, -1, 0), new(-1, -1, 0),
    };
    private long _residentWalksSkipped;

    /// <summary>Per-draw walks of a resident list that the encoder watermark skipped.</summary>
    internal long ResidentWalksSkipped => Volatile.Read(ref _residentWalksSkipped);

    // The submission's window and ring buffers, named on the encoder once per change of the list.
    private void NameSubmissionResidents(MetalEncoder encoder, nuint stages, int markIndex)
    {
        var buffers = _guestMemory.ResidentBuffers;
        var version = _guestMemory.ResidentVersion;
        if (_guestMemory.NamesWindowsPerCommandBuffer)
        {
            NameSubmissionResidentsForCommandBuffer(buffers, version);
            return;
        }

        ref var mark = ref _residentMarks[markIndex];
        var named = 0;
        if (ResidentWatermark && mark.Matches(_encoderEpoch, version, stages) && mark.Count <= buffers.Length)
        {
            if (mark.Count == buffers.Length)
            {
                _residentWalksSkipped++;
                return;
            }

            // Windows touched since the last draw were added to the end: name those, not every one again.
            named = mark.Count;
        }

        var namedResidents = NameResidentBuffers(encoder, buffers[named..], stages);
        _namedSubmissionResidents += namedResidents;
        _namedSubmissionTotal += namedResidents;
        mark = new ResidentMark(_encoderEpoch, version, stages, buffers.Length);
    }

    // The list goes into the command buffer's residency set once: what any encoder of it would have named, for all of
    // them. While the list's version holds it only grows at its end, so only the new tail is added.
    private void NameSubmissionResidentsForCommandBuffer(ReadOnlySpan<nint> buffers, long version)
    {
        ref var mark = ref _residentMarks[ResidentMarkSubmission];
        var named = 0;
        if (ResidentWatermark && mark.Matches((long)_submissionSerial, version, 0) && mark.Count <= buffers.Length)
        {
            if (mark.Count == buffers.Length)
            {
                _residentWalksSkipped++;
                return;
            }

            named = mark.Count;
        }

        _guestMemory.NameForCommandBuffer(buffers[named..]);
        _namedSubmissionResidents += buffers.Length - named;
        _namedSubmissionTotal += buffers.Length - named;
        mark = new ResidentMark((long)_submissionSerial, version, 0, buffers.Length);
    }

    private nint[] _useResourcesScratch = new nint[64];

    // Names guest windows and resident shared buffers read-write on an encoder, those it has
    // not named yet in one -useResources: message: with granule-sized windows an encoder can name
    // a few hundred buffers, and one message per buffer was most of what that cost.
    private unsafe int NameResidentBuffers(MetalEncoder encoder, ReadOnlySpan<nint> buffers, nuint stages)
    {
        const nuint usage = Mtl.ResourceUsageRead | Mtl.ResourceUsageWrite;
        var count = 0;
        foreach (var buffer in buffers)
        {
            if (!TryNoteResident(buffer, usage, stages))
            {
                continue;
            }

            if (count == _useResourcesScratch.Length)
            {
                Array.Resize(ref _useResourcesScratch, count * 2);
            }

            _useResourcesScratch[count++] = buffer;
        }

        if (count == 0)
        {
            return 0;
        }

        fixed (nint* resources = _useResourcesScratch)
        {
            if (stages == 0)
            {
                encoder.UseResources(resources, (nuint)count, usage);
            }
            else
            {
                encoder.UseResources(resources, (nuint)count, usage, stages);
            }
        }

        return count;
    }

    private bool TryNoteResident(nint resource, nuint usage, nuint stages)
    {
        var slots = _encoderResidentSlots;
        var slotStamps = _encoderResidentSlotStamps;
        var mask = slots.Length - 1;
        var slot = UsedResourceHash(resource) & mask;
        var index = -1;
        while (slotStamps[slot] == _encoderResidentStamp)
        {
            var position = slots[slot] - 1;
            if (_encoderResidentResources[position] == resource)
            {
                index = position;
                break;
            }

            slot = (slot + 1) & mask;
        }

        if (index >= 0)
        {
            // A wider usage or a new stage has to be named again; the same one need not.
            if ((_encoderResidentUsage[index] & usage) == usage &&
                (_encoderResidentStages[index] & stages) == stages)
            {
                _residencyCallsSkipped++;
                return false;
            }

            _encoderResidentUsage[index] |= usage;
            _encoderResidentStages[index] |= stages;
            _residencyCallsNamed++;
            return true;
        }

        if (_encoderResidentCount == _encoderResidentResources.Length)
        {
            Array.Resize(ref _encoderResidentResources, _encoderResidentCount * 2);
            Array.Resize(ref _encoderResidentUsage, _encoderResidentCount * 2);
            Array.Resize(ref _encoderResidentStages, _encoderResidentCount * 2);
        }

        _encoderResidentResources[_encoderResidentCount] = resource;
        _encoderResidentUsage[_encoderResidentCount] = usage;
        _encoderResidentStages[_encoderResidentCount] = stages;
        _encoderResidentCount++;
        slotStamps[slot] = _encoderResidentStamp;
        slots[slot] = _encoderResidentCount;
        if (_encoderResidentCount * 2 > slots.Length)
        {
            GrowEncoderResidentIndex();
        }

        _residencyCallsNamed++;
        return true;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void GrowEncoderResidentIndex()
    {
        _encoderResidentSlots = new int[_encoderResidentSlots.Length * 2];
        _encoderResidentSlotStamps = new long[_encoderResidentSlots.Length];
        var mask = _encoderResidentSlots.Length - 1;
        for (var position = 0; position < _encoderResidentCount; position++)
        {
            var slot = UsedResourceHash(_encoderResidentResources[position]) & mask;
            while (_encoderResidentSlotStamps[slot] == _encoderResidentStamp)
            {
                slot = (slot + 1) & mask;
            }

            _encoderResidentSlotStamps[slot] = _encoderResidentStamp;
            _encoderResidentSlots[slot] = position + 1;
        }
    }

    private void BindStageBuffers(MetalEncoder encoder, int stageIndex, MetalStage stage)
    {
        if (encoder.IsNull)
        {
            return;
        }

        if (_stageArgumentValid[stageIndex])
        {
            BindStageBuffer(encoder, stage, _stageArgumentBuffers[stageIndex],
                _stageArgumentOffsets[stageIndex], Gen5MslArgumentLayout.ResourcesBufferIndex);
        }

        if (_hasPushData && (_preparedStageMask & (1 << stageIndex)) != 0)
        {
            BindStageBuffer(encoder, stage, _pushBuffer,
                _pushOffset, Gen5MslArgumentLayout.PushDataBufferIndex);
        }
    }

    private void BindStageBuffer(MetalEncoder encoder, MetalStage stage, nint buffer, ulong offset, int slot)
    {
        // Compute utility kernels overwrite their slots independently of this path.
        // Keep their binding calls unchanged, and distinguish physical vertex/mesh state.
        if (stage == MetalStage.Compute)
        {
            encoder.SetBuffer(stage, buffer, (nuint)offset, (nuint)slot);
            return;
        }

        // A range allocated for this draw in a submission a host wait flushed is bound in this one (NoteRingBound).
        _guestMemory.NoteRingBound(buffer);
        var graphicsStage = stage switch
        {
            MetalStage.Vertex => MetalGraphicsBindingStage.Vertex,
            MetalStage.Mesh => MetalGraphicsBindingStage.Mesh,
            _ => MetalGraphicsBindingStage.Fragment,
        };
        _graphicsBindingAttempts[(int)graphicsStage]++;
        if (GraphicsBindingReuseEnabled && _graphicsBindings.Matches(graphicsStage, slot, buffer, offset))
        {
            _graphicsBindingSkipped[(int)graphicsStage]++;
            return;
        }
        encoder.SetBuffer(stage, buffer, (nuint)offset, (nuint)slot);
        if (GraphicsBindingReuseEnabled) _graphicsBindings.Record(graphicsStage, slot, buffer, offset);
    }

    // One MTLSamplerState per distinct guest descriptor and view numeric class. The LOD bias (word 2 bits 19:0, both fields)
    // is no part of it: the program adds it (RuntimeSamplerBias), and a title that scales its render size sets many.
    private nint GetSampler(in SamplerDescriptorWords words, bool integerView, out ulong resourceId)
    {
        var key = (words[0], words[1], words[2] & ~0xF_FFFFu, words[3], integerView);
        if (_samplers.TryGetValue(key, out var existing))
        {
            resourceId = existing.ResourceId;
            return existing.Handle;
        }

        var sampler = CreateSampler(in words, integerView);
        resourceId = sampler != 0 ? MetalNative.SendGpuResourceId(sampler, SelGpuResourceId) : 0;
        _samplers[key] = (sampler, resourceId);
        return sampler;
    }

    private nint CreateSampler(in SamplerDescriptorWords words, bool integerView)
    {
        var descriptor = MetalNative.Send(
            MetalNative.Send(MetalNative.Class("MTLSamplerDescriptor"), MetalNative.Selector("alloc")),
            MetalNative.Selector("init"));
        if (descriptor == 0)
        {
            throw Fatal("A Metal sampler descriptor could not be created.");
        }

        try
        {
            var magnify = integerView ? 0u : words.MagnifyFilter;
            var minify = integerView ? 0u : words.MinifyFilter;
            var mipFilter = words.MipFilter;
            if (integerView && mipFilter == 2)
            {
                mipFilter = 1;
            }

            RequireExactAddressModes(in words, magnify, minify);

            MetalV2Native.SendVoidValue(
                descriptor,
                MetalNative.Selector("setMinFilter:"),
                (nuint)(IsLinearFilter(minify) ? Mtl.SamplerFilterLinear : Mtl.SamplerFilterNearest));
            MetalV2Native.SendVoidValue(
                descriptor,
                MetalNative.Selector("setMagFilter:"),
                (nuint)(IsLinearFilter(magnify) ? Mtl.SamplerFilterLinear : Mtl.SamplerFilterNearest));
            MetalV2Native.SendVoidValue(
                descriptor,
                MetalNative.Selector("setMipFilter:"),
                (nuint)(mipFilter switch
                {
                    0 => Mtl.SamplerMipFilterNotMipmapped,
                    2 => Mtl.SamplerMipFilterLinear,
                    _ => Mtl.SamplerMipFilterNearest,
                }));
            MetalV2Native.SendVoidValue(
                descriptor, MetalNative.Selector("setSAddressMode:"), (nuint)MetalV2Formats.SamplerAddressMode(words.ClampX));
            MetalV2Native.SendVoidValue(
                descriptor, MetalNative.Selector("setTAddressMode:"), (nuint)MetalV2Formats.SamplerAddressMode(words.ClampY));
            MetalV2Native.SendVoidValue(
                descriptor, MetalNative.Selector("setRAddressMode:"), (nuint)MetalV2Formats.SamplerAddressMode(words.ClampZ));
            var anisotropy = IsAnisotropic(magnify) || IsAnisotropic(minify)
                ? words.MaxAnisotropyRatio switch { 0 => 1u, 1 => 2u, 2 => 4u, 3 => 8u, _ => 16u }
                : 1u;
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setMaxAnisotropy:"), anisotropy);
            if (mipFilter != 0)
            {
                var (minLod, maxLod) = MetalV2Formats.SamplerLodRange(words);
                MetalV2Native.SendVoidFloatValue(descriptor, MetalNative.Selector("setLodMinClamp:"), minLod);
                MetalV2Native.SendVoidFloatValue(descriptor, MetalNative.Selector("setLodMaxClamp:"), maxLod);
            }

            if (words.DepthCompareFunction != 0)
            {
                MetalV2Native.SendVoidValue(
                    descriptor,
                    MetalNative.Selector("setCompareFunction:"),
                    (nuint)MetalV2Formats.CompareFunction((GpuCompareOp)words.DepthCompareFunction));
            }

            var border = words.BorderColorType switch
            {
                1 => Mtl.SamplerBorderOpaqueBlack,
                2 => Mtl.SamplerBorderOpaqueWhite,
                _ => Mtl.SamplerBorderTransparentBlack,
            };
            MetalV2Native.SendVoidValue(descriptor, MetalNative.Selector("setBorderColor:"), (nuint)border);
            MetalNative.SendVoidBool(
                descriptor, MetalNative.Selector("setNormalizedCoordinates:"), !words.ForceUnnormalizedCoordinates);
            // An argument buffer stores a sampler by gpuResourceID, which Metal only
            // provides for a sampler created with argument-buffer support.
            MetalNative.SendVoidBool(descriptor, MetalNative.Selector("setSupportArgumentBuffers:"), true);
            var sampler = MetalNative.Send(_device, SelNewSamplerState, descriptor);
            if (sampler == 0)
            {
                throw Fatal(
                    $"A Metal sampler state could not be created: words={words[0]:X8},{words[1]:X8},{words[2]:X8},{words[3]:X8}.");
            }

            return sampler;
        }
        finally
        {
            MetalNative.SendVoid(descriptor, SelRelease);
        }
    }

    // CLAMP_HALF_BORDER and MIRROR_ONCE_HALF_BORDER have no host address mode and no
    // exactly derivable edge behaviour; they sample clamp-to-border and mirror-once-to-edge,
    // a documented deviation within half a texel of the edge. MIRROR_ONCE_BORDER samples
    // mirror-once-to-edge and the shader substitutes the border colour past the mirrored
    // copy, which is exact only while no filter blends a texel with the border; a filtering
    // one blends with the edge texel there. Each deviation is reported once.
    private static void RequireExactAddressModes(in SamplerDescriptorWords words, uint magnify, uint minify)
    {
        foreach (var (axis, mode) in new[] { ('X', words.ClampX), ('Y', words.ClampY), ('Z', words.ClampZ) })
        {
            if (mode is 4 or 5)
            {
                MetalV2Diagnostics.WarnOnce(
                    $"half-border-{mode}",
                    $"The sampler address mode has no exact host form and samples {(mode == 4 ? "clamp-to-border" : "mirror-once-to-edge")}: " +
                    $"clamp{axis}={mode} words={words[0]:X8},{words[1]:X8},{words[2]:X8},{words[3]:X8}.");
            }
        }

        var pointXy = magnify == 0 && minify == 0;
        var zFilter = (words[2] >> 24) & 0x3;
        var pointZ = zFilter == 1 || (zFilter == 0 && pointXy);
        if (((words.ClampX == 7 || words.ClampY == 7) && !pointXy) || (words.ClampZ == 7 && !pointZ))
        {
            MetalV2Diagnostics.WarnOnce(
                "mirror-once-border-filter",
                $"A MIRROR_ONCE_BORDER sampler filters across the border and blends with the edge texel there: " +
                $"words={words[0]:X8},{words[1]:X8},{words[2]:X8},{words[3]:X8}.");
        }
    }

    private static bool IsLinearFilter(uint filter) => filter is 1 or 3;

    private static bool IsAnisotropic(uint filter) => filter is 2 or 3;

    public bool SamplesDepthAttachment(in DepthAttachmentState depth)
    {
        // Metal has no read-only depth attachment layout to pick, so the answer only
        // selects a layout the host does not model; a sampled depth attachment works.
        _ = depth;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Dword(ReadOnlySpan<byte> bytes, int index) =>
        BinaryPrimitives.ReadUInt32LittleEndian(bytes[(index * sizeof(uint))..]);
}
