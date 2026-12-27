// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.ShaderCompiler;
using SharpEmu.ShaderCompiler.Resources;
using SharpEmu.ShaderCompiler.Vulkan;
using Xunit;

namespace SharpEmu.Libs.Tests.Gpu.Pipelines;

public sealed class ShaderPrewarmListTests : IDisposable
{
    private const ulong CodeAddress = PipelineTestGuest.MemoryBase + 0x1_0000;
    private const ulong HeaderAddress = PipelineTestGuest.MemoryBase + 0x8000;
    private const ulong BufferAddress = PipelineTestGuest.MemoryBase + 0x4_0000;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "SharpEmuTests", Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    private static byte[] Compile(ShaderCompileRequest request)
    {
        Assert.True(Gen5SpirvTranslator.TryCompileProgram(request, out var shader, out var error), error);
        return shader.Spirv;
    }

    private static (IShaderPipelineHost Host, byte[] Spirv) CompileAtRuntime(ShaderPrewarmList list, uint format, bool ieeeMode = false,
        bool imageInt64Atomics = false)
    {
        var guest = new PipelineTestGuest(request =>
        {
            Assert.Equal(ieeeMode, request.IeeeMode);
            Assert.Equal(FloatModeFor(ieeeMode), request.FloatMode);
            Assert.Equal(!ieeeMode, request.Dx10Clamp);
            Assert.Equal(imageInt64Atomics, request.SupportsImageInt64Atomics);
            return Compile(request);
        });
        guest.Host.ShaderPrewarm = list;
        guest.Host.ImageInt64AtomicsEnabled = imageInt64Atomics;
        guest.RegisterProgram(CodeAddress, HeaderAddress, PipelineTestGuest.FormatStoreProgram);
        var userData = PipelineTestGuest.BufferDescriptor(BufferAddress, 4, 64, format);
        var cursor = 0u;
        var options = PipelineTestGuest.ComputeOptions(threadsX: 64);
        options.ComputeInfo!.IeeeMode = ieeeMode;
        options.ComputeInfo.FloatMode = FloatModeFor(ieeeMode);
        options.ComputeInfo.Dx10Clamp = !ieeeMode;
        guest.Programs.GetOrCompile(
            guest.Source(CodeAddress, ShaderStage.Compute, userData), options, ref cursor, out _);
        return (guest.Host, Assert.Single(guest.Compiler.Shaders).Spirv);
    }

    // The IEEE case also records a non-default FLOAT_MODE and a clear DX10_CLAMP.
    private static uint FloatModeFor(bool ieeeMode) => ieeeMode ? 0x30u : ShaderCompileRequest.DefaultFloatMode;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ImageBindingPolicyRoundTripsAndPrewarmRejectsTheOtherHostPolicy(bool stable)
    {
        var limits = stable ? ImageBindingTestProgram.Limits : default;
        byte[] runtime;
        using (var list = Open())
        {
            var guest = new PipelineTestGuest(Compile);
            guest.Host.ShaderPrewarm = list;
            guest.Host.ComputeImageDescriptorLimits = limits;
            guest.RegisterProgram(CodeAddress, HeaderAddress, ImageBindingTestProgram.Code());
            ImageBindingTestProgram.WriteDescriptors(guest, BufferAddress, ImageBindingTestProgram.Partitions[0]);
            var cursor = 0u;
            guest.Programs.GetOrCompile(guest.Source(CodeAddress, ShaderStage.Compute,
                    [unchecked((uint)BufferAddress), (uint)(BufferAddress >> 32)]),
                PipelineTestGuest.ComputeOptions(), ref cursor, out _);
            runtime = Assert.Single(guest.Compiler.Shaders).Spirv;
        }
        using var reloaded = Open();
        var (record, code) = Assert.Single(reloaded.LoadedComputes());
        Assert.Equal(stable, record.Specialization.StableImageBindings);
        Assert.Equal(stable, record.Specialization.Clone().StableImageBindings);
        var compiler = new FakeShaderCompiler(Compile);
        Assert.True(ShaderProgramCache.TryCompilePrewarm(record, code, compiler, false, true, false,
            out var compiled, out _, out var error, stableImageLimits: limits), error);
        Assert.Equal(runtime, Assert.IsType<FakeCompiledShader>(compiled).Spirv);
        var rejected = new FakeShaderCompiler(Compile);
        Assert.False(ShaderProgramCache.TryCompilePrewarm(record, code, rejected, false, true, false,
            out _, out _, out error, stableImageLimits: stable ? default : ImageBindingTestProgram.Limits));
        Assert.Contains("image binding policy", error);
        Assert.Empty(rejected.Requests);
    }

    private ShaderPrewarmList Open() => ShaderPrewarmList.Open(_directory) ?? throw new InvalidOperationException("The list did not open.");

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    [InlineData(false, true)]
    public void ARecordedComputeProgramCompilesToTheSameSpirvAfterReload(bool ieeeMode, bool imageInt64Atomics = false)
    {
        byte[] runtime;
        IShaderPipelineHost host;
        using (var list = Open())
        {
            (host, runtime) = CompileAtRuntime(list, BufferDescriptorWords.Format32UInt, ieeeMode, imageInt64Atomics);
        }

        using var reloaded = Open();
        var (record, code) = Assert.Single(reloaded.LoadedComputes());
        Assert.Equal(ieeeMode, record.Info.IeeeMode);
        Assert.Equal(FloatModeFor(ieeeMode), record.Info.FloatMode);
        Assert.Equal(!ieeeMode, record.Info.Dx10Clamp);
        var compiler = new FakeShaderCompiler(request =>
        {
            Assert.Equal(ieeeMode, request.IeeeMode);
            Assert.Equal(FloatModeFor(ieeeMode), request.FloatMode);
            Assert.Equal(!ieeeMode, request.Dx10Clamp);
            Assert.Equal(imageInt64Atomics, request.SupportsImageInt64Atomics);
            return Compile(request);
        });
        Assert.True(
            ShaderProgramCache.TryCompilePrewarm(
                record, code, compiler, host.SharedInt64AtomicsEnabled, host.ExecGuardElisionEnabled,
                host.ShaderSignedZeroInfNanPreserveFloat32Supported, out var compiled, out var layout, out var error,
                imageInt64Atomics: host.ImageInt64AtomicsEnabled),
            error);
        Assert.NotNull(layout);
        Assert.False(layout.UsesMeshDrawParameters);
        Assert.Equal(runtime, Assert.IsType<FakeCompiledShader>(compiled).Spirv);
    }

    [Theory]
    [InlineData(1u)]
    [InlineData(3u)]
    [InlineData(4u)]
    [InlineData(5u)]
    public void OlderFormatRecordsAreRejectedBeforeAppending(uint version)
    {
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        var path = Path.Combine(_directory, ShaderPrewarmList.FileName);
        using (var stream = new FileStream(path, FileMode.Open, FileAccess.Write))
        {
            stream.Position = sizeof(uint);
            stream.Write(BitConverter.GetBytes(version));
        }
        using (var list = Open())
        {
            Assert.Empty(list.LoadedComputes());
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt, true);
        }
        using var reloaded = Open();
        Assert.True(Assert.Single(reloaded.LoadedComputes()).Record.Info.IeeeMode);
    }

    [Fact]
    public void TheSameCompileIsRecordedOnceAndAnotherSpecializationAddsARecord()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt, true);
        }

        using var reloaded = Open();
        var loaded = reloaded.LoadedComputes();
        Assert.Equal(3, loaded.Count);
        Assert.Same(loaded[0].Code.Ranges, loaded[1].Code.Ranges);
    }

    // Compute records run by the earliest time into a session at which one used them, and a later session that uses a
    // record sooner moves it up.
    [Fact]
    public void ComputeRecordsRunByTheirEarliestUse()
    {
        using (var list = Open())
        {
            list.SessionClock = () => 10;
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            list.SessionClock = () => 50;
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        using (var list = Open())
        {
            Assert.Equal([BufferDescriptorWords.Format32UInt, BufferDescriptorWords.Format32x4UInt], Formats(list));
            list.SessionClock = () => 5;
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
            list.SessionClock = () => 30;
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        }

        using var reloaded = Open();
        Assert.Equal([BufferDescriptorWords.Format32x4UInt, BufferDescriptorWords.Format32UInt], Formats(reloaded));
    }

    // Nothing reads the loaded records once the prewarm has taken them, and they held a large title's code twice.
    [Fact]
    public void ReleasedRecordsAreFreedAndTheSessionStillRecords()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        }

        using (var list = Open())
        {
            Assert.Equal(1, list.LoadedComputeCount);
            var code = CodeOfTheOnlyRecord(list);
            GC.Collect();
            Assert.True(code.IsAlive);

            list.ReleaseLoaded();
            GC.Collect();
            Assert.False(code.IsAlive);
            Assert.Throws<InvalidOperationException>(() => list.LoadedComputes());
            Assert.Throws<InvalidOperationException>(() => list.LoadedGraphicsPrewarm());

            // One it had, which is not written again, and a new one.
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        using var reloaded = Open();
        Assert.Equal([BufferDescriptorWords.Format32UInt, BufferDescriptorWords.Format32x4UInt], Formats(reloaded));
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference CodeOfTheOnlyRecord(ShaderPrewarmList list) => new(Assert.Single(list.LoadedComputes()).Code.Ranges[0].Bytes);

    // A main list without first uses keeps list order.
    [Fact]
    public void ComputeRecordsWithoutFirstUsesKeepListOrder()
    {
        using (var list = Open())
        {
            list.SessionClock = () => 50;
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            list.SessionClock = () => 10;
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        File.Delete(Path.Combine(_directory, ShaderPrewarmList.ExtensionFileName));
        using var reloaded = Open();
        Assert.Equal([BufferDescriptorWords.Format32UInt, BufferDescriptorWords.Format32x4UInt], Formats(reloaded));
    }

    // A record whose compile takes long runs by the time it must start, its first use minus its longest recorded
    // compile; a compile of under a second is not recorded, and a shorter one leaves the longer.
    [Fact]
    public void ALongCompileRunsByTheTimeItMustStart()
    {
        using (var list = Open())
        {
            list.SessionClock = () => 10;
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            list.SessionClock = () => 50;
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        using (var list = Open())
        {
            var (first, second) = (list.LoadedComputes()[0].Record, list.LoadedComputes()[1].Record);
            list.RecordComputeCost(second, 30);
            Assert.Equal([BufferDescriptorWords.Format32UInt, BufferDescriptorWords.Format32x4UInt], Formats(list));
            // The second must start by 9.8 s, before the first's 10 s; a recorded half second would move the first to 9.5 s.
            list.RecordComputeCost(first, 0.5f);
            list.RecordComputeCost(second, 40.2f);
            Assert.Equal([BufferDescriptorWords.Format32x4UInt, BufferDescriptorWords.Format32UInt], Formats(list));
            // A shorter compile leaves the longer: 50 - 20 = 30 s would put the second after the first again.
            list.RecordComputeCost(second, 20);
            Assert.Equal([BufferDescriptorWords.Format32x4UInt, BufferDescriptorWords.Format32UInt], Formats(list));
        }

        using var reloaded = Open();
        Assert.Equal([BufferDescriptorWords.Format32x4UInt, BufferDescriptorWords.Format32UInt], Formats(reloaded));
        // Scheduled by these starts: 50 - 40.2 for the second record, the first one's first use for the first.
        Assert.Equal(new[] { 50f - 40.2f, 10f }, reloaded.LoadedComputeStarts().Select(static item => item.StartBy));
    }

    // A schema fingerprint that changes discards every recorded main list and graphics list and every pixel and vertex
    // record, so it may only change with a deliberate format change. These are the values the recorded lists carry.
    // The macOS fork's merge of upstream f1af467a6 changed every schema (the fork's buffer PackedStride and the merged
    // record fields of both parents), so neither parent's lists load; upstream's values were 0x24DB2A98, 0x31C0D60D,
    // 0x31C5863B and 0x25C0DD56. The merge of upstream ae261989d changes them again (captured descriptor fields, image raw
    // format, front-face and MRTZ flag bytes, per-pixel sample, sample-zero and provoking-vertex record fields); upstream's
    // values there are 0x02CF5B84, 0xA551E1DB, 0x4B232CD0 and 0xE97A53DF. Against the fork's previous values (0xED32237B,
    // 0x8310BACE, 0x5190EAC3, 0x4A03CFB5) the schema text gains ImageSpecialization.RawFormat, PixelPrewarmRecord.SampleZeroState
    // and StageCompileOptions.PixelSampleZeroState (ad3cecef7), PipelineStaticParameters.PolygonMode (458c18e18), and drops
    // PixelInputInfo.FrontFaceAllBits, now written in the FrontFaceFlags byte (3b5896ee4). The merge of upstream 749a2347c keeps
    // the fork's values: upstream wrote Gen5PixelOutputBinding.ObjectId as a byte of its own, which moved its pixel and graphics
    // values to 0xD7815680 and 0xF8D2BC45, while here it shares the clamp's byte (OutputFlags) and stays out of the schema.
    [Fact]
    public void TheSchemaFingerprintsKeepTheValuesOfTheRecordedLists()
    {
        Assert.Equal(0x0E22C46Eu, ShaderPrewarmList.SchemaFingerprint);
        Assert.Equal(0x5984AD2Au, ShaderPrewarmList.PixelSchemaFingerprint);
        Assert.Equal(0xF2D4F2B1u, ShaderPrewarmList.VertexSchemaFingerprint);
        Assert.Equal(0xFD07B939u, ShaderPrewarmList.GraphicsSchemaFingerprint);
    }

    // An output's object id form rides in the byte that held the unit clamp alone: both survive a reload, no record grows by a
    // byte, and an output without the form keeps the bytes, and so the identity, of a list recorded before it existed.
    [Theory]
    [InlineData(Gen5PixelObjectId.None, false)]
    [InlineData(Gen5PixelObjectId.None, true)]
    [InlineData(Gen5PixelObjectId.ObjectId, false)]
    [InlineData(Gen5PixelObjectId.ObjectId, true)]
    [InlineData(Gen5PixelObjectId.ObjectIdAndPrimitiveId, false)]
    [InlineData(Gen5PixelObjectId.ObjectIdAndPrimitiveId, true)]
    public void APixelOutputsObjectIdSharesTheClampByte(Gen5PixelObjectId objectId, bool clampToUnit)
    {
        static (long Length, Gen5PixelOutputBinding Output) RoundTrip(string directory, Gen5PixelObjectId objectId, bool clampToUnit)
        {
            var code = new ShaderCodeCapture
            {
                Hash = 0x1234_5678_9ABC_DEF0, CodeSize = 4, Address = CodeAddress, Generation = SharpEmu.HLE.Generation.Gen5,
                Ranges = [new CodeRange(CodeAddress, [1, 2, 3, 4])],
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
                Outputs = [new Gen5PixelOutputBinding(0, 0, Gen5PixelOutputKind.Uint) { ClampToUnit = clampToUnit, ObjectId = objectId }],
                InputEnable = 0x2,
                InputAddress = 0x2,
                Specialization = new ResourceSpecialization(),
            };
            using (var list = ShaderPrewarmList.Open(directory)!)
            {
                list.RecordPixel(code, record);
            }

            using var reloaded = ShaderPrewarmList.Open(directory)!;
            var (loaded, _, _) = Assert.IsType<PixelPrewarmItem>(Assert.Single(reloaded.LoadedGraphicsPrewarm()));
            Assert.Equal(ShaderPrewarmList.Identity(record), ShaderPrewarmList.Identity(loaded));
            return (new FileInfo(Path.Combine(directory, ShaderPrewarmList.ExtensionFileName)).Length, Assert.Single(loaded.Outputs));
        }

        var plain = RoundTrip(Path.Combine(_directory, "plain"), Gen5PixelObjectId.None, clampToUnit: false);
        var formed = RoundTrip(Path.Combine(_directory, "formed"), objectId, clampToUnit);
        Assert.Equal((objectId, clampToUnit), (formed.Output.ObjectId, formed.Output.ClampToUnit));
        Assert.Equal(plain.Length, formed.Length);
    }

    private sealed class SchemaSample
    {
        public List<BufferSpecialization> Buffers { get; init; } = [];
        public uint? Optional { get; init; }
        public (ulong Address, uint SizeBytes)[] Ranges { get; init; } = [];
        public uint Plain { get; init; }
    }

    // Generic types are named without the assemblies of their arguments, whose versions change with every release and
    // runtime, so the fingerprints stay those of the recorded lists.
    [Fact]
    public void TheSchemaTextNamesGenericTypesWithoutAssemblies()
    {
        Assert.Equal(
            "SharpEmu.Libs.Tests.Gpu.Pipelines.ShaderPrewarmListTests+SchemaSample{" +
            "System.Collections.Generic.List`1[SharpEmu.ShaderCompiler.Resources.BufferSpecialization] Buffers;" +
            "System.Nullable`1[System.UInt32] Optional;" +
            "System.UInt32 Plain;" +
            "System.ValueTuple`2[System.UInt64,System.UInt32][] Ranges;}",
            ShaderPrewarmList.SchemaText(typeof(SchemaSample)));
    }

    // Upstream skips a buffer's stride word on load, so records that differ only in it load as one. The macOS fork's
    // Metal translator addresses a buffer by its PackedStride (BufferSpecialization), so the merged list writes the real
    // stride and keeps records that differ only in it apart: each is a different program.
    [Fact]
    public void RecordsThatDifferOnlyInABufferStrideLoadApart()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        }

        uint recorded;
        using (var list = Open())
        {
            recorded = Assert.Single(list.LoadedComputes()).Record.Specialization.Buffers[0].PackedStride;
        }

        var path = Path.Combine(_directory, ShaderPrewarmList.FileName);
        var compute = MainListBodies(File.ReadAllBytes(path)).Single(static body => body[0] == 2);
        // The buffer's stride field (the recorded stride), then its descriptor format.
        byte[] field = [.. BitConverter.GetBytes(recorded), .. BitConverter.GetBytes(BufferDescriptorWords.Format32UInt)];
        var at = compute.AsSpan().IndexOf(field);
        Assert.True(at > 0);
        Assert.Equal(-1, compute.AsSpan(at + 1).IndexOf(field));
        using (var file = File.Open(path, FileMode.Append))
        {
            foreach (var stride in new uint[] { recorded + 16, recorded + 32 })
            {
                var old = (byte[])compute.Clone();
                BitConverter.TryWriteBytes(old.AsSpan(at), stride);
                file.Write(BitConverter.GetBytes((uint)old.Length));
                file.Write(BitConverter.GetBytes(System.IO.Hashing.XxHash3.HashToUInt64(old)));
                file.Write(old);
            }
        }

        using var reloaded = Open();
        Assert.Equal(
            [recorded, recorded + 16, recorded + 32],
            reloaded.LoadedComputes().Select(static item => item.Record.Specialization.Buffers[0].PackedStride).Order());
    }

    // Each record of a main list: its kind, then its payload.
    private static IEnumerable<byte[]> MainListBodies(byte[] data)
    {
        for (var offset = 12; data.Length - offset >= 13;)
        {
            var length = BitConverter.ToInt32(data, offset);
            yield return data.AsSpan(offset + 12, length).ToArray();
            offset += 12 + length;
        }
    }

    private static uint[] Formats(ShaderPrewarmList list) =>
        [.. list.LoadedComputes().Select(item => item.Record.Specialization.Buffers[0].DescriptorFormat)];

    [Fact]
    public void ATruncatedLastRecordIsDroppedAndTheListKeepsAppending()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        }

        var path = Path.Combine(_directory, ShaderPrewarmList.FileName);
        var intactLength = new FileInfo(path).Length;
        using (var stream = new FileStream(path, FileMode.Append))
        {
            stream.Write([0x40, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 2, 9, 9]);
        }

        using (var list = Open())
        {
            Assert.Equal(1, list.LoadedComputeCount);
            Assert.Equal(intactLength, new FileInfo(path).Length);
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        using var reloaded = Open();
        Assert.Equal(2, reloaded.LoadedComputeCount);
    }

    [Fact]
    public void ReloadKeepsSeparateContinuationsAtTheSameEntryAddress()
    {
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        using (var list = Open())
        {
            var (original, code) = Assert.Single(list.LoadedComputes());
            foreach (var offset in new ulong[] { 0x100, 0x1_0000_0000 })
            {
                var capture = new ShaderCodeCapture
                {
                    Hash = code.Hash, CodeSize = code.CodeSize, Address = code.Address,
                    Generation = code.Generation, Ranges = code.Ranges,
                    Fused = new FusedCodeParts(HeaderAddress, code.Address + offset, HeaderAddress + offset),
                };
                list.RecordCompute(capture, new ComputePrewarmRecord
                {
                    Hash = original.Hash, CodeSize = original.CodeSize, Address = original.Address,
                    ContinuationAddressOffset = offset, UserDataBase = original.UserDataBase,
                    UserDataCount = original.UserDataCount, PushDataCursor = original.PushDataCursor,
                    Info = original.Info, SystemRegisters = original.SystemRegisters,
                    Specialization = original.Specialization,
                });
            }
        }
        using var reloaded = Open();
        var records = reloaded.LoadedComputes();
        Assert.Equal(3, records.Count);
        // The order follows each record's first use; the continuations are what this checks.
        Assert.Equal(new ulong[] { 0, 0x100, 0x1_0000_0000 },
            records.Select(entry => entry.Record.ContinuationAddressOffset).Order());
        foreach (var (record, code) in records)
            Assert.Equal(record.ContinuationAddressOffset,
                code.Fused is { } fused ? unchecked(fused.ContinuationAddress - code.Address) : 0);
    }

    // The descriptor is an optional trailing field: a record written before it existed loads without one (and replays from
    // its captured header bytes), and a record that has one keeps it across a reload.
    [Fact]
    public void AFusedDescriptorSurvivesAReloadAndAnOlderRecordLoadsWithoutOne()
    {
        var descriptor = new SharpEmu.ShaderCompiler.FusedProgramDescriptor(0x40, 0x80, 12, 0x1234_5678, [0x10u, 0xAAu]);
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        using (var list = Open())
        {
            var (original, code) = Assert.Single(list.LoadedComputes());
            foreach (var (offset, withDescriptor) in new[] { (0x100UL, true), (0x200UL, false) })
            {
                var capture = new ShaderCodeCapture
                {
                    Hash = code.Hash, CodeSize = code.CodeSize, Address = code.Address,
                    Generation = code.Generation, Ranges = code.Ranges,
                    Fused = new FusedCodeParts(HeaderAddress, code.Address + offset, HeaderAddress + offset)
                    {
                        Descriptor = withDescriptor ? descriptor : null,
                    },
                };
                list.RecordCompute(capture, new ComputePrewarmRecord
                {
                    Hash = original.Hash, CodeSize = original.CodeSize, Address = original.Address,
                    ContinuationAddressOffset = offset, UserDataBase = original.UserDataBase,
                    UserDataCount = original.UserDataCount, PushDataCursor = original.PushDataCursor,
                    Info = original.Info, SystemRegisters = original.SystemRegisters,
                    Specialization = original.Specialization,
                });
            }
        }

        using var reloaded = Open();
        var fused = reloaded.LoadedComputes().Where(entry => entry.Code.Fused is not null)
            .ToDictionary(entry => entry.Record.ContinuationAddressOffset, entry => entry.Code.Fused!.Value);
        Assert.Null(fused[0x200].Descriptor);
        var loaded = Assert.IsType<SharpEmu.ShaderCompiler.FusedProgramDescriptor>(fused[0x100].Descriptor);
        Assert.Equal((descriptor.EntrySizeBytes, descriptor.ContinuationSizeBytes, descriptor.ContinuationScratchDwords, descriptor.OriginalEntryAddress),
            (loaded.EntrySizeBytes, loaded.ContinuationSizeBytes, loaded.ContinuationScratchDwords, loaded.OriginalEntryAddress));
        Assert.Equal(descriptor.EntryShRegisters, loaded.EntryShRegisters);
    }

    [Fact]
    public void TheStampMatchesOnlyTheTextLastWritten()
    {
        using var list = Open();
        Assert.False(list.IsStampCurrent("build-a"));
        list.WriteStamp("build-a");
        Assert.True(list.IsStampCurrent("build-a"));
        Assert.False(list.IsStampCurrent("build-b"));
    }

    [Fact]
    public void DeviceCountPlanRoundTripsBesideOrdinaryPrewarmRecords()
    {
        using (var list = Open()) CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        using (var list = Open())
        {
            var (ordinary, code) = Assert.Single(list.LoadedComputes());
            Assert.False(ordinary.DeviceRecordCounts);
            list.RecordCompute(code, new ComputePrewarmRecord
            {
                Hash = ordinary.Hash, CodeSize = ordinary.CodeSize, Address = ordinary.Address,
                UserDataBase = ordinary.UserDataBase, UserDataCount = ordinary.UserDataCount,
                PushDataCursor = ordinary.PushDataCursor, Info = ordinary.Info, SystemRegisters = ordinary.SystemRegisters,
                Specialization = ordinary.Specialization, DeviceRecordCounts = true,
            });
        }
        using var reloaded = Open();
        // The second session's record runs first by its earlier use; the two records are what this checks.
        Assert.Equal(new[] { false, true }, reloaded.LoadedComputes().Select(entry => entry.Record.DeviceRecordCounts).Order());
    }

    [Fact]
    public void Coverage_UsesLoadedRecordsAndDoesNotCertifyConcurrentAppends()
    {
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);

        string coverage;
        using (var list = Open())
        {
            coverage = list.CoverageStamp("build");
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            Assert.Equal(coverage, list.CoverageStamp("build"));
        }
        using (var list = Open())
        {
            Assert.Equal(coverage, list.CoverageStamp("build"));
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
            Assert.Equal(coverage, list.CoverageStamp("build"));
            list.WriteStamp(ShaderPrewarmList.CacheStamp(coverage, new byte[] { 1, 2, 3 }));
        }
        using var reloaded = Open();
        Assert.NotEqual(coverage, reloaded.CoverageStamp("build"));
        Assert.False(reloaded.IsStampCurrent(ShaderPrewarmList.CacheStamp(
            reloaded.CoverageStamp("build"), new byte[] { 1, 2, 3 })));
    }

    [Fact]
    public void Coverage_RejectsAReplacedRecordingWithTheSameRecordCount()
    {
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        string coverage;
        using (var list = Open())
            coverage = list.CoverageStamp("build");
        File.Delete(Path.Combine(_directory, ShaderPrewarmList.FileName));
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        using var reloaded = Open();
        Assert.Equal(1, reloaded.LoadedComputeCount);
        Assert.NotEqual(coverage, reloaded.CoverageStamp("build"));
    }

    [Fact]
    public void ProgressResumesUnderTheSameStampAndClears()
    {
        using (var list = Open())
        {
            Assert.Empty(list.ReadProgress("build-a"));
            list.AppendProgress("build-a", [1UL, 2UL]);
            list.AppendProgress("build-a", [0xFEDC_BA98_7654_3210UL]);
        }

        using (var reopened = Open())
        {
            Assert.Equal(new HashSet<ulong> { 1UL, 2UL, 0xFEDC_BA98_7654_3210UL }, reopened.ReadProgress("build-a"));
            reopened.ClearProgress();
            Assert.Empty(reopened.ReadProgress("build-a"));
        }
    }

    [Fact]
    public void ProgressOfAnotherStampIsDiscarded()
    {
        using var list = Open();
        list.AppendProgress("build-a", [7UL]);

        Assert.Empty(list.ReadProgress("build-b"));
        Assert.Empty(list.ReadProgress("build-a"));
        list.AppendProgress("build-b", [8UL]);
        Assert.Equal(new HashSet<ulong> { 8UL }, list.ReadProgress("build-b"));
    }

    [Fact]
    public void ARecordIdentityDependsOnItsSpecialization()
    {
        using (var list = Open())
        {
            _ = CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            _ = CompileAtRuntime(list, BufferDescriptorWords.Format32x4UInt);
        }

        using var reloaded = Open();
        var identities = reloaded.LoadedComputes().Select(item => ShaderPrewarmList.Identity(item.Record)).ToArray();
        Assert.Equal(2, identities.Length);
        Assert.NotEqual(identities[0], identities[1]);
        Assert.Equal(identities[0], ShaderPrewarmList.Identity(reloaded.LoadedComputes()[0].Record));
    }

    // Two descriptors with the same words merge into one binding (DescriptorBindingAliases), so a
    // program whose descriptors alias has fewer elements in a descriptor field than the same
    // record without the alias: a translation made for one argument-buffer layout must never be
    // found under the other's identity, and the prewarm must replay the merge it recorded.
    [Fact]
    public void DescriptorAliasesAndSamplerStateSurviveReloadAndKeyTheIdentity()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
        }

        ComputePrewarmRecord original;
        using (var list = Open())
        {
            var (loaded, code) = Assert.Single(list.LoadedComputes());
            original = loaded;
            ComputePrewarmRecord Variant(ResourceSpecialization specialization) => new()
            {
                Hash = original.Hash, CodeSize = original.CodeSize, Address = original.Address,
                ContinuationAddressOffset = original.ContinuationAddressOffset, UserDataBase = original.UserDataBase,
                UserDataCount = original.UserDataCount, PushDataCursor = original.PushDataCursor,
                Info = original.Info, SystemRegisters = original.SystemRegisters, Specialization = specialization,
            };

            var images = original.Specialization.Clone();
            images.ImageDescriptorGroups.AddRange([0u, 1u, 1u]);
            list.RecordCompute(code, Variant(images));
            var samplers = original.Specialization.Clone();
            samplers.SamplerDescriptorGroups.AddRange([0u, 0u]);
            samplers.Samplers.Add(new SamplerSpecialization(-3, MirrorOnceBorderAxes: 5, BorderColorType: 2));
            list.RecordCompute(code, Variant(samplers));
        }

        using var reloaded = Open();
        var records = reloaded.LoadedComputes().Select(item => item.Record).ToArray();
        Assert.Equal(3, records.Length);
        var aliased = Assert.Single(records, record => record.Specialization.ImageDescriptorGroups.Count != 0);
        Assert.Equal([0u, 1u, 1u], aliased.Specialization.ImageDescriptorGroups);
        var sampled = Assert.Single(records, record => record.Specialization.SamplerDescriptorGroups.Count != 0);
        Assert.Equal([0u, 0u], sampled.Specialization.SamplerDescriptorGroups);
        Assert.Equal(new SamplerSpecialization(-3, 5, 2), Assert.Single(sampled.Specialization.Samplers));
        Assert.Equal(3, records.Select(ShaderPrewarmList.Identity).Distinct().Count());
        Assert.Equal(ShaderPrewarmList.Identity(original),
            ShaderPrewarmList.Identity(Assert.Single(records, record => record.Specialization.Equals(original.Specialization))));
    }

    // A sampler's bias was its value before it became shader data (RuntimeSamplerBias). The lists that hold such values keep
    // loading: any value but zero says biased, so the records of every bias a title used stand for its one program.
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 1)]
    [InlineData(-187, 1)]
    [InlineData(-211, 1)]
    public void ASamplerRecordedWithABiasValueReadsAsBiased(int recorded, int biased)
    {
        var specialization = new ResourceSpecialization();
        specialization.Samplers.Add(new SamplerSpecialization(0, MirrorOnceBorderAxes: 5, BorderColorType: 2));
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        ShaderPrewarmList.WriteSpecialization(writer, specialization);
        // The bias leads the one sampler that ends the record: 4 bytes, then 3 words and 2 booleans.
        stream.Position = stream.Length - 18;
        writer.Write(recorded);
        stream.Position = 0;
        using var reader = new BinaryReader(stream);
        var read = Assert.Single(ShaderPrewarmList.ReadSpecialization(reader, 16).Samplers);
        Assert.Equal(stream.Length, stream.Position);
        Assert.Equal(biased, read.LodBias);
        Assert.Equal(new SamplerSpecialization(biased, 5, 2), read);

        // The graphics list and the shader corpus keep their records as JSON.
        var json = System.Text.Json.JsonSerializer.Deserialize<SamplerSpecialization>(
            $"{{\"LodBias\":{recorded},\"MirrorOnceBorderAxes\":5,\"BorderColorType\":2}}");
        Assert.Equal(read, json);
        Assert.Equal(read, new SamplerSpecialization { LodBias = recorded, MirrorOnceBorderAxes = 5, BorderColorType = 2 });
        Assert.Contains($"\"LodBias\":{biased}}}", System.Text.Json.JsonSerializer.Serialize(json));
    }

    // The Metal backend's graphics list is named after a fingerprint of every public property its records reach, a stage's
    // binding layout among them. A new name leaves every list behind: a cold start for each title. It may only change with a
    // deliberate format change; what a record does not keep is a field or a method (BindingLayout.BufferWordCount).
    [Fact]
    public void TheGraphicsListKeepsTheNameOfTheRecordedLists() => Assert.Equal("graphics-prewarm-ff183bfa", GraphicsPrewarmList.Stem);

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void RecordedSpecializationPreservesAliasesAndMipStatistics(int changedField)
    {
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);

        ResourceSpecialization expected;
        ulong baselineIdentity;
        ulong changedIdentity;
        using (var list = Open())
        {
            var (seed, code) = Assert.Single(list.LoadedComputes());
            var baseline = seed.Specialization.Clone();
            var image = new ImageSpecialization(ImageNumericClass.Float, ImageDimension.Dim2D,
                1, 0, DescriptorConstants.IdentityDestinationSelect, DescriptorConstants.NoIndex, 0, 0, false);
            baseline.Images.Add(image);
            baseline.Images.Add(image);
            expected = changedField == 3 ? new ResourceSpecialization
            {
                BaseBufferCount = baseline.BaseBufferCount, Buffers = [.. baseline.Buffers],
                Images = [.. baseline.Images], StableImageBindings = true,
            } : baseline.Clone();
            switch (changedField)
            {
                case 0: expected.ImageDescriptorGroups.AddRange([0u, 0u]); break;
                case 1: expected.SamplerDescriptorGroups.AddRange([0u, 0u]); break;
                // The merged image specialization has no MipStatistics; its persisted packed format stands in.
                case 2: expected.Images[0] = expected.Images[0] with { PackedFormat = 1u }; break;
            }

            ComputePrewarmRecord WithSpecialization(ResourceSpecialization specialization) => new()
            {
                Hash = seed.Hash,
                CodeSize = seed.CodeSize,
                Address = seed.Address,
                ContinuationAddressOffset = seed.ContinuationAddressOffset,
                UserDataBase = seed.UserDataBase,
                UserDataCount = seed.UserDataCount,
                PushDataCursor = seed.PushDataCursor,
                Info = seed.Info,
                SystemRegisters = seed.SystemRegisters,
                Specialization = specialization,
            };

            var first = WithSpecialization(baseline);
            var second = WithSpecialization(expected);
            baselineIdentity = ShaderPrewarmList.Identity(first);
            changedIdentity = ShaderPrewarmList.Identity(second);
            Assert.NotEqual(baselineIdentity, changedIdentity);
            list.RecordCompute(code, first);
            list.RecordCompute(code, second);
            list.RecordCompute(code, second);
        }

        using var reloaded = Open();
        var loaded = reloaded.LoadedComputes();
        Assert.Equal(3, loaded.Count); // Seed plus the two distinct variants; duplicate remains deduplicated.
        Assert.Contains(loaded, item => ShaderPrewarmList.Identity(item.Record) == baselineIdentity);
        var restored = Assert.Single(loaded, item => ShaderPrewarmList.Identity(item.Record) == changedIdentity);
        Assert.True(expected.Equals(restored.Record.Specialization));
    }

    [Fact]
    public void RecordedReadsReplayAsMergedRanges()
    {
        var memory = new FakeCpuMemory(PipelineTestGuest.MemoryBase, 0x1000);
        Assert.True(memory.TryWrite(PipelineTestGuest.MemoryBase + 0x100, [1, 2, 3, 4, 5, 6, 7, 8]));
        var recording = new RecordingCpuMemory(memory);
        Span<byte> word = stackalloc byte[4];
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x104, word));
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x100, word));
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x102, word));

        var range = Assert.Single(recording.TakeRanges());
        Assert.Equal(PipelineTestGuest.MemoryBase + 0x100, range.Address);
        Assert.Equal(new byte[] { 1, 2, 3, 4, 5, 6, 7, 8 }, range.Bytes);

        var replay = new ReplayCpuMemory([range]);
        Assert.True(replay.TryRead(PipelineTestGuest.MemoryBase + 0x102, word));
        Assert.Equal(new byte[] { 3, 4, 5, 6 }, word.ToArray());
        Assert.False(replay.TryRead(PipelineTestGuest.MemoryBase + 0x106, word));
    }

    // A program is decoded dword by dword: that must stay one run, however long the program is, and code read out of order
    // (a jump table, a header) is put in its place when the ranges are taken.
    [Fact]
    public void ReadsInOrderExtendOneRun()
    {
        var memory = new FakeCpuMemory(PipelineTestGuest.MemoryBase, 0x1000);
        var code = Enumerable.Range(0, 0x200).Select(static value => (byte)(value * 7)).ToArray();
        Assert.True(memory.TryWrite(PipelineTestGuest.MemoryBase + 0x100, code));
        var recording = new RecordingCpuMemory(memory);
        Span<byte> word = stackalloc byte[4];
        for (var offset = 0; offset < 0x100; offset += word.Length)
        {
            Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x100 + (ulong)offset, word));
            // Looked at again, as an instruction's literal is.
            Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x100 + (ulong)offset, word));
        }

        Assert.Equal(1, recording.RunCount);
        // Nothing read is no range.
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x20, []));
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x280, word));
        Assert.True(recording.TryRead(PipelineTestGuest.MemoryBase + 0x1FE, word));
        Assert.Equal(3, recording.RunCount);

        var ranges = recording.TakeRanges();
        Assert.Equal(0, recording.RunCount);
        Assert.Collection(ranges,
            range =>
            {
                Assert.Equal(PipelineTestGuest.MemoryBase + 0x100, range.Address);
                Assert.Equal(code[..0x102], range.Bytes);
            },
            range =>
            {
                Assert.Equal(PipelineTestGuest.MemoryBase + 0x280, range.Address);
                Assert.Equal(code[0x180..0x184], range.Bytes);
            });
    }

    [Fact]
    public void AListOfAnotherSchemaIsLeftAlone()
    {
        Directory.CreateDirectory(_directory);
        var other = Path.Combine(_directory, "shader-prewarm-deadbeef.bin");
        File.WriteAllBytes(other, [1, 2, 3, 4]);
        using (var list = Open())
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);

        using var reloaded = Open();
        Assert.Equal(1, reloaded.LoadedComputeCount);
        Assert.Equal(new byte[] { 1, 2, 3, 4 }, File.ReadAllBytes(other));
        Assert.NotEqual("shader-prewarm.bin", ShaderPrewarmList.FileName);
    }

    [Fact]
    public void AnUnkeyedListOfThisSchemaIsAdoptedWithItsStamp()
    {
        using (var list = Open())
        {
            CompileAtRuntime(list, BufferDescriptorWords.Format32UInt);
            list.WriteStamp("build-a");
        }

        File.Move(Path.Combine(_directory, ShaderPrewarmList.FileName), Path.Combine(_directory, "shader-prewarm.bin"));
        File.Move(Path.Combine(_directory, ShaderPrewarmList.StampFileName), Path.Combine(_directory, "shader-prewarm.stamp"));
        using var reloaded = Open();
        Assert.Equal(1, reloaded.LoadedComputeCount);
        Assert.True(reloaded.IsStampCurrent("build-a"));
        Assert.True(File.Exists(Path.Combine(_directory, "shader-prewarm.bin")));
    }

    [Fact]
    public void OnlyTheMostRecentlyWrittenListsOfOtherSchemasAreKept()
    {
        Directory.CreateDirectory(_directory);
        var now = DateTime.UtcNow;
        var others = Enumerable.Range(0, ShaderPrewarmList.MaxOtherLists + 2)
            .Select(index => Path.Combine(_directory, $"shader-prewarm-{index:x8}"))
            .ToArray();
        for (var index = 0; index < others.Length; index++)
        {
            File.WriteAllBytes(others[index] + ".bin", [1]);
            File.WriteAllText(others[index] + ".stamp", "stamp");
            File.SetLastWriteTimeUtc(others[index] + ".bin", now.AddMinutes(-index));
        }

        using var list = Open();
        for (var index = 0; index < others.Length; index++)
        {
            var kept = index < ShaderPrewarmList.MaxOtherLists;
            Assert.Equal(kept, File.Exists(others[index] + ".bin"));
            Assert.Equal(kept, File.Exists(others[index] + ".stamp"));
        }

        Assert.True(File.Exists(Path.Combine(_directory, ShaderPrewarmList.FileName)));
    }
}
