// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers.Binary;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;
using Xunit.Abstractions;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A per-lane image descriptor the program builds from two table entries (each lane picks one by a VGPR compare, by a
/// branch or a V_CNDMASK) and then reads in a V_READFIRSTLANE waterfall (upstream ResourceTracker.FirstLaneImages,
/// #1210). The shared plan binds both entries and leaves no captured key (ShaderCompileRequest.AlternateImageSlots):
/// the access compares its eight live descriptor SGPRs with the alternate entry's table words and reads that entry's
/// image when they match. Metal twin of upstream LayoutImageShaderTests.PerLaneImageDescriptorWordsSelectTheirOwnTexture
/// (same program, same descriptors, same expected texels); the helpers are copied from the shared tests' ResourceTestProgram.
/// </summary>
public sealed class MetalFirstLaneImageTests(ITestOutputHelper output)
{
    private const uint NullOperand = 125;
    private const ulong Hash = 0x1234_5678_9ABC_DEF0;

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, true, true)]
    [InlineData(false, false, false, false)]
    [InlineData(true, true, false, false)]
    public void PerLaneImageDescriptorWordsSelectTheirOwnTexture(bool branch, bool skipEmpty, bool sameAddress, bool repeat = true)
    {
        var (snapshot, request) = Prepare(branch, skipEmpty, sameAddress, repeat);
        Assert.NotEmpty(request.AlternateImageSlots);
        Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
        if (Environment.GetEnvironmentVariable("SHARPEMU_TEST_REQUIRE_DEVICE") != "1")
        {
            output.WriteLine("Execution requires the exclusive Metal device gate.");
            return;
        }

        Assert.True(MetalNative.TryCompileLibrary(shader!.Source, out var library, out error), error);
        // One 1x1 texture per bound image: 11 for the descriptor whose first word is 0x1000 (or, with sameAddress, whose
        // third word is 0), 22 for the other one, zero for an empty one.
        var textures = new nint[snapshot.Images.Length];
        for (var index = 0; index < textures.Length; index++)
        {
            var words = snapshot.Images[index];
            var value = words.All(static word => word == 0) ? 0u
                : (sameAddress ? words[2] == 0 : words[0] == 0x1000) ? 11u : 22u;
            textures[index] = MetalNative.CreateTexelTexture(MetalNative.PixelFormatRgba32Uint, MetalNative.TextureType2D, 1,
                [value, value, value, value]);
        }

        var layout = request.Bindings;
        var shaderData = new uint[Math.Max(layout.ShaderDataDwordCount, 1)];
        uint[] userData = [0x1000, 0];
        for (var index = 0; index < layout.UserDataRegisters.Count; index++)
            shaderData[index] = userData[(int)layout.UserDataRegisters[index]];
        var pushData = new byte[PushData.ByteSize];
        if (layout.UsesPushData)
        {
            for (var index = 0; index < layout.ShaderDataDwordCount; index++)
                BinaryPrimitives.WriteUInt32LittleEndian(pushData.AsSpan((int)(layout.PushDataStartDword + index) * 4), shaderData[index]);
        }

        var tables = new List<DeviceTable>
        {
            MetalNative.CreateWordTable(DescriptorBindingKind.FlattenedResourceTable, snapshot.FlattenedResourceTable),
            MetalNative.CreateWordTable(DescriptorBindingKind.ShaderData, shaderData),
        };
        Assert.True(MetalNative.TryExecuteWithArgumentBuffer(library, shader.EntryPoint, new byte[64 * 4], pushData,
            shader.ArgumentLayout!, 64, out var result, out _, out error, tables: tables,
            textureOfElement: (kind, element) => textures[(int)layout.Find(kind)!.Resources[element]]), error);
        for (var lane = 0; lane < 64; lane++)
        {
            var expected = lane % 2 == 0 ? 11u : repeat ? 22u : 0u;
            Assert.True(expected == BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 4)),
                $"lane {lane}: expected {expected}, read {BinaryPrimitives.ReadUInt32LittleEndian(result.AsSpan(lane * 4))}");
        }
    }

    // Upstream's program: lane bit 0 picks the descriptor at 0x1000+344 (odd lanes: v0 & 1 == 0 is false) or 0x1000+376.
    private static (ResourceSnapshot Snapshot, ShaderCompileRequest Request) Prepare(bool branch, bool skipEmpty, bool sameAddress, bool repeat)
    {
        var ops = new List<Gen5ShaderInstruction>();
        uint Add(Gen5ShaderInstruction i)
        {
            var pc = (uint)ops.Count * 8;
            ops.Add(i with { Pc = pc });
            return pc;
        }
        Add(MoveVector(0, 4, 0));
        Add(ScalarLoad(0, 0, 32, 8, 344));
        Add(ScalarLoad(0, 0, 40, 8, 376));
        Add(Vop2(0, "VAndB32", 3, Operand(1), Gen5Operand.Vector(0)));
        Add(Vopc(0, "VCmpEqU32", Operand(0), 3));
        Add(Sop1(0, "SMovB64", 30, Gen5Operand.Scalar(126)));
        if (branch)
        {
            Add(Sop1(0, "SAndSaveexecB64", 26, Gen5Operand.Scalar(106)));
            if (skipEmpty) Add(Branch(0, "SCbranchExecz", 17));
            for (uint i = 0; i < 8; i++) Add(MoveVectorFromScalar(0, 8 + i, 32 + i));
            Add(Sop2(0, "SXorB64", 126, Gen5Operand.Scalar(26), Gen5Operand.Scalar(126)));
            if (skipEmpty) Add(Branch(0, "SCbranchExecz", 17));
            for (uint i = 0; i < 8; i++) Add(MoveVectorFromScalar(0, 8 + i, 40 + i));
            Add(Sop1(0, "SMovB64", 126, Gen5Operand.Scalar(30)));
        }
        else
        {
            for (uint i = 0; i < 8; i++)
                Add(Vop3(0, "VCndmaskB32", 8 + i, Gen5Operand.Scalar(40 + i), Gen5Operand.Scalar(32 + i), Gen5Operand.Scalar(106)));
        }
        var loop = Add(ReadFirstLane(0, 48, 8));
        for (uint i = 1; i < 8; i++) Add(ReadFirstLane(0, 48 + i, 8 + i));
        Add(Sop1(0, "SMovB64", 24, Gen5Operand.Scalar(126)));
        for (uint i = 0; i < 8; i++)
        {
            Add(Vopc(0, "VCmpEqU32", Gen5Operand.Scalar(48 + i), 8 + i));
            Add(Sop2(0, "SAndB64", 24, Gen5Operand.Scalar(24), Gen5Operand.Scalar(106)));
        }
        Add(Sop1(0, "SAndSaveexecB64", 28, Gen5Operand.Scalar(24)));
        Add(MoveVector(0, 1, 0));
        Add(MoveVector(0, 2, 0));
        Add(Image(0, "ImageLoad", 48, dmask: 1, vectorAddress: 1));
        Add(Sop2(0, "SXorB64", 126, Gen5Operand.Scalar(28), Gen5Operand.Scalar(126)));
        var back = (uint)ops.Count * 8;
        if (repeat) Add(Branch(0, "SCbranchExecnz", (short)(((int)loop - (int)back - 4) / 4)));
        Add(Sop1(0, "SMovB64", 126, Gen5Operand.Scalar(30)));
        Add(MoveScalar(0, 20, 0));
        Add(MoveScalar(0, 21, 0));
        Add(MoveScalar(0, 22, 256));
        Add(MoveScalar(0, 23, 0));
        Add(Vop2(0, "VLshlrevB32", 5, Operand(2), Gen5Operand.Vector(0)));
        Add(BufferAccess(0, "BufferStoreDword", 20, vectorData: 4, offsetEnabled: true, vectorAddress: 5));
        Add(EndProgram(0));
        bool Descriptor(ulong address, out uint word)
        {
            if (!ReadDescriptor(address, out word)) return false;
            if (sameAddress && address == 0x1000 + 376) word = 0x1000;
            if (sameAddress && address == 0x1000 + 376 + 8) word = 1;
            return true;
        }

        var program = new Gen5ShaderProgram(0, [.. ops]);
        var plan = ShaderResourcePlan.Extract(program, ShaderStage.Compute, Hash, 0, 2);
        var snapshot = new ResourceSnapshot();
        var specialization = new ResourceSpecialization();
        Assert.True(ResourceMaterializer.Materialize(plan, new ResourceRuntimeInputs { UserData = [0x1000, 0], ReadCleanMemory = Descriptor },
            ref snapshot, ref specialization));
        var resources = ResourceMaterializer.ApplyTo(plan, specialization);
        var layout = BindingLayout.Allocate(resources.Info, BindingLayout.CollectUserDataRegisters(program, 0, 2),
            false, ShaderCompileRequest.RequiresFlattenedTable(plan, resources), false);
        return (snapshot, new ShaderCompileRequest(plan, resources, layout)
        {
            LocalSizeX = 64, ThreadCountX = 64, WaveSize = 64, HostComputeSubgroup32 = true,
        });
    }

    // Upstream DirectImageTableTests.ReadDescriptor: 32-byte 32_UINT 2D records from 0x1000+312, the even ones at
    // 0x2000 and the odd ones at 0x1000.
    private static bool ReadDescriptor(ulong address, out uint word)
    {
        word = 0;
        if (address < 0x1000 + 312 || address >= 0x1000 + 344 + 32 * 32) return false;
        var offset = address - 0x1000 - 312;
        var record = offset / 32;
        var component = offset % 32 / 4;
        word = component switch
        {
            0 => (record & 1) == 0 ? 0x2000u : 0x1000u,
            1 => 20u << 20,
            3 => 0xFACu | (9u << 28),
            _ => 0,
        };
        return true;
    }

    private static Gen5Operand Operand(uint value) =>
        value <= 64 ? Gen5Operand.Source(128 + value) : new(Gen5OperandKind.LiteralConstant, value);

    private static Gen5ShaderInstruction EndProgram(uint pc) =>
        new(pc, Gen5ShaderEncoding.Sopp, "SEndpgm", [0xBF810000], [], [], null);

    private static Gen5ShaderInstruction Branch(uint pc, string opcode, short wordOffset) =>
        new(pc, Gen5ShaderEncoding.Sopp, opcode, [unchecked((uint)(ushort)wordOffset)], [], [], null);

    private static Gen5ShaderInstruction MoveScalar(uint pc, uint destination, uint value) =>
        new(pc, Gen5ShaderEncoding.Sop1, "SMovB32", [0u], [Operand(value)], [Gen5Operand.Scalar(destination)], null);

    private static Gen5ShaderInstruction Sop1(uint pc, string opcode, uint destination, Gen5Operand source) =>
        new(pc, Gen5ShaderEncoding.Sop1, opcode, [0u], [source], [Gen5Operand.Scalar(destination)], null);

    private static Gen5ShaderInstruction Sop2(uint pc, string opcode, uint destination, Gen5Operand source0, Gen5Operand source1) =>
        new(pc, Gen5ShaderEncoding.Sop2, opcode, [0u], [source0, source1], [Gen5Operand.Scalar(destination)], null);

    private static Gen5ShaderInstruction Vop1(uint pc, string opcode, uint destination, Gen5Operand source) =>
        new(pc, Gen5ShaderEncoding.Vop1, opcode, [0u], [source], [Gen5Operand.Vector(destination)], null);

    private static Gen5ShaderInstruction Vop2(uint pc, string opcode, uint destination, Gen5Operand source0, Gen5Operand source1) =>
        new(pc, Gen5ShaderEncoding.Vop2, opcode, [0u], [source0, source1], [Gen5Operand.Vector(destination)], null);

    private static Gen5ShaderInstruction Vopc(uint pc, string opcode, Gen5Operand source0, uint vectorSource1) =>
        new(pc, Gen5ShaderEncoding.Vopc, opcode, [0u], [source0, Gen5Operand.Vector(vectorSource1)], [], null);

    private static Gen5ShaderInstruction Vop3(uint pc, string opcode, uint destination, params Gen5Operand[] sources) =>
        new(pc, Gen5ShaderEncoding.Vop3, opcode, [0u, 0u], sources, [Gen5Operand.Vector(destination)],
            new Gen5Vop3Control(0, 0, 0, false, 0, null));

    private static Gen5ShaderInstruction ReadFirstLane(uint pc, uint scalarDestination, uint vectorSource) =>
        new(pc, Gen5ShaderEncoding.Vop1, "VReadfirstlaneB32", [0u], [Gen5Operand.Vector(vectorSource)], [Gen5Operand.Scalar(scalarDestination)], null);

    private static Gen5ShaderInstruction ScalarLoad(uint pc, uint baseRegister, uint destination, uint count, int immediateOffset) =>
        new(pc, Gen5ShaderEncoding.Smem, count == 1 ? "SLoadDword" : $"SLoadDwordx{count}", [0u, 0u],
            [Gen5Operand.Scalar(baseRegister), Gen5Operand.Source(NullOperand)],
            Enumerable.Range((int)destination, (int)count).Select(index => Gen5Operand.Scalar((uint)index)).ToArray(),
            new Gen5ScalarMemoryControl(count, immediateOffset, null));

    private static Gen5ShaderInstruction BufferAccess(uint pc, string opcode, uint resourceRegister, uint vectorData, bool offsetEnabled, uint vectorAddress) =>
        new(pc, Gen5ShaderEncoding.Mubuf, opcode, [0u, 0u],
            [Gen5Operand.Vector(vectorAddress), Gen5Operand.Scalar(resourceRegister), Gen5Operand.Source(NullOperand), Gen5Operand.Vector(vectorData)],
            [], new Gen5BufferMemoryControl(1, vectorAddress, vectorData, resourceRegister, 0, false, offsetEnabled, Glc: false, Slc: false));

    private static Gen5ShaderInstruction Image(uint pc, string opcode, uint resourceRegister, uint dmask, uint vectorAddress)
    {
        var addressRegisters = new uint[] { vectorAddress, vectorAddress + 1, vectorAddress + 2 };
        var control = new Gen5ImageControl(dmask, vectorAddress, addressRegisters, 4, resourceRegister, 0, 1,
            false, Glc: false, Slc: false, A16: false, D16: false);
        return new Gen5ShaderInstruction(pc, Gen5ShaderEncoding.Mimg, opcode, [0u, 0u],
            [Gen5Operand.Vector(vectorAddress), Gen5Operand.Scalar(resourceRegister), Gen5Operand.Scalar(0)], [Gen5Operand.Vector(4)], control);
    }

    private static Gen5ShaderInstruction MoveVector(uint pc, uint destination, uint value) =>
        Vop1(pc, "VMovB32", destination, Operand(value));

    private static Gen5ShaderInstruction MoveVectorFromScalar(uint pc, uint destination, uint scalarRegister) =>
        Vop1(pc, "VMovB32", destination, Gen5Operand.Scalar(scalarRegister));
}
