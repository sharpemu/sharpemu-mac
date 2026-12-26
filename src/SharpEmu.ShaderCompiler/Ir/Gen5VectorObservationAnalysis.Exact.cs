// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Ir;

public static partial class Gen5VectorObservationAnalysis
{
    /// <summary>
    /// The effect with exact register sets for the instructions the plain description only bounds. That one
    /// counts sixteen address and five data registers for every image instruction, two address registers for
    /// every buffer access, and the destination of every load and DPP write as read, so a value an instruction
    /// never touches, or a load overwrites whole, stays live above it. Here:
    /// an image or buffer access reads the address registers its operands take (<see cref="Gen5ImageOpcodes.AddressDwords"/>),
    /// and a load that writes whole registers replaces them like an ALU write (not D16, whose odd half is kept,
    /// nor the status dword of a TFE/LWE load);
    /// a DPP operand without FI is read from lanes EXEC has on only (one that is off reads as 0), so it is a read of
    /// active lanes, not one of every lane; and a DPP write every row and bank lets through, with BOUND_CTRL for the
    /// sources that are off, replaces its destination.
    /// </summary>
    /// <remarks>A backend that uses this must emit no register read it does not name: the Metal translator checks
    /// its text for that (Gen5MslTranslator.ExecGuard.cs).</remarks>
    internal static bool TryDescribeExact(Gen5ShaderInstruction instruction, out Effect effect)
    {
        if (!TryDescribe(instruction, laneLocalImageAddresses: true, out effect))
        {
            return false;
        }

        effect = instruction.Control switch
        {
            Gen5ImageControl image when instruction.Encoding == Gen5ShaderEncoding.Mimg => ExactImage(instruction.Opcode, image, effect),
            Gen5BufferMemoryControl { Lds: false } buffer => ExactBuffer(instruction.Opcode, buffer, effect),
            Gen5GlobalMemoryControl when instruction.Opcode.StartsWith("GlobalLoad", StringComparison.Ordinal) => ExactGlobalLoad(instruction, effect),
            Gen5DppControl or Gen5Dpp8Control => ExactDpp(instruction, effect),
            _ => effect,
        };
        return true;
    }

    /// <summary>
    /// V_MOVRELS_B32: a move from the register M0 selects at run time, (S0 + M0) modulo the register file, into the one its
    /// destination names. Each running lane reads its own copy of one of the registers <paramref name="offsets"/> (the M0
    /// values, <see cref="Gen5MoveRelativeOffsets"/>) reach, or of any when they are not known, and all of those count
    /// as read; the destination is replaced like any move's. <see cref="TryDescribe"/> refuses every relative move, and
    /// with it the whole program. The forms with a relative destination write a register nothing names, and stay refused.
    /// </summary>
    internal static bool TryDescribeRelativeRead(Gen5ShaderInstruction instruction, uint[]? offsets, out Effect effect)
    {
        effect = default;
        if (instruction.Opcode != "VMovrelsB32" || instruction.Control is Gen5DppControl or Gen5Dpp8Control ||
            instruction.Sources is not [{ Kind: Gen5OperandKind.VectorRegister } source, ..] ||
            instruction.Destinations is not [{ Kind: Gen5OperandKind.VectorRegister } destination, ..])
        {
            return false;
        }

        var reads = new VectorRegisterSet(UInt128.MaxValue, UInt128.MaxValue);
        if (offsets is { Length: > 0 })
        {
            reads = default;
            foreach (var offset in offsets)
            {
                reads = reads.With((source.Value + offset) & 255);
            }
        }

        var written = default(VectorRegisterSet).With(destination.Value);
        var whole = !KeepsPartOfDestination(instruction);
        effect = new Effect(whole ? reads : reads.Union(written), default, written, whole ? written : default, DescribeExec(instruction));
        return true;
    }

    /// <summary>The registers an instruction reads in any lane and those it replaces whole in the lanes it runs, where
    /// <see cref="TryDescribeExact"/> names them rather than bounding them: what a backend's emitted text is checked
    /// against.</summary>
    public static bool TryGetExactRegisters(Gen5ShaderInstruction instruction, out VectorRegisterSet reads, out VectorRegisterSet replaced)
    {
        reads = replaced = default;
        if (!IsDescribedExactly(instruction) || !TryDescribeExact(instruction, out var effect))
        {
            return false;
        }

        reads = effect.Reads.Union(effect.CrossReads);
        replaced = effect.FullWrites;
        return true;
    }

    private static bool IsDescribedExactly(Gen5ShaderInstruction instruction) => instruction.Control switch
    {
        Gen5ImageControl => instruction.Encoding == Gen5ShaderEncoding.Mimg && IsExactImage(Gen5ImageOpcodes.FlagsOf(instruction.Opcode)),
        Gen5BufferMemoryControl { Lds: false } => !instruction.Opcode.Contains("Atomic", StringComparison.Ordinal),
        Gen5GlobalMemoryControl => instruction.Opcode.StartsWith("GlobalLoad", StringComparison.Ordinal),
        _ => false,
    };

    private static bool IsExactImage(Gen5ImageOp flags) =>
        (flags & (Gen5ImageOp.Load | Gen5ImageOp.Store | Gen5ImageOp.Sample | Gen5ImageOp.Gather |
            Gen5ImageOp.GetResinfo | Gen5ImageOp.GetLod | Gen5ImageOp.MsaaLoad)) != 0;

    private static VectorRegisterSet Range(uint first, uint count)
    {
        var registers = default(VectorRegisterSet);
        for (var offset = 0u; offset < count; offset++)
        {
            registers = registers.With(first + offset);
        }

        return registers;
    }

    private static Effect ExactImage(string opcode, Gen5ImageControl image, in Effect effect)
    {
        var flags = Gen5ImageOpcodes.FlagsOf(opcode);
        if (!IsExactImage(flags))
        {
            return effect;
        }

        var addresses = default(VectorRegisterSet);
        for (var dword = 0; dword < Gen5ImageOpcodes.AddressDwords(opcode, image); dword++)
        {
            addresses = addresses.With(image.GetAddressRegister(dword));
        }

        var cross = ReadsNeighbourAddresses(opcode) ? addresses : default;
        if ((flags & Gen5ImageOp.Store) != 0)
        {
            return effect with { Reads = addresses.Union(Range(image.VectorData, 4)), CrossReads = cross };
        }

        var count = Gen5ImageOpcodes.ResultDwords(opcode, image.Dmask, image.D16);
        var writes = Range(image.VectorData, count + (image.Tfe || image.Lwe || count == 0 ? 1u : 0u));
        var full = Range(image.VectorData, image.D16 ? 0 : count);
        return new Effect(addresses.Union(writes.Except(full)), cross, writes, full, effect.Exec);
    }

    private static Effect ExactBuffer(string opcode, Gen5BufferMemoryControl buffer, in Effect effect)
    {
        var count = Math.Max(buffer.DwordCount, 1);
        var addresses = Range(buffer.VectorAddress, (buffer.IndexEnabled ? 1u : 0u) + (buffer.OffsetEnabled ? 1u : 0u));
        if (opcode.Contains("Atomic", StringComparison.Ordinal))
        {
            return effect;
        }

        if (!opcode.Contains("Load", StringComparison.Ordinal))
        {
            return effect with { Reads = addresses.Union(Range(buffer.VectorData, count)) };
        }

        var writes = Range(buffer.VectorData, count + (buffer.Tfe ? 1u : 0u));
        var full = opcode.Contains("D16", StringComparison.Ordinal) ? default : Range(buffer.VectorData, count);
        return new Effect(addresses.Union(writes.Except(full)), default, writes, full, effect.Exec);
    }

    private static Effect ExactGlobalLoad(Gen5ShaderInstruction instruction, in Effect effect)
    {
        var reads = VectorSources(instruction);
        if (instruction.Control is Gen5GlobalMemoryControl { AddThreadId: false } control && (control.UsesFlatAddress || control.ScalarAddress >= 125))
        {
            // Without an SADDR the address is a pair of VGPRs, of which the operand names the first (RDNA2 ISA 9.1). Left
            // out, the backend's check found the second one read and gave up the exact analysis for the whole program.
            reads = reads.Union(Range(control.VectorAddress, 2));
        }

        return instruction.Opcode.Contains("D16", StringComparison.Ordinal)
            ? effect
            : effect with { Reads = reads, FullWrites = effect.Writes };
    }

    private static Effect ExactDpp(Gen5ShaderInstruction instruction, in Effect effect)
    {
        var fetchesInactive = instruction.Control is Gen5DppControl { FetchInactive: true } or Gen5Dpp8Control { FetchInactive: true };
        var described = fetchesInactive ? effect : effect with { CrossReads = default };
        if (effect.Writes.IsEmpty || instruction.Opcode.Contains("64", StringComparison.Ordinal) || KeepsPartOfDestination(instruction) ||
            instruction.Control is not Gen5DppControl { RowMask: 0xF, BankMask: 0xF, BoundControl: true })
        {
            return described;
        }

        return described with { Reads = VectorSources(instruction), FullWrites = effect.Writes };
    }

    private static VectorRegisterSet VectorSources(Gen5ShaderInstruction instruction)
    {
        var reads = default(VectorRegisterSet);
        foreach (var source in instruction.Sources)
        {
            if (source.Kind == Gen5OperandKind.VectorRegister)
            {
                reads = reads.With(source.Value);
            }
        }

        return reads;
    }
}
