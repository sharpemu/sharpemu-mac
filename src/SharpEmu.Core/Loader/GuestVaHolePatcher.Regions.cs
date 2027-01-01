// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Iced.Intel;
using SharpEmu.Core.Memory;
using SharpEmu.Libs.Ampr;
using SharpEmu.Libs.Kernel;

namespace SharpEmu.Core.Loader;

// Ghost of Tsushima's engine lays the whole user area out itself. Some arenas it maps in one piece, each with a one-entry
// batch (FindArenaBaseSites). The rest are regions: a descriptor with a base and a size goes into a tree, and whatever is
// mapped in a region later has an address that tree gave out. So the bases in the code are the only addresses it starts
// from, and when all of them move by one amount, so does every address derived from them.
//
// What does not follow by itself is code that tells arenas apart by an address:
//  - "address - 0x10_0000_0000", whose upper half says in which 4 GiB from the start of the user area the address lies.
//    Memory goes back to the arena this picks, so with only the bases moved it would silently never be freed;
//  - a texture descriptor (which holds an address / 256) compared with an arena's base.
// Those constants move too. A constant of that kind in a shape not known here means there is something about this build
// the loader does not understand, and then nothing moves and the title stays translated: half a move is worse than none.
//
// The same values also occur as pairs of 32-bit numbers (an empty list that grows by 20 is 0x14_0000_0000), as bit masks
// and as limits for the difference above. None of those is an address, and none is touched.
internal static partial class GuestVaHolePatcher
{
    // mov qword [rbx+0x20], 0, in the middle of a region descriptor.
    private static ReadOnlySpan<byte> RegionDescriptorClear => [0x48, 0xC7, 0x43, 0x20, 0x00, 0x00, 0x00, 0x00];

    private const int RegionClearAt = 14;
    private const int RegionSizeAt = 30;

    // SizeImmediate is where a literal size is in the code, or -1 for one that is computed there.
    internal readonly record struct RegionSite(int Offset, ulong Base, ulong Size, int SizeImmediate);

    internal readonly record struct CodeEdit(int Offset, byte[] Bytes, string Text);

    // Null when this code has no regions. Refusal names what is not understood about it.
    internal sealed record RegionPlan(IReadOnlyList<CodeEdit> Edits, string? Refusal);

    internal static RegionPlan? PlanRegionMoves(ReadOnlySpan<byte> code, IReadOnlyList<ArenaBaseSite> sites, ulong shift)
    {
        string? refusal = null;
        var regions = FindRegions(code, ref refusal);
        if (regions.Count == 0)
        {
            return null;
        }

        var edits = new List<CodeEdit>();
        var bases = new HashSet<ulong>();
        foreach (var site in sites)
        {
            bases.Add(site.Base);
            if (unchecked(site.Base + shift) >= GuestVaHole.UserRangeEnd)
            {
                refusal ??= $"the arena at 0x{site.Base:X} does not fit where it would move";
            }
        }

        // The console's AMM area lies in the engine's last region, so a title with that region does not use the area, and
        // arenas may move to where it would be.
        var reachesTheEnd = false;
        foreach (var region in regions)
        {
            bases.Add(region.Base);
            reachesTheEnd |= region.Base <= AmprExports.AmmAreaStart && region.Base + region.Size >= AmprExports.AmmMultimapAreaEnd;
            var moved = unchecked(region.Base + shift);
            // The user range ends where it did, so a region that reached its end gets smaller.
            var size = moved < GuestVaHole.UserRangeEnd ? Math.Min(region.Size, GuestVaHole.UserRangeEnd - moved) : 0;
            if (size == 0 || (size != region.Size && region.SizeImmediate < 0))
            {
                refusal ??= $"the region at 0x{region.Base:X} does not fit where it would move";
                continue;
            }

            edits.Add(new CodeEdit(region.Offset + 2, BitConverter.GetBytes(moved), $"region base 0x{region.Base:X} -> 0x{moved:X}"));
            if (size != region.Size)
            {
                edits.Add(new CodeEdit(region.SizeImmediate, BitConverter.GetBytes(size), $"region size 0x{region.Size:X} -> 0x{size:X}"));
            }
        }

        if (!reachesTheEnd)
        {
            refusal ??= "its regions do not cover the rest of the user area";
        }

        foreach (var arena in bases)
        {
            FindArenaDistances(code, arena, shift, edits, ref refusal);
        }

        FindDescriptorTests(code, bases, shift, edits, ref refusal);
        return new RegionPlan(edits, refusal);
    }

    // movabs rax, base; vmovups/vmovdqu [rbx], ymm0; mov qword [rbx+0x20], 0; vxorps/vpxor xmm0, xmm0, xmm0;
    // mov [rbx+0x28], rax; movabs rax, size (or lea rax, [constant+disp32]); mov [rbx+0x30], rax; mov dword [rbx+0x38], 0x1000000
    private static List<RegionSite> FindRegions(ReadOnlySpan<byte> code, ref string? refusal)
    {
        var regions = new List<RegionSite>();
        for (var at = 0; code[at..].IndexOf(RegionDescriptorClear) is >= 0 and var next; at += next + 1)
        {
            var offset = at + next - RegionClearAt;
            if (offset < 0 || offset + RegionSizeAt > code.Length || code[offset] != 0x48 || code[offset + 1] != 0xB8 ||
                !IsClearedBlockStore(code.Slice(offset + 10, 4)) || !IsClearedXmm0(code.Slice(offset + 22, 4)) ||
                !code.Slice(offset + 26, 4).SequenceEqual<byte>([0x48, 0x89, 0x43, 0x28]))
            {
                continue;
            }

            var regionBase = BitConverter.ToUInt64(code.Slice(offset + 2, 8));
            if (!IsArenaBase(regionBase))
            {
                continue;
            }

            ReadOnlySpan<byte> end = [0x48, 0x89, 0x43, 0x30, 0xC7, 0x43, 0x38, 0x00, 0x00, 0x00, 0x01];
            var sizeAt = offset + RegionSizeAt;
            if (StartsWith(code, sizeAt, [0x48, 0xB8]) && StartsWith(code, sizeAt + 10, end))
            {
                regions.Add(new RegionSite(offset, regionBase, BitConverter.ToUInt64(code.Slice(sizeAt + 2, 8)), sizeAt + 2));
            }
            else if (StartsWith(code, sizeAt + 7, end) && TryReadComputedSize(code, sizeAt, out var size))
            {
                regions.Add(new RegionSite(offset, regionBase, size, -1));
            }
            else
            {
                refusal ??= $"what the code at +0x{offset:X} describes at 0x{regionBase:X} is not known";
            }
        }

        return regions;
    }

    private static bool IsClearedBlockStore(ReadOnlySpan<byte> store) =>
        store.SequenceEqual<byte>([0xC5, 0xFC, 0x11, 0x03]) || store.SequenceEqual<byte>([0xC5, 0xFE, 0x7F, 0x03]);

    private static bool IsClearedXmm0(ReadOnlySpan<byte> clear) =>
        clear.SequenceEqual<byte>([0xC5, 0xF8, 0x57, 0xC0]) || clear.SequenceEqual<byte>([0xC5, 0xF9, 0xEF, 0xC0]);

    private static bool IsArenaBase(ulong value) => value is >= WindowStart and < WindowEnd && value % ArenaAlignment == 0;

    private static bool StartsWith(ReadOnlySpan<byte> code, int at, ReadOnlySpan<byte> bytes) =>
        at >= 0 && at <= code.Length - bytes.Length && code.Slice(at, bytes.Length).SequenceEqual(bytes);

    // lea rax, [r64+disp32] with the register loaded shortly before: compilers reuse one constant for two.
    private static bool TryReadComputedSize(ReadOnlySpan<byte> code, int at, out ulong size)
    {
        const int reach = 96;
        size = 0;
        if (code[at] is not (0x48 or 0x49) || code[at + 1] != 0x8D || (code[at + 2] & 0xF8) != 0x80 || (code[at + 2] & 7) == 4)
        {
            return false;
        }

        var number = (code[at + 2] & 7) | ((code[at] & 1) << 3);
        for (var load = at - 10; load >= Math.Max(0, at - reach); load--)
        {
            if (code[load] == (0x48 | (number >> 3)) && code[load + 1] == (0xB8 | (number & 7)) && Survives(code, load, at, Register.RAX + number))
            {
                size = unchecked(BitConverter.ToUInt64(code.Slice(load + 2, 8)) + (ulong)BitConverter.ToInt32(code.Slice(at + 3, 4)));
                return true;
            }
        }

        return false;
    }

    // Whether the constant loaded at one place is still in its register at another, with only straight code between.
    private static bool Survives(ReadOnlySpan<byte> code, int load, int until, Register register)
    {
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code[load..until].ToArray()));
        decoder.Decode(out _);
        var info = new InstructionInfoFactory();
        while (decoder.IP < (ulong)(until - load))
        {
            decoder.Decode(out var instruction);
            if (instruction.IsInvalid || instruction.FlowControl != FlowControl.Next || Writes(info, in instruction, register))
            {
                return false;
            }
        }

        return true;
    }

    private static bool Writes(InstructionInfoFactory info, in Instruction instruction, Register register) =>
        Uses(info, in instruction, register, static access => access is not (OpAccess.Read or OpAccess.CondRead or OpAccess.NoMemAccess));

    private static bool Reads(InstructionInfoFactory info, in Instruction instruction, Register register) =>
        Uses(info, in instruction, register, static access => access is not (OpAccess.Write or OpAccess.CondWrite or OpAccess.NoMemAccess));

    private static bool Uses(InstructionInfoFactory info, in Instruction instruction, Register register, Func<OpAccess, bool> matches)
    {
        foreach (var used in info.GetInfo(instruction).GetUsedRegisters())
        {
            if (used.Register.GetFullRegister() == register && matches(used.Access))
            {
                return true;
            }
        }

        return false;
    }

    // movabs r64, -base, wherever it is.
    private static void FindArenaDistances(ReadOnlySpan<byte> code, ulong arena, ulong shift, List<CodeEdit> edits, ref string? refusal)
    {
        ReadOnlySpan<byte> negated = BitConverter.GetBytes(unchecked(0 - arena));
        for (var at = 0; code[at..].IndexOf(negated) is >= 0 and var next; at += next + 1)
        {
            var offset = at + next - 2;
            if (offset < 0 || code[offset] is not (0x48 or 0x49) || code[offset + 1] is < 0xB8 or > 0xBF)
            {
                continue;
            }

            if (!SelectsArena(code, offset))
            {
                refusal ??= $"what the code at +0x{offset:X} does with -0x{arena:X} is not known";
                continue;
            }

            var moved = unchecked(arena + shift);
            edits.Add(new CodeEdit(offset + 2, BitConverter.GetBytes(unchecked(0 - moved)), $"arena index counted from 0x{arena:X} -> 0x{moved:X}"));
        }
    }

    // Whether the constant loaded here is added to a value and the sum's upper half is what the code goes on with: the first
    // use of the register is as one term of an add or a lea, and the sum, or a copy of it, is shifted right by 32.
    private static bool SelectsArena(ReadOnlySpan<byte> code, int offset)
    {
        var length = Math.Min(160, code.Length - offset);
        var decoder = Decoder.Create(64, new ByteArrayCodeReader(code.Slice(offset, length).ToArray()));
        decoder.Decode(out var load);
        var constant = load.Op0Register;
        var info = new InstructionInfoFactory();
        var sums = new HashSet<Register>();
        for (var count = 0; count < 24 && decoder.IP < (ulong)length; count++)
        {
            decoder.Decode(out var instruction);
            if (instruction.IsInvalid || instruction.FlowControl is not (FlowControl.Next or FlowControl.ConditionalBranch))
            {
                return false;
            }

            var target = instruction.Op0Kind == OpKind.Register ? instruction.Op0Register : Register.None;
            if (instruction.Mnemonic == Mnemonic.Shr && sums.Contains(target) && instruction.Op1Kind == OpKind.Immediate8 && instruction.Immediate8 == 32)
            {
                return true;
            }

            if (sums.Count == 0 && Reads(info, in instruction, constant))
            {
                var isSum = instruction.Mnemonic switch
                {
                    Mnemonic.Add => target.IsGPR64() && instruction.Op1Kind == OpKind.Register && instruction.Op1Register != target,
                    Mnemonic.Lea => target.IsGPR64() && instruction.MemoryDisplacement64 == 0 && instruction.MemoryBase != instruction.MemoryIndex &&
                        instruction.MemoryBase.IsGPR64() && instruction.MemoryIndex.IsGPR64() && instruction.MemoryIndexScale == 1,
                    _ => false,
                };
                if (!isSum)
                {
                    return false;
                }

                sums.Add(target);
                continue;
            }

            if (instruction.Mnemonic == Mnemonic.Mov && target.IsGPR64() && instruction.Op1Kind == OpKind.Register && sums.Contains(instruction.Op1Register))
            {
                sums.Add(target);
                continue;
            }

            if (sums.Count == 0 && Writes(info, in instruction, constant))
            {
                return false;
            }

            sums.RemoveWhere(sum => Writes(info, in instruction, sum));
        }

        return false;
    }

    // and r64, -0x1000000; cmp r64, base >> 8; je/jne - the arena of a texture descriptor's address. The scan does not know
    // where instructions begin, so the bytes of two others can look like the compare; without the mask that only makes the
    // title stay as it is.
    private static void FindDescriptorTests(ReadOnlySpan<byte> code, HashSet<ulong> bases, ulong shift, List<CodeEdit> edits, ref string? refusal)
    {
        for (var offset = 0; offset + 6 <= code.Length; offset++)
        {
            if (code[offset] is not (0x48 or 0x49))
            {
                continue;
            }

            var opcodeLength = code[offset] == 0x48 && code[offset + 1] == 0x3D ? 1 : code[offset + 1] == 0x81 && code[offset + 2] >= 0xF8 ? 2 : 0;
            var end = offset + 1 + opcodeLength + sizeof(uint);
            if (opcodeLength == 0 || end > code.Length)
            {
                continue;
            }

            var arena = (ulong)BitConverter.ToUInt32(code.Slice(end - sizeof(uint), sizeof(uint))) << 8;
            if (!IsArenaBase(arena))
            {
                continue;
            }

            var number = opcodeLength == 1 ? 0 : code[offset + 2] & 7;
            var masked = StartsWith(code, offset - 7, [code[offset], 0x81, (byte)(0xE0 | number), 0x00, 0x00, 0x00, 0xFF]) ||
                (code[offset] == 0x48 && number == 0 && StartsWith(code, offset - 6, [0x48, 0x25, 0x00, 0x00, 0x00, 0xFF]));
            var tested = StartsWith(code, end, [0x74]) || StartsWith(code, end, [0x75]) ||
                StartsWith(code, end, [0x0F, 0x84]) || StartsWith(code, end, [0x0F, 0x85]);
            if (!masked || !tested || !bases.Contains(arena))
            {
                refusal ??= $"what the code at +0x{offset:X} compares with 0x{arena:X} / 256 is not known";
                continue;
            }

            // The 64-bit compare extends its constant's sign, which a base from 0x80_0000_0000 on would set. The 32-bit one
            // sees all of such an address: what is above it in the register is the address from bit 40 on, which is zero.
            var moved = unchecked(arena + shift);
            byte[] test = [(byte)(code[offset] & ~0x08), .. code.Slice(offset + 1, opcodeLength), .. BitConverter.GetBytes((uint)(moved >> 8))];
            edits.Add(new CodeEdit(offset, test, $"descriptor test for 0x{arena:X} -> 0x{moved:X}"));
        }
    }

    // All of the edits or none: code whose bases and tests disagree is worse than code that was left alone.
    internal static bool TryApply(IVirtualMemory memory, ulong segmentStart, ReadOnlySpan<byte> code, IReadOnlyList<CodeEdit> edits)
    {
        for (var index = 0; index < edits.Count; index++)
        {
            if (memory.TryWrite(segmentStart + (ulong)edits[index].Offset, edits[index].Bytes))
            {
                continue;
            }

            var restored = true;
            for (var done = index - 1; done >= 0; done--)
            {
                restored &= memory.TryWrite(
                    segmentStart + (ulong)edits[done].Offset, code.Slice(edits[done].Offset, edits[done].Bytes.Length));
            }

            Console.Error.WriteLine(
                $"[LOADER][ERROR] VA hole patch: the code at 0x{segmentStart + (ulong)edits[index].Offset:X16} could not be written; " +
                (restored ? "the other changes were taken back." : "the changes before it could not be taken back, so the title will not run correctly."));
            return false;
        }

        return true;
    }
}
