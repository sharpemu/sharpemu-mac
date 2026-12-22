// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Globalization;
using System.Text;
using SharpEmu.ShaderCompiler.Ir;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// GLOBAL_LOAD_DWORDxN at SADDR + VADDR + offset, where the program loads the SADDR pair from memory or gets it as user
// data and then reads through it many times. Every such load walked the page table for its own lane's address, although
// all of them lie in the one range the base names. Here the walk runs once, where the base is written, and leaves a region
// (address_region_prelude.msl): the host pointer of the base and the bytes mapped behind it. A load inside the region is
// one compare and an indexed load; any other takes the walk as before, in one out-of-line call, so the words read and the
// faults reported are the same. A range that reports its lookups to the host (page_count bits 62 and 63) is reported as
// before, but its bit 63 count may be higher: the out-of-line call looks up every dword.
//
// The region always belongs to the value the pair holds: after every instruction that writes either half it is worked out
// again, or emptied where no load reads the new value, and an empty region sends a load to the walk. RefreshAddressRegions
// takes the writes from the emitted code and from the decoder: the code has writes the decoder does not list, and a wave64
// mask write is still a marker there, which turns into code after the program is emitted.
//
// SHARPEMU_MSL_ADDRESS_REGIONS=0 (Gen5MslCodegenOptions.AddressRegions) walks the table at every load again.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // Loads through one base before its region pays: the walk at the base's write replaces the first load's, and a
        // program that reads through a base once or twice, perhaps behind a branch, gains nothing.
        private const int MinimumAddressRegionLoads = 4;

        // SGPRs above are VCC, TTMP, M0 and EXEC: compares and the EXEC forms write them beside StoreScalar.
        private const uint AddressRegionRegisterLimit = 106;

        // The low registers of the base pairs that have a region, and the SGPRs whose value may still reach one of their
        // loads after each instruction and at entry.
        private sealed record AddressRegionPlan(SortedSet<uint> Bases, UInt128[] LiveAfter, UInt128 LiveAtEntry);

        private static readonly AddressRegionPlan NoAddressRegions = new([], [], 0);

        private AddressRegionPlan? _addressRegionPlan;

        private AddressRegionPlan AddressRegions => _addressRegionPlan ??= PlanAddressRegions();

        private bool UsesAddressRegions => AddressRegions.Bases.Count != 0;

        private static string AddressRegionName(uint baseRegister) =>
            $"sharpemu_region{baseRegister.ToString(CultureInfo.InvariantCulture)}";

        private static bool IsAddressRegionLoad(Gen5ShaderInstruction instruction, out Gen5GlobalMemoryControl control)
        {
            control = null!;
            if (instruction.Control is not Gen5GlobalMemoryControl
                {
                    UsesFlatAddress: false, AddThreadId: false, Glc: false, OffsetBytes: >= 0,
                    ScalarAddress: < AddressRegionRegisterLimit - 1, DwordCount: >= 1 and <= 4,
                } global ||
                !instruction.Opcode.StartsWith("GlobalLoadDword", StringComparison.Ordinal) ||
                global.DestinationVectorRegister + global.DwordCount > VectorRegisterFileCount)
            {
                return false;
            }

            control = global;
            return true;
        }

        private AddressRegionPlan PlanAddressRegions()
        {
            if (!_options.AddressRegions || !_hasDeviceAddressTable || _outOfLineDeviceAddresses)
            {
                return NoAddressRegions;
            }

            var instructions = _request.Program.Instructions;
            var loads = new Dictionary<uint, int>();
            foreach (var instruction in instructions)
            {
                if (IsAddressRegionLoad(instruction, out var control))
                {
                    loads[control.ScalarAddress] = loads.GetValueOrDefault(control.ScalarAddress) + 1;
                }
            }

            var bases = new SortedSet<uint>(loads.Where(static entry => entry.Value >= MinimumAddressRegionLoads).Select(static entry => entry.Key));
            if (bases.Count == 0 ||
                Gen5ScalarUseAnalysis.LiveAfter(
                    instructions,
                    instruction => IsAddressRegionLoad(instruction, out var control) && bases.Contains(control.ScalarAddress)
                        ? Gen5ScalarUseAnalysis.Pair(control.ScalarAddress) : 0,
                    out var liveAtEntry) is not { } liveAfter)
            {
                return NoAddressRegions;
            }

            // Which halves a load reads from memory or user data, and which from an instruction that computes them (an ALU
            // result, a lane read). A computed base may change at every trip of a loop, so its program keeps the walk.
            UInt128 loaded = 0;
            UInt128 computed = 0;
            for (var index = 0; index < instructions.Count; index++)
            {
                var reaching = Gen5ScalarUseAnalysis.Writes(instructions[index]) & liveAfter[index];
                if (instructions[index].Control is Gen5ScalarMemoryControl)
                {
                    loaded |= reaching;
                }
                else
                {
                    computed |= reaching;
                }
            }

            foreach (var register in _request.Bindings.UserDataRegisters)
            {
                loaded |= register < AddressRegionRegisterLimit ? (UInt128.One << (int)register) & liveAtEntry : 0;
            }

            bases.RemoveWhere(register =>
            {
                var pair = Gen5ScalarUseAnalysis.Pair(register);
                return (computed & pair) != 0 || (loaded & pair) != pair;
            });
            return bases.Count == 0 ? NoAddressRegions : new AddressRegionPlan(bases, liveAfter, liveAtEntry);
        }

        // Every base's region at entry, once the initial state stands. A base that is not all user data holds no address
        // yet; an empty region sends a load through it to the walk.
        private void EmitInitialAddressRegions(StringBuilder source)
        {
            if (!UsesAddressRegions)
            {
                return;
            }

            var userData = _request.Bindings.UserDataRegisters;
            foreach (var register in AddressRegions.Bases)
            {
                var region = userData.Contains(register) && userData.Contains(register + 1)
                    ? AddressRegionOf(register, AddressRegions.LiveAtEntry) : EmptyAddressRegion;
                source.AppendLine($"    Gen5AddressRegion {AddressRegionName(register)} = {region};");
            }
        }

        private const string EmptyAddressRegion = "Gen5AddressRegion{ nullptr, 0u }";

        // The region of the value the pair holds, or the empty one where no load reads that value: the registers now hold
        // something else, and a walk for it would be wasted.
        private string AddressRegionOf(uint register, UInt128 live)
        {
            var pair = Gen5ScalarUseAnalysis.Pair(register);
            return (live & pair) == pair
                ? $"sharpemu_address_region(sharpemu_ranges, sharpemu_range_count, {Scalar64Expression(register)})"
                : EmptyAddressRegion;
        }

        /// <summary>Brings every region up to date with the program's instruction <paramref name="index"/>, whose code
        /// starts at <paramref name="start"/>.</summary>
        private void RefreshAddressRegions(int start, int index)
        {
            if (!UsesAddressRegions || start >= _body.Length)
            {
                return;
            }

            var text = _body.ToString(start, _body.Length - start);
            var decoded = Gen5ScalarUseAnalysis.Writes(_request.Program.Instructions[index]);
            foreach (var register in AddressRegions.Bases)
            {
                if ((decoded & Gen5ScalarUseAnalysis.Pair(register)) != 0 || WritesScalar(text, register) || WritesScalar(text, register + 1))
                {
                    Line($"{AddressRegionName(register)} = {AddressRegionOf(register, AddressRegions.LiveAfter[index])};");
                }
            }
        }

        private static bool WritesScalar(string text, uint register)
        {
            var target = $"s[{register.ToString(CultureInfo.InvariantCulture)}] = ";
            for (var index = text.IndexOf(target, StringComparison.Ordinal); index >= 0;
                 index = text.IndexOf(target, index + 1, StringComparison.Ordinal))
            {
                if (index == 0 || !(char.IsLetterOrDigit(text[index - 1]) || text[index - 1] == '_'))
                {
                    return true;
                }
            }

            return false;
        }

        /// <summary>A global load through a base that has a region. <paramref name="aligned"/> is the first dword's
        /// guest address, for the walk.</summary>
        private bool TryEmitAddressRegionLoad(Gen5ShaderInstruction instruction, string aligned)
        {
            if (!IsAddressRegionLoad(instruction, out var control) || !AddressRegions.Bases.Contains(control.ScalarAddress))
            {
                return false;
            }

            var region = AddressRegionName(control.ScalarAddress);
            var count = (int)control.DwordCount;
            // The last byte the load can touch past base + VADDR. No sum wraps: room is below 2^31, and the offset is
            // added only once it is known to leave this much room.
            var reach = FormatUInt((uint)control.OffsetBytes + (control.DwordCount * sizeof(uint)));
            // One read of VADDR: the destination may overlap it.
            var offset = Temp("uint", $"v[{control.VectorAddress}]");
            BeginExecGuard();
            var words = Temp("uint4", "uint4(0u)");
            Line($"if ({region}.room >= {reach} && {offset} <= {region}.room - {reach})");
            Line("{");
            _indent++;
            var pointer = Temp("device uint*", $"(device uint*)({region}.origin + (({offset} + {FormatUInt((uint)control.OffsetBytes)}) & ~3u))");
            Line($"{words} = uint4({string.Join(", ", Enumerable.Range(0, 4).Select(index => index < count ? $"{pointer}[{index}]" : "0u"))});");
            _indent--;
            Line("}");
            Line("else");
            Line("{");
            _indent++;
            Line($"{words} = sharpemu_load_outside_region(sharpemu_ranges, sharpemu_range_count, sharpemu_faults, sharpemu_fault_words, {aligned}, {count}u);");
            _indent--;
            Line("}");
            for (var index = 0; index < count; index++)
            {
                StoreVector(control.DestinationVectorRegister + (uint)index, $"{words}[{index}]", guardWithExec: false);
            }

            EndExecGuard();
            return true;
        }

        private static string AddressRegionPrelude() => MslTemplates.Render(
            "address_region_prelude",
            ("address_mask", FormatULong(DeviceAddressPaging.AddressMask)),
            ("page_bits", DeviceAddressPaging.PageBits.ToString(CultureInfo.InvariantCulture)),
            ("search_steps", AddressRangeSearchSteps.ToString(CultureInfo.InvariantCulture)));
    }
}
