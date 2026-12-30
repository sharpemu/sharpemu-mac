// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // An LDS access past the allocation reads 0 and writes nothing, as on the hardware. An operand of several dwords
        // (B64, B96, B128, each address of a READ2/WRITE2 of qwords) is checked as one: any dword outside makes all of it 0,
        // or drops all of it. LdsIndex still wraps the index, so nothing reaches past the array where a check is absent or
        // the compiler loads ahead of it. Where the program proves the address (BeginLdsAddress) neither is needed.

        /// <summary>The dwords the guest allocated for the group; 0 when the program's state does not say (a graphics stage's
        /// own scratch, an undeclared size), and its accesses wrap onto the array.</summary>
        private readonly uint _ldsGuestDwords;

        private static uint LdsGuestDwordCount(ShaderCompileRequest request, Gen5MslStage stage, uint arrayDwords)
        {
            var declared = stage switch
            {
                Gen5MslStage.Compute => request.LocalDataShareDwords,
                Gen5MslStage.Mesh => DeclaredMeshLdsDwords(request),
                _ => 0u,
            };
            return Math.Min(declared, arrayDwords);
        }

        private uint LdsArrayDwords => _stage switch
        {
            Gen5MslStage.Compute => _computeLdsDwords,
            Gen5MslStage.Mesh => _meshLdsDwords,
            _ => PrivateLdsDwordCount,
        };

        /// <summary>The bound of an access that never wraps: the allocation, or the array when that is unknown.</summary>
        private uint LdsBoundDwords => _ldsGuestDwords != 0 ? _ldsGuestDwords : LdsArrayDwords;

        // What the program proves of the address of the DS instruction being emitted, in every running lane; null for
        // nothing, and outside of one.
        private Ir.Gen5UnsignedRange? _ldsAddress;

        // Whether only running lanes, for which _ldsAddress holds, use the index: every write and atomic sits in an EXEC
        // guard, a read does while its destination keeps one or EXEC is full.
        private bool _ldsAddressGuarded;

        private IReadOnlyDictionary<(uint Pc, Gen5Operand Operand), Ir.Gen5UnsignedRange>? _ldsAddresses;

        private void BeginLdsAddress(Gen5ShaderInstruction instruction)
        {
            _ldsAddress = null;
            if (!_options.LdsRangeProof || _ldsGuestDwords == 0 || LdsAddressOperand(instruction) is not { } operand)
            {
                return;
            }

            _ldsAddresses ??= Ir.Gen5UnsignedRangeAnalysis.Analyze(_request.Program, new Ir.Gen5UnsignedRangeEntry(
                _stage == Gen5MslStage.Compute && _request.Tessellation is null
                    // A row padded to a whole wave has threads past the group's last, whose z is past the group's too.
                    ? (_localSizeX, _localSizeY, PadsPartialWave ? PaddedThreads : _localSizeZ) : null,
                Wave32: _waveLaneCount == 32,
                AllLanesLaunch: !LaunchesWithExecMask && !CanExpandLaunchMask && _stage == Gen5MslStage.Compute), LdsAddressOperand);
            if (!_ldsAddresses.TryGetValue((instruction.Pc, operand), out var range))
            {
                return;
            }

            _ldsAddress = instruction.Opcode is "DsWriteAddtidB32" or "DsReadAddtidB32"
                ? (range & Ir.Gen5UnsignedRange.Constant(0xFFFF)) + Ir.Gen5UnsignedRange.Between(0, GuestLaneMask * sizeof(uint))
                : range;
            _ldsAddressGuarded = instruction.Destinations.Count == 0 ||
                !instruction.Opcode.StartsWith("DsRead", StringComparison.Ordinal) || _execKnownFull ||
                !instruction.Destinations.Any(destination => _unobservedAluWrites.Contains(destination.Value));
        }

        // The operand a DS access takes its LDS address from. DS_APPEND and DS_CONSUME take theirs from half of M0, and the
        // lane permutes have none.
        private static Gen5Operand? LdsAddressOperand(Gen5ShaderInstruction instruction) =>
            instruction is { Control: Gen5DataShareControl { Gds: false }, Sources: [var address, ..] } &&
            instruction.Opcode is not ("DsSwizzleB32" or "DsBpermuteB32" or "DsPermuteB32" or "DsAppend" or "DsConsume" or "DsNop") &&
            !instruction.Opcode.StartsWith("DsBvh", StringComparison.Ordinal) &&
            !instruction.Opcode.StartsWith("DsGws", StringComparison.Ordinal)
                ? address : null;

        // Whether the bytes from the address and offset lie in the allocation in every running lane.
        private bool IsLdsProven(uint offsetBytes, uint bytes) =>
            _ldsAddress is { } address && (ulong)address.High + offsetBytes + bytes <= (ulong)_ldsGuestDwords * sizeof(uint);

        // The same of whole dwords, which the low two bits of the address do not move.
        private bool AreLdsDwordsProven(uint offsetBytes, uint dwords) =>
            _ldsAddress is { } address && (((ulong)address.High + offsetBytes) >> 2) + dwords <= _ldsGuestDwords;

        /// <summary>Whether the dwords from a DS address and offset lie in the allocation; null when it is unknown, and when
        /// the program proves that they do.</summary>
        private string? LdsInRange(string address, uint offsetBytes, uint dwords = 1)
        {
            if (_ldsGuestDwords == 0)
            {
                return null;
            }

            if (AreLdsDwordsProven(offsetBytes, dwords))
            {
                return null;
            }

            return _ldsGuestDwords < dwords
                ? "false"
                : Temp("bool", offsetBytes == 0
                    ? $"(({address}) >> 2) <= {_ldsGuestDwords - dwords}u"
                    : $"((({address}) + {offsetBytes}u) >> 2) <= {_ldsGuestDwords - dwords}u");
        }

        // Down to its last byte: a sub-dword or FLAT address need not be dword aligned.
        private string LdsBytesInRange(string byteAddress, uint bytes, uint dwords) =>
            dwords * sizeof(uint) < bytes ? "false" : Temp("bool", $"{byteAddress} <= {(dwords * sizeof(uint)) - bytes}u");

        private static string LdsOrZero(string? inRange, string value) =>
            inRange is null ? value : $"({inRange} ? {value} : 0u)";

        private void StoreLds(string? inRange, string index, string value)
        {
            // Exec-guarded like every other lane-visible write.
            var store = $"sharpemu_lds[{index}] = {value};";
            Line(ExecGuarded(inRange is null ? store : $"if ({inRange}) {{ {store} }}"));
        }

        private void BeginLdsGuard(string? inRange)
        {
            if (inRange is null)
            {
                return;
            }

            Line($"if ({inRange})");
            Line("{");
            _indent++;
        }

        private void EndLdsGuard(string? inRange)
        {
            if (inRange is null)
            {
                return;
            }

            _indent--;
            Line("}");
        }

        // An atomic past the allocation changes nothing and returns 0.
        private string EmitBoundedDataShareAtomicWord(string name, string? inRange, string index, string first, string second)
        {
            if (inRange is null)
            {
                return EmitLockedDataShareAtomicWord(name, index, first, second);
            }

            var original = Temp("uint", "0u");
            BeginLdsGuard(inRange);
            Line($"{original} = {EmitLockedDataShareAtomicWord(name, index, first, second)};");
            EndLdsGuard(inRange);
            return original;
        }
    }
}
