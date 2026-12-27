// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

public static partial class DispatchBufferFootprint
{
    internal sealed partial class Analysis
    {
        // One instruction as a step, over registers. False: the evaluation refuses the program when it gets there.
        private static bool TryPrepare(ref Step step, Gen5ShaderInstruction instruction, IReadOnlySet<uint> accesses, Dictionary<uint, int> indices)
        {
            switch (instruction.Opcode)
            {
                case "SEndpgm":
                    step.Kind = StepKind.End;
                    return true;
                case "SNop" or "SInstPrefetch" or "SWaitcnt" or "SBarrier":
                    step.Kind = StepKind.Skip;
                    return true;
                case "SBranch" or "SCbranchScc0" or "SCbranchScc1" or "SCbranchExecz" or "SCbranchExecnz":
                    step.Kind = StepKind.Branch;
                    step.Branch = instruction.Opcode switch
                    {
                        "SBranch" => BranchKind.Always, "SCbranchScc0" => BranchKind.Scc0, "SCbranchScc1" => BranchKind.Scc1,
                        "SCbranchExecz" => BranchKind.ExecZero, _ => BranchKind.ExecNotZero,
                    };
                    step.Target = indices.GetValueOrDefault(unchecked(instruction.Pc + 4 + (uint)((short)instruction.Words[0] * 4)), -1);
                    return true;
            }

            switch (instruction.Control)
            {
                // Loaded data is unknown.
                case Gen5ScalarMemoryControl:
                    step.Kind = StepKind.Unknown;
                    step.Always = Registers(instruction, scalarOnly: false);
                    return true;
                case Gen5BufferMemoryControl buffer:
                    step.Kind = StepKind.Unknown;
                    SetLoaded(ref step, instruction);
                    if (accesses.Contains(instruction.Pc))
                    {
                        PrepareAccess(ref step, instruction, buffer);
                    }

                    return true;
                case Gen5DataShareControl { Gds: false }:
                    step.Kind = StepKind.Unknown;
                    SetLoaded(ref step, instruction);
                    return true;
            }

            return instruction.Encoding switch
            {
                Gen5ShaderEncoding.Sop1 or Gen5ShaderEncoding.Sop2 or Gen5ShaderEncoding.Sopc => TryPrepareScalar(ref step, instruction),
                Gen5ShaderEncoding.Vop1 or Gen5ShaderEncoding.Vop2 or Gen5ShaderEncoding.Vop3 or Gen5ShaderEncoding.Vopc =>
                    TryPrepareVector(ref step, instruction),
                _ => false,
            };
        }

        private static void SetLoaded(ref Step step, Gen5ShaderInstruction instruction)
        {
            step.Always = Registers(instruction, scalarOnly: true);
            step.Masked = [.. Registers(instruction, scalarOnly: false).Except(step.Always)];
        }

        private static int[] Registers(Gen5ShaderInstruction instruction, bool scalarOnly) =>
            [.. instruction.Destinations.Where(operand => !scalarOnly || operand.Kind == Gen5OperandKind.ScalarRegister)
                .Select(RegisterOf).Where(static register => register >= 0)];

        private static int RegisterOf(Gen5Operand operand) => operand.Kind switch
        {
            Gen5OperandKind.ScalarRegister when operand.Value < 128 => (int)operand.Value,
            Gen5OperandKind.VectorRegister when operand.Value < 256 => VectorBase + (int)operand.Value,
            _ => -1,
        };

        private static void PrepareAccess(ref Step step, Gen5ShaderInstruction instruction, Gen5BufferMemoryControl buffer)
        {
            step.Kind = StepKind.Access;
            if (buffer.Typed || buffer.DwordCount is 0 or > 4 || buffer.OffsetBytes < 0 ||
                buffer.VectorAddress > (buffer.IndexEnabled && buffer.OffsetEnabled ? 254u : 255u) ||
                !(instruction.Opcode.StartsWith("BufferLoadDword", StringComparison.Ordinal) ||
                  instruction.Opcode.StartsWith("BufferStoreDword", StringComparison.Ordinal)) || buffer.ScalarResource > 124)
            {
                return;
            }

            var none = Source.Constant(Word.Of(0));
            step.A = Source.Register((int)buffer.ScalarResource);
            step.AHigh = Source.Register((int)buffer.ScalarResource + 1);
            step.D = Source.Register((int)buffer.ScalarResource + 3);
            step.B = buffer.IndexEnabled ? Source.Register(VectorBase + (int)buffer.VectorAddress) : none;
            step.C = buffer.OffsetEnabled ? Source.Register(VectorBase + (int)buffer.VectorAddress + (buffer.IndexEnabled ? 1 : 0)) : none;
            step.BHigh = instruction.Sources.Count > 2 ? SourceOf(instruction.Sources[2]) : none;
            step.Bytes = (uint)buffer.OffsetBytes + (buffer.DwordCount * 4);
        }

        private static Source SourceOf(IReadOnlyList<Gen5Operand> sources, int index, bool wide = false) =>
            index < sources.Count ? SourceOf(sources[index], wide) : Source.Constant(Word.Unknown);

        private static Source SourceOf(Gen5Operand operand, bool wide = false)
        {
            if (RegisterOf(operand) is >= 0 and var register)
            {
                return Source.Register(register);
            }

            return Source.Constant(operand.Kind switch
            {
                Gen5OperandKind.LiteralConstant => Word.Of(operand.Value),
                Gen5OperandKind.EncodedConstant when wide && Gen5InlineConstants.TryDecodeFloat64(operand.Value, out var bits) => Word.Of((uint)bits),
                Gen5OperandKind.EncodedConstant when Gen5InlineConstants.TryDecode(operand.Value, out var value) => Word.Of(value),
                _ => Word.Unknown,
            });
        }

        // The second word of a 64-bit source.
        private static Source HighOf(IReadOnlyList<Gen5Operand> sources, int index)
        {
            if (index >= sources.Count)
            {
                return Source.Constant(Word.Unknown);
            }

            var operand = sources[index];
            if (operand.Kind == Gen5OperandKind.ScalarRegister && operand.Value < 127)
            {
                return Source.Register((int)operand.Value + 1);
            }

            return Source.Constant(operand.Kind switch
            {
                Gen5OperandKind.EncodedConstant when operand.Value is >= 193 and <= 208 => Word.Of(uint.MaxValue),
                Gen5OperandKind.EncodedConstant when Gen5InlineConstants.IsAperture(operand.Value) =>
                    Word.Of((uint)(Gen5InlineConstants.DecodeAperture64(operand.Value) >> 32)),
                Gen5OperandKind.EncodedConstant when Gen5InlineConstants.TryDecodeFloat64(operand.Value, out var bits) => Word.Of((uint)(bits >> 32)),
                Gen5OperandKind.EncodedConstant or Gen5OperandKind.LiteralConstant => Word.Of(0),
                _ => Word.Unknown,
            });
        }

        private static bool TryPrepareScalar(ref Step step, Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            var sources = instruction.Sources;
            if (instruction.Encoding == Gen5ShaderEncoding.Sopc)
            {
                WordComparison? comparison = opcode switch
                {
                    "SCmpEqU32" => WordComparison.Equal, "SCmpLgU32" => WordComparison.NotEqual, "SCmpLtU32" => WordComparison.Less,
                    "SCmpLeU32" => WordComparison.LessOrEqual, "SCmpGtU32" => WordComparison.Greater,
                    "SCmpGeU32" => WordComparison.GreaterOrEqual, _ => null,
                };
                if (comparison is null)
                {
                    return false;
                }

                step.Kind = StepKind.Compare;
                step.Comparison = comparison.Value;
                step.SetsScc = true;
                step.A = SourceOf(sources, 0);
                step.B = SourceOf(sources, 1);
                return true;
            }

            if (instruction.Destinations is not [{ Kind: Gen5OperandKind.ScalarRegister } destination] || destination.Value >= 127)
            {
                return false;
            }

            var wide = opcode.EndsWith("B64", StringComparison.Ordinal);
            step.Destination = (int)destination.Value;
            step.DestinationHigh = wide ? (int)destination.Value + 1 : -1;
            step.A = SourceOf(sources, 0, wide);
            step.AHigh = wide ? HighOf(sources, 0) : Source.Constant(Word.Unknown);
            // Instructions that leave SCC unchanged must preserve a preceding comparison.
            step.SetsScc = opcode is not ("SMovB32" or "SMovB64" or "SCselectB32" or "SCselectB64" or "SMulI32" or "SMulHiU32" or "SBitset1B32");
            switch (opcode)
            {
                case "SMovB32" or "SMovB64":
                    step.Kind = StepKind.Move;
                    return true;
                case "SNotB32" or "SNotB64":
                    step.Kind = StepKind.Not;
                    return true;
                case "SBitset1B32":
                    step.Kind = StepKind.SetBit;
                    step.C = Source.Register((int)destination.Value);
                    return true;
            }

            step.B = SourceOf(sources, 1, wide);
            step.BHigh = wide ? HighOf(sources, 1) : Source.Constant(Word.Unknown);
            switch (opcode)
            {
                case "SCselectB32" or "SCselectB64":
                    step.Kind = StepKind.Select;
                    return true;
                case "SLshl1AddU32":
                    step.Kind = StepKind.ShiftOneAdd;
                    return true;
            }

            WordOperation? operation = opcode switch
            {
                "SLshlB32" => WordOperation.ShiftLeft, "SLshrB32" => WordOperation.ShiftRight, "SAddI32" or "SAddU32" => WordOperation.Add,
                "SSubI32" or "SSubU32" => WordOperation.Subtract, "SMulI32" => WordOperation.Multiply, "SMulHiU32" => WordOperation.MultiplyHigh,
                "SAndB32" or "SAndB64" or "SAndn2B64" => WordOperation.And, "SOrB32" or "SOrB64" or "SNorB64" => WordOperation.Or,
                "SXorB32" or "SXorB64" => WordOperation.Xor, _ => null,
            };
            if (operation is null)
            {
                return false;
            }

            step.Kind = StepKind.Scalar;
            step.Operation = operation.Value;
            step.InvertRight = opcode == "SAndn2B64";
            step.InvertResult = opcode == "SNorB64";
            return true;
        }

        private static bool TryPrepareVector(ref Step step, Gen5ShaderInstruction instruction)
        {
            var opcode = instruction.Opcode;
            step.Kind = StepKind.Unknown;
            if (opcode.StartsWith("VCmpx", StringComparison.Ordinal))
            {
                // GFX10 CMPX writes EXEC, not VCC. A comparison cannot activate an inactive lane.
                step.Kind = StepKind.UnknownExec;
                step.Destination = ExecLow;
                step.DestinationHigh = ExecHigh;
                return true;
            }

            if (opcode.StartsWith("VCmp", StringComparison.Ordinal))
            {
                var mask = instruction.Control switch
                {
                    Gen5SdwaControl { ScalarDestination: { } register } => register,
                    Gen5Vop3Control { ScalarDestination: { } register } => register,
                    _ => (uint)VccLow,
                };
                step.Always = [(int)mask, (int)mask + 1];
                return mask < 127;
            }

            if (instruction.Destinations is not [var destination])
            {
                return false;
            }

            // VOP2 integer carry and VOP3B pair outputs must not leave old masks behind.
            if (instruction.Control is Gen5Vop3Control { ScalarDestination: { } carry })
            {
                if (carry >= 127)
                {
                    return false;
                }

                step.Always = [(int)carry, (int)carry + 1];
            }
            else if (opcode == "VAddI32")
            {
                step.Always = [VccLow, VccHigh];
            }

            var plain = instruction.Control is null or Gen5Vop3Control
                { AbsoluteMask: 0, NegateMask: 0, OutputModifier: 0, Clamp: false, OperandSelect: 0 };
            if (!plain)
            {
                // Modifiers and permutations are not interpreted: the full destination is unknown, SDWA's preserved bits too.
                step.Masked = [RegisterOf(destination)];
                return destination.Kind == Gen5OperandKind.VectorRegister && destination.Value < 256;
            }

            step.Destination = RegisterOf(destination);
            step.A = SourceOf(instruction.Sources, 0);
            if (opcode == "VReadfirstlaneB32")
            {
                step.Kind = StepKind.ReadFirstLane;
                return true;
            }

            if (destination.Kind != Gen5OperandKind.VectorRegister || destination.Value >= 256)
            {
                return false;
            }

            step.B = SourceOf(instruction.Sources, 1);
            switch (opcode)
            {
                case "VMovB32":
                    step.Kind = StepKind.VectorMove;
                    step.B = Source.Constant(Word.Unknown);
                    return true;
                case "VCndmaskB32":
                    step.Kind = StepKind.Join;
                    return true;
                case "VLshlrevB32" or "VLshrrevB32":
                    step.Kind = StepKind.Vector;
                    step.Operation = opcode == "VLshlrevB32" ? WordOperation.ShiftLeft : WordOperation.ShiftRight;
                    (step.A, step.B) = (step.B, step.A);
                    return true;
                case "VAndB32" or "VXorB32" or "VAddI32" or "VAddU32":
                    step.Kind = StepKind.Vector;
                    step.Operation = opcode switch { "VAndB32" => WordOperation.And, "VXorB32" => WordOperation.Xor, _ => WordOperation.Add };
                    return true;
                case "VLshlAddU32" or "VLshlOrU32":
                    step.Kind = opcode == "VLshlAddU32" ? StepKind.ShiftAdd : StepKind.ShiftOr;
                    step.C = SourceOf(instruction.Sources, 2);
                    return true;
                case "VCvtF32U32" or "VRcpIflagF32" or "VMulF32" or "VCvtU32F32":
                    step.Kind = StepKind.Float;
                    step.Float = opcode switch
                    {
                        "VCvtF32U32" => FloatOperation.FromUnsigned, "VRcpIflagF32" => FloatOperation.Reciprocal,
                        "VMulF32" => FloatOperation.Multiply, _ => FloatOperation.ToUnsigned,
                    };
                    if (step.Float != FloatOperation.Multiply)
                    {
                        step.B = Source.Constant(Word.Unknown);
                    }

                    return true;
                default:
                    return false;
            }
        }
    }
}
