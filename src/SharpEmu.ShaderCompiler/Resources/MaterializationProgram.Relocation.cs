// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Resources;

// Static analysis for the resolver's relocation question (program-prefetch finding 1): when a buffer descriptor read from
// memory changes only its base address, which outputs of the program can move. A word's value reaches the outputs
// through steps; it is a pure copy when it reaches only emitted words (descriptor source words, table words) and device
// address ranges, and never an address, bound or offset of a later read, nor the condition of a select.
internal sealed partial class MaterializationProgram
{
    [Flags]
    internal enum RegisterUse : byte
    {
        None = 0,
        // Emitted as a descriptor source word.
        Source = 1,
        // Emitted as a table word.
        Table = 2,
        // A device address range's low or high word.
        Range = 4,
        // The base, bound, word 3 or offset of a later read: another value changes where (or whether) memory is read.
        Address = 8,
        // The condition of a select: another value changes which operand flows on.
        Control = 16,
    }

    // What each register's value reaches, through every step that reads it.
    internal RegisterUse[] RegisterUses()
    {
        var uses = new RegisterUse[_registerCount];
        foreach (var registers in _sourceWords)
        {
            foreach (var register in registers)
            {
                uses[register] |= RegisterUse.Source;
            }
        }

        foreach (var register in _tableWords)
        {
            uses[register] |= RegisterUse.Table;
        }

        for (var index = 0; index < _rangeLow.Length; index++)
        {
            if (_rangeLow[index] >= 0) uses[_rangeLow[index]] |= RegisterUse.Range;
            if (_rangeHigh[index] >= 0) uses[_rangeHigh[index]] |= RegisterUse.Range;
        }

        foreach (var level in _levels)
        {
            foreach (var read in level.Reads)
            {
                foreach (var register in (ReadOnlySpan<int>)[read.Low, read.High, read.Records, read.Word3, read.Offset])
                {
                    if (register >= 0) uses[register] |= RegisterUse.Address;
                }
            }
        }

        // Steps run level by level and a step's operands come from earlier levels or earlier steps, so walking the steps
        // backwards carries each target's uses to its operands in one pass; repeated until nothing changes to be safe.
        for (var changed = true; changed;)
        {
            changed = false;
            for (var levelIndex = _levels.Length - 1; levelIndex >= 0; levelIndex--)
            {
                var steps = _levels[levelIndex].Steps;
                for (var stepIndex = steps.Length - 1; stepIndex >= 0; stepIndex--)
                {
                    var step = steps[stepIndex];
                    var target = uses[step.Target];
                    switch (step.Kind)
                    {
                        case StepKind.Select:
                            changed |= Add(uses, step.First, target == RegisterUse.None ? RegisterUse.None : RegisterUse.Control);
                            changed |= Add(uses, step.Second, target);
                            changed |= Add(uses, step.Third, target);
                            break;
                        case StepKind.Operation:
                            foreach (var operand in step.Operands!)
                            {
                                changed |= Add(uses, operand, target);
                            }

                            break;
                    }
                }
            }
        }

        return uses;
    }

    private static bool Add(RegisterUse[] uses, int register, RegisterUse use)
    {
        if (register < 0 || (uses[register] | use) == uses[register])
        {
            return false;
        }

        uses[register] |= use;
        return true;
    }

    // The register each read loads into, and whether it reads a scalar buffer word (through a V#) or an address word.
    internal IEnumerable<(int Register, bool BufferWord)> ReadTargets()
    {
        foreach (var level in _levels)
        {
            foreach (var read in level.Reads)
            {
                yield return (read.Target, read.Kind == ScalarValueKind.ScalarBufferWord);
            }
        }
    }

    // The registers emitted as descriptor source index's words.
    internal int[] SourceRegisters(int source) => _sourceWords[source];

    internal int SourceCount => _sourceWords.Length;

    // Whether the register is loaded from memory by a read (not a constant, user data word or step result).
    internal bool IsReadRegister(int register)
    {
        foreach (var level in _levels)
        {
            foreach (var read in level.Reads)
            {
                if (read.Target == register) return true;
            }
        }

        return false;
    }
}
