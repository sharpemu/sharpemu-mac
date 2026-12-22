// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;

namespace SharpEmu.Libs.Gpu.Rendering;

// An indirect indexed draw whose counts the host has to read on the CPU (a program the backend runs as a mesh pipeline,
// a rectangle list drawn as patches, a retained targetless draw) is found out only after its programs are resolved:
// DrawIndexedCore then reads the counts and enters DrawIndexedCore again for the same packet
// (DrawIndexedWithCpuArguments), which resolved the same programs a second time. The prefetched job was taken by the
// first resolution, so the second one ran on the drawing thread through the resolve memo, revalidating every resource
// word again: in Demon's Souls ~1,200 draws a frame (every mesh-pipeline draw), ~5 us each.
//
// The second resolution is for the same packet at the same position in the command stream: nothing between the two
// executes guest commands or records GPU work (the first record is recorded announce-only, the counts are read). So the
// programs are the ones the first resolution gave when the draw asks with the same register banks, equal program inputs
// (targets, sample shading, ...) and an unchanged program state (the stamp a prefetched take is checked against). Any
// difference resolves again as before. The carry is armed only across that one re-entry and disarmed when it returns.
public sealed partial class RenderExecutor
{
    // The programs ResolveShaderPrograms gave last, with what they were resolved for.
    private RegisterBanks? _lastResolvedBanks;
    private GraphicsPrograms? _lastResolvedPrograms;
    private GraphicsProgramInputs _lastResolvedInputs;
    private ProgramStateStamp _lastResolvedProgramState;

    // Armed by CarryProgramsIntoCpuArgumentsDraw for the draw's re-entry; consumed by its first resolution.
    private bool _carryArmed;

    private static long _carriedResolves;
    private static long _carryRefusals;

    // SHARPEMU_CARRY_DRAW_PROGRAMS=0 resolves the re-entered draw's programs again, as before.
    internal static bool CarryDrawPrograms { get; set; } =
        Environment.GetEnvironmentVariable("SHARPEMU_CARRY_DRAW_PROGRAMS") != "0";

    /// <summary>Re-entered draws that kept their programs, and those that resolved again, since the last call.</summary>
    public static (long Carried, long Refused) TakeProgramCarryCounters() =>
        (Interlocked.Exchange(ref _carriedResolves, 0), Interlocked.Exchange(ref _carryRefusals, 0));

    private void NoteResolvedPrograms(RegisterBanks banks, in GraphicsProgramInputs inputs, ProgramStateStamp programState,
        GraphicsPrograms programs)
    {
        _lastResolvedBanks = banks;
        _lastResolvedInputs = inputs;
        _lastResolvedProgramState = programState;
        _lastResolvedPrograms = programs;
    }

    internal readonly struct ProgramCarryScope : IDisposable
    {
        private readonly RenderExecutor? _executor;

        internal ProgramCarryScope(RenderExecutor executor) => _executor = executor;

        public void Dispose()
        {
            if (_executor is not null)
            {
                _executor._carryArmed = false;
            }
        }
    }

    // Arms the carry for the draw's re-entry when these programs are the last ones resolved, for these banks.
    private ProgramCarryScope CarryProgramsIntoCpuArgumentsDraw(RegisterBanks banks, GraphicsPrograms? programs)
    {
        if (!CarryDrawPrograms)
        {
            _carryArmed = false;
            return default;
        }

        if (programs is null || !ReferenceEquals(programs, _lastResolvedPrograms) || !ReferenceEquals(banks, _lastResolvedBanks))
        {
            // Not the resolution this draw just made: the re-entry resolves again, and is counted as refused.
            _carryArmed = false;
            Interlocked.Increment(ref _carryRefusals);
            return default;
        }

        _carryArmed = true;
        return new ProgramCarryScope(this);
    }

    // The same for the draw right after the one resolved last, when no resolution was made for it (a draw the command
    // thread expected to repeat, AgcExports.DrawRepeat): under the same register banks, with nothing run between the two
    // and no store by the draw before it, a resolution would read what that one read. The caller vouches for both and ends
    // the carry with the draw. False when the last programs were resolved for other banks.
    internal bool CarryProgramsIntoNextDraw(RegisterBanks banks) =>
        _carryArmed = CarryDrawPrograms && _lastResolvedPrograms is not null && ReferenceEquals(banks, _lastResolvedBanks);

    internal void EndProgramCarry() => _carryArmed = false;

    private bool TryTakeCarriedPrograms(RegisterBanks banks, in GraphicsProgramInputs inputs, ref DrawState state)
    {
        if (!_carryArmed)
        {
            return false;
        }

        // One resolution consumes the carry, whatever it decides.
        _carryArmed = false;
        if (!ReferenceEquals(banks, _lastResolvedBanks) || _lastResolvedPrograms is not { } programs ||
            !inputs.Equals(_lastResolvedInputs) || ProgramState != _lastResolvedProgramState)
        {
            Interlocked.Increment(ref _carryRefusals);
            return false;
        }

        state.Programs = programs;
        Interlocked.Increment(ref _carriedResolves);
        return true;
    }
}
