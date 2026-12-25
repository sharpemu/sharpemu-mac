// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.Gpu.Rendering;

namespace SharpEmu.Libs.Agc;

public static partial class AgcExports
{
    /// <summary>
    /// The graphics programs known to store in no guest memory (ShaderProgramInfo.StoresNoGuestMemory), by where their code
    /// is: learned where the draws are recorded, asked where they are handed over, before anything resolved them. A draw both
    /// of whose programs are here can have built nothing the stream reads. An answer stands until a shader is registered, as
    /// _drawWrites' does; a program not learned yet, or whose entry another one took, is not known.
    /// </summary>
    internal sealed class StorelessPrograms
    {
        private const int Slots = 4096;

        // Immutable, so that a reader on another thread sees a whole one.
        private sealed record Entry(ulong Address, ulong Continuation, long Registrations, bool Storeless);

        private readonly Entry?[] _entries = new Entry?[Slots];

        private static int Slot(ulong address, ulong continuation) =>
            (int)(((address ^ System.Numerics.BitOperations.RotateLeft(continuation, 29)) * 0x9E3779B97F4A7C15UL) >> (64 - 12));

        // A merged geometry program goes on at a second address, which another draw may pair with another first half.
        private static (ulong Address, ulong Continuation) Vertex(RegisterBanks banks) =>
            (banks.Shader.Vertex.ExportAddress, banks.Shader.Vertex.GeometryAddress);

        public void Learn(ResolvedDraw record, RegisterBanks? banks)
        {
            if (record.Kind != ResolvedDrawKind.Draw || banks is null || record.State.Programs is not { Available: true } programs)
            {
                return;
            }

            if (programs.VertexInput.Stage.Program is { } vertex)
            {
                var (address, continuation) = Vertex(banks);
                Learn(address, continuation, vertex.StoresNoGuestMemory);
            }

            // A pixel stage that is off has no program here: another draw that turns it on tells.
            if (programs.PixelInput.Stage.Program is { } pixel)
            {
                Learn(banks.Shader.Pixel.Address, 0, pixel.StoresNoGuestMemory);
            }
        }

        internal void Learn(ulong address, ulong continuation, bool storeless)
        {
            var registrations = ShaderHeaderRegistry.Registrations;
            ref var slot = ref _entries[Slot(address, continuation)];
            // Nearly every draw learns what its entry holds already.
            if (slot is { } known && known.Address == address && known.Continuation == continuation &&
                known.Registrations == registrations && known.Storeless == storeless)
            {
                return;
            }

            Volatile.Write(ref slot, new Entry(address, continuation, registrations, storeless));
        }

        /// <summary>Whether a draw with these registers stores in no guest memory but the images it draws into.</summary>
        public bool Knows(RegisterBanks banks)
        {
            // A tessellated draw runs its hull program too, which nothing here tells about.
            if (ShaderPipelineCache.IsMergedTessellationMask(banks.Context.ShaderStages))
            {
                return false;
            }

            var (address, continuation) = Vertex(banks);
            var pixel = banks.Shader.Pixel.Address;
            return Knows(address, continuation) && (pixel == 0 || Knows(pixel, 0));
        }

        internal bool Knows(ulong address, ulong continuation) =>
            address != 0 && Volatile.Read(ref _entries[Slot(address, continuation)]) is { Storeless: true } known &&
            known.Address == address && known.Continuation == continuation &&
            known.Registrations == ShaderHeaderRegistry.Registrations;
    }

    public sealed partial class CommandStreamTranslation
    {
        private readonly StorelessPrograms _storeless = new();
    }
}
