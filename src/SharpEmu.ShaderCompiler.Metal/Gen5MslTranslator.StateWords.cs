// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler.Metal;

// State words: dwords of shader data the host fills from the state of the images and samplers a draw or dispatch binds, so
// one program serves every state:
//   - an image's store channel map and half-range flag (RuntimeImageSwizzle), some 45 instructions a store;
//   - the width a signed store clamps to (ImageStoreWidth);
//   - a sampler's compare function, and whether a compared image is bound as a colour texture (RuntimeDepthCompare): every
//     comparison sample otherwise holds the native one and a gather with four tests, or a filtered fetch, of its colour twin.
// A program binds the same formats and samplers from frame to frame, so each such dword is also a function constant, as a
// portable buffer's words are (Gen5MslTranslator.BufferWordConstants.cs). MetalRenderHost.BufferWordVariants reads the dword
// a declared constant names from the bound shader data and makes the pipeline with that value; until it is built, and past
// its limits, the pipeline without a value reads the dword.
public static partial class Gen5MslTranslator
{
    /// <summary>The guest instructions up to which a program takes state word constants. Buffer words stop at half of that
    /// (<see cref="BufferWordConstantInstructionLimit"/>) because every buffer layout a large program meets is one more compile
    /// of it. Of the state words a program meets one or two sets, and they fold away whole paths: a sixth of a lighting
    /// program of 2,400 instructions with 14 comparison samples.</summary>
    internal const int StateWordConstantInstructionLimit = 4096;

    private sealed partial class CompilationContext
    {
        private bool StateWordConstantsEnabled =>
            _options.StateWordConstants && (_options.BufferWordConstants ?? PortableBufferWord.ConstantsEnabled) &&
            (_options.BufferWordConstantInstructionLimit == 0 ||
                _request.Program.Instructions.Count <= StateWordConstantInstructionLimit);

        private string StateWord(uint dword)
        {
            var ordinal = dword - _request.Bindings.StorageImageSwizzlesDword;
            if (!StateWordConstantsEnabled || ordinal >= PortableBufferWord.StateWordConstantCount)
            {
                return ShaderDataDword(dword);
            }

            var index = PortableBufferWord.StateWordConstantIndex(ordinal);
            var name = PortableBufferWord.ConstantName(index, dword);
            _bufferWordConstants[index] = dword;
            return $"({name}_set ? {name} : {ShaderDataDword(dword)})";
        }
    }
}
