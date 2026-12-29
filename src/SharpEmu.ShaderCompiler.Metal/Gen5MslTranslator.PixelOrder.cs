// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.ShaderCompiler.Ir;

namespace SharpEmu.ShaderCompiler.Metal;

// A primitive-ordered pixel section (Gen5PixelOrder, upstream b4fde4ead), which Vulkan has fragment interlock for. Metal
// has raster order groups (MSL 5.2.1.2): from a fragment's first access to a resource of the group to its last, no other
// fragment of the pixel runs that part, and they run it in primitive order. The group is an attribute of a resource, and
// Metal drops it from a buffer pointer inside an argument buffer (measured on an M4, macOS 27: such buffers
// came out unordered), which is where every guest buffer is. So the program has a word of its own, the gate, bound
// directly and in the group: it reads the gate first and stores to it last, and whatever it does in between, through an
// image, a buffer or a device address, is ordered. The host keeps the word zero, so the store never happens, but Metal
// cannot know that. A gate that is only read orders nothing.
//
// The gate holds the whole program, not only its section: a wave that no older wave overlaps jumps over the wait, so the
// wait itself is no place to begin. That costs the overlapped fragments of such a program time, never order.
//
// The fence behind the gate makes the older fragment's image stores visible: without it, a load through the read view of
// an image can still return the texel as it was before the draw.
public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        private const string PixelOrderGateName = "sharpemu_pixel_gate";
        private const string PixelOrderGateValue = "sharpemu_pixel_gate_word";

        private Gen5PixelOrder? _pixelOrder;

        private bool TryPlanPixelOrder(out string error)
        {
            error = string.Empty;
            _pixelOrder = _stage == Gen5MslStage.Pixel ? Gen5PixelOrder.Find(_request.Program.Instructions) : null;
            if (_pixelOrder?.Unresolved is not { } pc)
            {
                return true;
            }

            error = $"pc=0x{pc:X4} reads POPS_EXITING_WAVE_ID outside a loop that waits for an older wave";
            return false;
        }

        private void EmitPixelOrderParameter(StringBuilder source)
        {
            if (_pixelOrder is not null)
            {
                source.AppendLine($"    device uint* {PixelOrderGateName} [[buffer({Gen5MslArgumentLayout.PixelOrderGateBufferIndex}), raster_order_group(0)]],");
            }
        }

        private void EmitPixelOrderBegin(StringBuilder source)
        {
            if (_pixelOrder is not null)
            {
                source.AppendLine($"    uint {PixelOrderGateValue} = *{PixelOrderGateName};");
                source.AppendLine("    atomic_thread_fence(mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_device);");
            }
        }

        private void EmitPixelOrderEnd(StringBuilder source)
        {
            if (_pixelOrder is not null)
            {
                source.AppendLine($"    if ({PixelOrderGateValue} != 0u) *{PixelOrderGateName} = 0u;");
            }
        }

        // A compare that keeps a wave waiting for an older one: that one has left the section already.
        private bool TryEmitPixelOrderTest(Gen5ShaderInstruction instruction)
        {
            if (_pixelOrder is null || !_pixelOrder.ExitTests.TryGetValue(instruction.Pc, out var scc))
            {
                return false;
            }

            Line(scc ? "scc = true;" : "scc = false;");
            return true;
        }
    }
}
