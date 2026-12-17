// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.ShaderCompiler;

namespace SharpEmu.ShaderCompiler.Metal;

public static partial class Gen5MslTranslator
{
    private sealed partial class CompilationContext
    {
        // IMAGE_BVH_INTERSECT_RAY / IMAGE_BVH64_INTERSECT_RAY and their A16 forms run the
        // node test of Templates/bvh_prelude.msl against the guest BVH through the
        // device-address page table, which only shaders using them carry.
        private bool UsesBvhPrelude() =>
            _request.Program.Instructions.Any(static instruction => instruction.Control is Gen5RayIntersectControl);

        // VADDR (RDNA2 ISA Table 48): node_pointer (two dwords for BVH64), ray_extent,
        // ray_origin.xyz, then ray_dir.xyz and ray_inv_dir.xyz as floats, or with A16 as six
        // halves in three dwords, low half first: {dir.x, dir.y}, {dir.z, inv.x},
        // {inv.y, inv.z}. The 128-bit T# is the four SGPRs at SRSRC; VDATA takes the four
        // result dwords once every input has been read.
        private bool TryEmitRayIntersect(Gen5ShaderInstruction instruction, Gen5RayIntersectControl ray, out string error)
        {
            error = string.Empty;
            if (!_hasDeviceAddressTable)
            {
                error = $"{instruction.Opcode}: BVH nodes are read through device addresses and the layout has no address range binding";
                return false;
            }

            if (ray.Bvh8)
            {
                EmitBvh8IntersectRay(ray);
                return true;
            }

            var bvh64 = instruction.Opcode == "ImageBvh64IntersectRay";
            string Address(int component) => VectorExpression(ray.GetAddressRegister(component));
            string Float(int component) => $"as_type<float>({Address(component)})";
            string Half(int half, int first) =>
                $"sharpemu_bvh_half(({Address(first + (half / 2))} >> {(half % 2) * 16}u) & 0xFFFFu)";

            var origin = bvh64 ? 3 : 2;
            var direction = origin + 3;
            string Vector(int offset) => ray.A16
                ? $"float3({Half(offset, direction)}, {Half(offset + 1, direction)}, {Half(offset + 2, direction)})"
                : $"float3({Float(direction + offset)}, {Float(direction + offset + 1)}, {Float(direction + offset + 2)})";

            var pointer = bvh64
                ? $"(ulong){Address(0)} | ((ulong){Address(1)} << 32)"
                : $"(ulong){Address(0)}";
            var descriptor = $"uint4({ScalarExpression(ray.ScalarResource)}, {ScalarExpression(ray.ScalarResource + 1)}, " +
                $"{ScalarExpression(ray.ScalarResource + 2)}, {ScalarExpression(ray.ScalarResource + 3)})";

            Line($"if ({ExecCondition("true")})");
            Line("{");
            _indent++;
            var result = Temp(
                "uint4",
                $"sharpemu_bvh_intersect_ray({DeviceArguments}, {descriptor}, {pointer}, {Float(origin - 1)}, " +
                $"float3({Float(origin)}, {Float(origin + 1)}, {Float(origin + 2)}), {Vector(0)}, {Vector(3)})");
            for (var component = 0u; component < Gen5RayIntersectControl.ResultDwords; component++)
            {
                Line($"{VectorExpression(ray.VectorData + component)} = {result}[{component}];");
            }

            _indent--;
            Line("}");
            return true;
        }
    
        // IMAGE_BVH8_INTERSECT_RAY (MIMG 0xE5, upstream 3b5896ee4 EmitBvh8): VADDR is the lane base
        // (two dwords), the extent, the instance mask, origin.xyz, direction.xyz and the node pointer
        // (the decoder fills AddressRegisters for the NSA form); VDATA takes ten dwords. An instance
        // node also rewrites the origin and direction registers, which the decoder keeps apart from
        // VDATA's dwords 2, 3, 6 and 7 and which may alias the six dwords an instance keeps: those
        // are written last, so the rewritten ray wins there as upstream's WriteRayRegister has it.
        private void EmitBvh8IntersectRay(Gen5RayIntersectControl ray)
        {
            string Address(int component) => VectorExpression(ray.GetAddressRegister(component));
            string Float(int component) => $"as_type<float>({Address(component)})";
            var descriptor = $"uint4({ScalarExpression(ray.ScalarResource)}, {ScalarExpression(ray.ScalarResource + 1)}, " +
                $"{ScalarExpression(ray.ScalarResource + 2)}, {ScalarExpression(ray.ScalarResource + 3)})";
            const int Dwords = 10;

            Line($"if ({ExecCondition("true")})");
            Line("{");
            _indent++;
            var results = $"t{_nextTemp++}";
            Line($"uint {results}[{Dwords}] = {{ {string.Join(", ", Enumerable.Range(0, Dwords).Select(component => VectorExpression(ray.VectorData + (uint)component)))} }};");
            var origin = Temp("float3", "float3(0.0f)");
            var direction = Temp("float3", "float3(0.0f)");
            var rewrote = Temp("bool", "false");
            Line($"sharpemu_bvh8_intersect_ray({DeviceArguments}, {descriptor}, {Address(0)}, {Address(1)}, {Address(2)}, " +
                $"{Address(3)}, float3({Float(4)}, {Float(5)}, {Float(6)}), float3({Float(7)}, {Float(8)}, {Float(9)}), " +
                $"{Address(10)}, {results}, {origin}, {direction}, {rewrote});");
            for (var component = 0u; component < Dwords; component++)
            {
                Line($"{VectorExpression(ray.VectorData + component)} = {results}[{component}];");
            }

            Line($"if ({rewrote})");
            Line("{");
            _indent++;
            for (var axis = 0; axis < 3; axis++)
            {
                Line($"{Address(4 + axis)} = as_type<uint>({origin}[{axis}]);");
                Line($"{Address(7 + axis)} = as_type<uint>({direction}[{axis}]);");
            }

            _indent--;
            Line("}");
            _indent--;
            Line("}");
        }

        // DS_BVH_STACK_PUSH8_POP1_RTN_B32 (DS 0xE1, upstream 3b5896ee4 EmitBvhStack). ADDR is the
        // lane's stack word: count [4:0], entries above the instance parent [9:5], ring cursor
        // [14:10], the ring's first LDS dword [28:15], instance return [29], overflow [30] and
        // returned-to-parent [31]. Each lane's ring holds OFFSET0 entries (8..31, which the decoder
        // checks), consecutive entries 32 dwords apart. DATA0 is the node the lane came from; the
        // eight DATA1 registers are the intersection's children, pushed last to first from where
        // the walk left off, skipping sentinel (0xFFFFFFF8..0xFFFFFFFF) markers. The top entry is
        // then popped into VDST and the stack word written back to ADDR. A ring dword past the LDS
        // is neither written nor read (it pops zero).
        private bool TryEmitBvhStack(Gen5ShaderInstruction instruction, Gen5DataShareControl control, out string error)
        {
            error = string.Empty;
            var capacity = control.SingleOffsetBytes;
            if (capacity is < 8 or > 31 || instruction.Sources.Count != 10 || instruction.Destinations.Count != 2)
            {
                error = $"{instruction.Opcode}: stack capacity {capacity} or operand count is not the decoder's";
                return false;
            }

            // The LDS array the program declares (LdsIndex's mask), which ring dwords are bounded by.
            var ldsDwords = _stage switch
            {
                Gen5MslStage.Compute => _computeLdsDwords,
                Gen5MslStage.Mesh => _meshLdsDwords,
                _ => PrivateLdsDwordCount,
            };
            var cap = $"{capacity}u";
            Line($"if ({ExecCondition("true")})");
            Line("{");
            _indent++;
            var stack = Temp("uint", RawSource(instruction, 0));
            var previous = Temp("uint", RawSource(instruction, 1));
            var nodes = $"t{_nextTemp++}";
            Line($"uint {nodes}[8] = {{ {string.Join(", ", Enumerable.Range(2, 8).Select(index => RawSource(instruction, index)))} }};");
            var walkback = Temp("bool", $"({previous} >> 3) != 0x1FFFFFFFu");
            var scanning = Temp("bool", $"!{walkback} || {string.Join(" || ", Enumerable.Range(0, 8).Select(index => $"{nodes}[{index}] == {previous}"))}");
            var skipLow = Temp("bool", "false");
            var skipHigh = Temp("bool", "false");
            Line("for (int sharpemu_child = 7; sharpemu_child >= 0; sharpemu_child--)");
            Line("{");
            _indent++;
            var node = Temp("uint", $"{nodes}[sharpemu_child]");
            var high = Temp("bool", "sharpemu_child >= 4");
            var sentinel = Temp("bool", $"({node} >> 3) == 0x1FFFFFFFu");
            var marker = Temp("bool", $"{sentinel} && !({high} ? {skipHigh} : {skipLow})");
            Line($"{skipLow} = {skipLow} || ({marker} && ({node} & 2u) == 0u);");
            Line($"{skipHigh} = {skipHigh} || ({high} && {marker} && ({node} & 4u) == 0u);");
            Line($"{scanning} = {scanning} && !({walkback} && {node} == {previous});");
            var push = Temp("bool", $"{scanning} && !({sentinel} || ({high} ? {skipHigh} : {skipLow}))");
            var count = Temp("uint", $"extract_bits({stack}, 0u, 5u)");
            var parent = Temp("uint", $"extract_bits({stack}, 5u, 5u)");
            var cursor = Temp("uint", $"extract_bits({stack}, 10u, 5u)");
            var index = Temp("uint", $"extract_bits({stack}, 15u, 14u) + ({cursor} << 5u)");
            Line($"if ({push} && {index} < {ldsDwords}u) {{ sharpemu_lds[{index}] = {node}; }}");
            var next = Temp("uint", $"{stack} | ({count} == {cap} ? 0x40000000u : 0u)");
            Line($"{next} = {parent} == {cap} ? ({next} & ~0x20000000u) : {next};");
            Line($"{next} = insert_bits({next}, min({count} + 1u, {cap}), 0u, 5u);");
            Line($"{next} = insert_bits({next}, min({parent} + 1u, {cap}), 5u, 5u);");
            Line($"{next} = insert_bits({next}, {cursor} + 1u == {cap} ? 0u : {cursor} + 1u, 10u, 5u);");
            Line($"{stack} = {push} ? {next} : {stack};");
            _indent--;
            Line("}");

            var remaining = Temp("uint", $"extract_bits({stack}, 0u, 5u)");
            var parentDepth = Temp("uint", $"extract_bits({stack}, 5u, 5u)");
            var ring = Temp("uint", $"extract_bits({stack}, 10u, 5u)");
            var returning = Temp("bool", $"({stack} & 0x20000000u) != 0u && {parentDepth} == 0u");
            Line($"{stack} = insert_bits({stack}, {returning} ? 1u : 0u, 31u, 1u);");
            Line($"{stack} = {returning} ? ({stack} & ~0x20000000u) : {stack};");
            var outputNode = Temp("uint", $"({stack} & 0x40000000u) != 0u ? 0xFFFFFFFFu : 0xFFFFFFFEu");
            var outputStack = Temp("uint", $"{stack} & 0x5FFFFFFFu");
            Line($"if ({remaining} != 0u)");
            Line("{");
            _indent++;
            var slot = Temp("uint", $"{ring} == 0u ? {capacity - 1}u : {ring} - 1u");
            var popIndex = Temp("uint", $"extract_bits({stack}, 15u, 14u) + ({slot} << 5u)");
            var popped = Temp("uint", $"insert_bits({stack}, {remaining} - 1u, 0u, 5u)");
            Line($"{popped} = insert_bits({popped}, {parentDepth} - 1u, 5u, 5u);");
            Line($"{popped} = insert_bits({popped}, {slot}, 10u, 5u);");
            var top = Temp("uint", $"{popIndex} < {ldsDwords}u ? sharpemu_lds[{popIndex}] : 0u");
            var discarded = Temp("uint", $"insert_bits({popped}, extract_bits({popped}, 5u, 5u), 0u, 5u) | 0x40000000u");
            var instance = Temp("uint", $"insert_bits(({popped} & 0x20000000u) != 0u ? {discarded} : {popped}, 0u, 5u, 5u) | 0x20000000u");
            Line($"{outputStack} = ({top} & 7u) == 6u ? {instance} : {popped};");
            Line($"{outputNode} = {top};");
            _indent--;
            Line("}");
            // ADDR first, then VDST, as upstream stores them.
            Line($"{VectorExpression(instruction.Destinations[1].Value)} = {outputStack};");
            Line($"{VectorExpression(instruction.Destinations[0].Value)} = {outputNode};");
            _indent--;
            Line("}");
            return true;
        }
    }
}
