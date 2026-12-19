// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later
// kbench skeleton: the texture traffic of 23806EB3's exercised path (G-buffer reads, light masks,
// two directional-light samples, the output read and write) with none of the lighting math.
#include <metal_stdlib>
using namespace metal;
struct Gen5StageResources
{
    device uint* buffer_0 [[id(0)]];
    device uint* buffer_1 [[id(1)]];
    constant uint* buffer_2 [[id(2)]];
    device uint* buffer_3 [[id(3)]];
    array<uint, 4> buffer_bytes [[id(4)]];
    array<texture2d<float>, 5> sampled_float_2d [[id(8)]];
    array<texture2d_array<float>, 2> sampled_float_2d_array [[id(13)]];
    array<texture2d<uint>, 1> sampled_uint_2d [[id(15)]];
    array<texture2d_array<uint>, 1> sampled_uint_2d_array [[id(16)]];
    array<texture2d<float, access::write>, 1> storage_float_2d [[id(17)]];
    array<texture2d_array<float>, 1> sampled_float_cube [[id(18)]];
    array<depth2d_array<float>, 1> sampled_compare_float_2d_array [[id(19)]];
    array<sampler, 3> samplers [[id(20)]];
    constant uint* flattened_table [[id(23)]];
    uint flattened_table_words [[id(24)]];
    device atomic_uint* step_report [[id(25)]];
};
[[max_total_threads_per_threadgroup(64)]] kernel void gen5_cs(
    constant Gen5StageResources& r [[buffer(0)]], constant uint* push [[buffer(1)]],
    uint3 lid [[thread_position_in_threadgroup]], uint3 gid [[threadgroup_position_in_grid]])
{
    uint tile = r.buffer_1[gid.x + r.buffer_0[4]];
    uint tw = r.flattened_table[112];
    uint2 p = uint2((tile % tw) * 8u + lid.x, (tile / tw) * 8u + lid.y);
    if (p.x >= r.flattened_table[113] || p.y >= r.flattened_table[114]) return;
    uint st = r.sampled_uint_2d[0].read(p).y;
    if ((st & 0x40u) == 0u) return;
    float4 acc = r.sampled_float_2d[0].read(p);
    uint m = r.sampled_uint_2d_array[0].read(p, 0).x | r.sampled_uint_2d_array[0].read(p, 1).x | r.sampled_uint_2d_array[0].read(p, 2).x;
    acc += r.sampled_float_2d[1].read(p);
    float2 uv = (float2(p) + 0.5f) / float2(1920.0f, 1080.0f);
    acc += r.sampled_float_2d[2].sample(r.samplers[0], uv, level(0.0f));
    for (uint i = 0; i < 3u; i++)
        acc += r.sampled_float_2d_array[0].sample(r.samplers[0], uv * (1.0f + i), i, gradient2d(float2(0.001f), float2(0.001f)));
    acc += r.sampled_float_2d[3].read(p);
    acc += r.sampled_float_2d[4].read(p);
    r.storage_float_2d[0].write(acc + float4(as_type<float>(m)), p);
}
