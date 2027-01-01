// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// The SHARPEMU_ variables the MSL translator reads. The shared translation disk cache keys only its own list
/// (TranslationDiskCache.KeyedVariables, the SPIR-V translator's and the shared planner's switches), so the Metal host puts
/// <see cref="Stamp"/> into the backend stamp it opens the cache with: a translation stored under one setting of a switch
/// that changes the MSL is never read back under another. Every variable named in this assembly's source is in
/// <see cref="Translation"/> or <see cref="Diagnostics"/> (Gen5MslTranslationSwitchesTests reads the source to check it).
/// </summary>
public static class Gen5MslTranslationSwitches
{
    /// <summary>Variables whose value can change a translation's MSL or reflection.</summary>
    public static readonly string[] Translation =
    [
        "SHARPEMU_BALLOT",
        "SHARPEMU_BRIDGE_COMPUTE_WAVES",
        "SHARPEMU_DIAG_RCP_ZERO_HASH",
        "SHARPEMU_LB",
        "SHARPEMU_LOD_STATS",
        "SHARPEMU_MASKOP",
        "SHARPEMU_METAL_FORMAT_LOAD_COMPONENT_BOUNDS",
        "SHARPEMU_METAL_SHADER_CLOCK_STEP",
        "SHARPEMU_METAL_SHARED_CALL_BODIES",
        "SHARPEMU_METAL_V2_ELIDE_CLIPPED_LOADS",
        "SHARPEMU_MSL_ADDRESS_REGIONS",
        "SHARPEMU_MSL_ALIAS_BRIDGE_LDS",
        "SHARPEMU_MSL_BRANCHLESS_LOADS",
        "SHARPEMU_MSL_BRANCHLESS_VALUES",
        "SHARPEMU_MSL_BRIDGE_PARTIAL_GROUPS",
        "SHARPEMU_MSL_BUFFER_WORD_CONSTANT_LIMIT",
        "SHARPEMU_MSL_BVH_FLOAT_BOXES",
        "SHARPEMU_MSL_BVH_NODE_TEST",
        "SHARPEMU_MSL_BYTEBIAS",
        "SHARPEMU_MSL_CHEAP_FLOAT_WRAPPERS",
        "SHARPEMU_MSL_COMPUTE_LANE_BITS",
        "SHARPEMU_MSL_CONSTANTTABLES",
        "SHARPEMU_MSL_CONTRACT",
        "SHARPEMU_MSL_DEBUG_HASH",
        "SHARPEMU_MSL_DEBUG_NO_DISCARD",
        "SHARPEMU_MSL_DEBUG_VS_POSITION",
        "SHARPEMU_MSL_DEBUG_VS_WORD",
        "SHARPEMU_MSL_DECODED_FORMAT_LOADS",
        "SHARPEMU_MSL_DEVICESPAN",
        "SHARPEMU_MSL_DEVICE_BRIDGE",
        "SHARPEMU_MSL_DEVICE_FALLBACK_CALLS",
        "SHARPEMU_MSL_DEVICE_FORMAT_FETCH",
        "SHARPEMU_MSL_DWORDACCESS",
        "SHARPEMU_MSL_EARLYZ",
        "SHARPEMU_MSL_EXECGUARD",
        "SHARPEMU_MSL_EXEC_LANE_SPILLS",
        "SHARPEMU_MSL_EXEC_RUNS",
        "SHARPEMU_MSL_EXEC_WWM",
        "SHARPEMU_MSL_EXIT_ARM_JOINS",
        "SHARPEMU_MSL_EXIT_TAILS",
        "SHARPEMU_MSL_FASTRCP",
        "SHARPEMU_MSL_FLAT_ADDRESSES",
        "SHARPEMU_MSL_FMINMAX",
        "SHARPEMU_MSL_FORMAT_FETCH",
        "SHARPEMU_MSL_FUSE_MAD",
        "SHARPEMU_MSL_GDS_M0_BASE",
        "SHARPEMU_MSL_GEOMETRY_CAPACITY",
        "SHARPEMU_MSL_GROUP_BARRIERS",
        "SHARPEMU_MSL_GROUP_HALF_BRANCHES",
        "SHARPEMU_MSL_GROUP_WAITS",
        "SHARPEMU_MSL_HALF_BRANCHES",
        "SHARPEMU_MSL_HALF_LOOPS",
        "SHARPEMU_MSL_HALF_TURN_TRIG",
        "SHARPEMU_MSL_HEAP_HELPERS",
        "SHARPEMU_MSL_HEAP_REQUESTS",
        "SHARPEMU_MSL_INDEXED_CANDIDATES",
        "SHARPEMU_MSL_LABELLED_FLOW",
        "SHARPEMU_MSL_LANE_SKIPS",
        "SHARPEMU_MSL_LANE_SLOT_LDS",
        "SHARPEMU_MSL_LANE_SLOT_WAVE32",
        "SHARPEMU_MSL_LDSSIZE",
        "SHARPEMU_MSL_LDS_ATOMIC_ORDER",
        "SHARPEMU_MSL_LDS_RANGE_PROOF",
        "SHARPEMU_MSL_LEAN_ENTRY",
        "SHARPEMU_MSL_MASKBALLOT",
        "SHARPEMU_MSL_MASK_PAIRS",
        "SHARPEMU_MSL_MATHMODE",
        "SHARPEMU_MSL_MESH_EXIT_JOIN",
        "SHARPEMU_MSL_MESH_HOT_LDS",
        "SHARPEMU_MSL_MESH_LDS_FORWARDING",
        "SHARPEMU_MSL_MESH_LDS_THRESHOLD",
        "SHARPEMU_MSL_MOVREL",
        "SHARPEMU_MSL_MOVREL_SELECTS",
        "SHARPEMU_MSL_MULTIWAVE64",
        "SHARPEMU_MSL_MULTIWAVE64_BY_NEED",
        "SHARPEMU_MSL_MULTI_EXIT_LOOPS",
        "SHARPEMU_MSL_NARROW_PARTIAL_WAVES",
        "SHARPEMU_MSL_NATIVE_FLOAT_EDGES",
        "SHARPEMU_MSL_ONE_PASS_WATERFALLS",
        "SHARPEMU_MSL_PACKED_FORMAT_LOADS",
        "SHARPEMU_MSL_PACK_HALF_STEP",
        "SHARPEMU_MSL_PC_PROBE",
        "SHARPEMU_MSL_PERSISTENT_FENCES",
        "SHARPEMU_MSL_PERSISTENT_RECORDS",
        "SHARPEMU_MSL_PER_PIXEL_HEAP",
        "SHARPEMU_MSL_PER_PIXEL_WALKS",
        "SHARPEMU_MSL_PIXEL_LANE_BITS",
        "SHARPEMU_MSL_PIXEL_LANE_SPILLS",
        "SHARPEMU_MSL_PIXEL_MASK_NUMBERS",
        "SHARPEMU_MSL_PIXEL_SINGLE_LANE",
        "SHARPEMU_MSL_PIXEL_UNREAD_MASKS",
        "SHARPEMU_MSL_QUAD_WAVES",
        "SHARPEMU_MSL_READLANE_FUSE",
        "SHARPEMU_MSL_REGALLOC",
        "SHARPEMU_MSL_REGINIT",
        "SHARPEMU_MSL_RELAXED_STRUCTURE",
        "SHARPEMU_MSL_ROTATED_RUN_TESTS",
        "SHARPEMU_MSL_RUNNING_LANE_SWIZZLES",
        "SHARPEMU_MSL_RUNTIME_DWORD_FORMAT",
        "SHARPEMU_MSL_SCALAR_CONSTANT_BESIDE_WRITES",
        "SHARPEMU_MSL_SCALAR_CONSTANT_BUFFERS",
        "SHARPEMU_MSL_SCALAR_CONSTANT_STAGES",
        "SHARPEMU_MSL_SHARED_LOAD_TESTS",
        "SHARPEMU_MSL_SPILLCOPY",
        "SHARPEMU_MSL_STATE_WORD_CONSTANTS",
        "SHARPEMU_MSL_STATIC_SCRATCH",
        "SHARPEMU_MSL_STEPCAP_PROBE",
        "SHARPEMU_MSL_STEPCAP_PROBE_HASH",
        "SHARPEMU_MSL_STEPCAP_PROBE_IF",
        "SHARPEMU_MSL_STRUCTURED",
        "SHARPEMU_MSL_SUBWORD_LDS",
        "SHARPEMU_MSL_TABLEPAD",
        "SHARPEMU_MSL_TAIL_REGIONS",
        "SHARPEMU_MSL_TGHINT",
        "SHARPEMU_MSL_TRACE_GDS",
        "SHARPEMU_MSL_UNOBSERVED_ALU",
        "SHARPEMU_MSL_UNOBSERVED_EXACT",
        "SHARPEMU_MSL_UNOBSERVED_SPILLED",
        "SHARPEMU_MSL_UNOBSERVED_LANES",
        "SHARPEMU_MSL_UNOBSERVED_NESTED",
        "SHARPEMU_MSL_UNOBSERVED_PREVIOUS",
        "SHARPEMU_MSL_UNSIGNED_TEXEL_GUARDS",
        "SHARPEMU_MSL_VECLOAD",
        "SHARPEMU_MSL_WAVE_SCANS",
        "SHARPEMU_MSL_WAVE_UNIFORM",
        "SHARPEMU_SCCANY",
        "SHARPEMU_SHADER_MAX_STEPS",
        "SHARPEMU_SHADER_MAX_STEPS_GRAPHICS",
        "SHARPEMU_SHADER_MAX_STEPS_PER_LOOP",
        "SHARPEMU_SHADER_STEP_CAP_SHARED",
        // Dumping labels each structured block in the MSL ({ // block N), so a dumped translation is different
        // text: a translation stored without it would not match its re-translation once its source is released.
        "SHARPEMU_SHADER_MSL_DUMP_DIR",
        "SHARPEMU_VREAD",
        "SHARPEMU_VWRITE",
    ];

    /// <summary>Variables that only log or dump what a translation made, never what it makes.</summary>
    public static readonly string[] Diagnostics =
    [
        "SHARPEMU_MSL_HALF_BRANCH_REPORT",
        "SHARPEMU_MSL_MULTIWAVE64_TRACE",
        "SHARPEMU_MSL_STATIC_SCRATCH_REPORT",
        "SHARPEMU_MSL_STRUCTURE_REPORT",
        "SHARPEMU_MSL_WATERFALL_REPORT",
        "SHARPEMU_MSL_WAVE_SCAN_REPORT",
        "SHARPEMU_SHADER_MSL_DUMP_HASH",
    ];

    /// <summary>The set <see cref="Translation"/> variables and their values (an empty value kept apart from an unset one).</summary>
    public static string Stamp() => Stamp(Environment.GetEnvironmentVariable);

    public static string Stamp(Func<string, string?> variable)
    {
        ArgumentNullException.ThrowIfNull(variable);
        var stamp = new StringBuilder("msl_switches");
        foreach (var name in Translation)
        {
            if (variable(name) is { } value)
            {
                stamp.Append(';').Append(name).Append('=').Append(value);
            }
        }

        return stamp.ToString();
    }
}
