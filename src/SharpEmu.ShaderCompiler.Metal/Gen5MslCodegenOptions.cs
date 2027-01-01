// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// Codegen switches, passed per compile so a harness can translate the same program two
/// ways in one process without racing other compiles. The emulator uses
/// <see cref="FromEnvironment"/>, which is how each half of the change can be taken out
/// during bring-up.
/// </summary>
/// <param name="StructuredControlFlow">Nest the blocks in if/else and while instead of
/// running them from a PC dispatcher. <c>SHARPEMU_MSL_STRUCTURED=0</c> forces the
/// dispatcher.</param>
/// <param name="RegisterAllocation">Declare only the guest registers a program names,
/// instead of both register files at their architectural size.
/// <c>SHARPEMU_MSL_REGALLOC=0</c> forces the full files.</param>
/// <param name="ForceRegisterInitialization">Zero-fill every declared register instead of
/// only the ones some path reads before writing. <c>SHARPEMU_MSL_REGINIT=1</c> turns this
/// on.</param>
/// <param name="ExecGuardElision">Drop the per-lane EXEC guard where the program proves
/// every lane is set. <c>SHARPEMU_MSL_EXECGUARD=0</c> keeps every guard.</param>
/// <param name="BoundedRelativeMoves">Resolve V_MOVREL*'s register — from M0's known
/// values where straight-line code produces them, and otherwise over the registers the
/// program touches — so the register file needs no run-time index and can be scalarized.
/// <c>SHARPEMU_MSL_MOVREL=0</c> indexes the file instead, which keeps it an array.</param>
/// <param name="RawDwordAccess">Read and write a raw buffer dword with one indexed
/// access, which is how the GCN ISA addresses it and what the SPIR-V backend emits,
/// instead of assembling it from bytes. <c>SHARPEMU_MSL_DWORDACCESS=0</c> goes back to
/// the byte path.</param>
/// <param name="UniformTablesInConstantSpace">Point at the read-only uniform tables (the
/// user-data words, the flattened resource table) through the constant address space,
/// which is Apple's uniform datapath, instead of the device one.
/// <c>SHARPEMU_MSL_CONSTANTTABLES=0</c> goes back to device.</param>
/// <param name="DispatchThreadgroupMemory">Declare the threadgroup memory the dispatch
/// allocated rather than the full 32 KB. Threadgroup memory is a hard occupancy limit, so
/// this is the difference between one threadgroup per core and many.
/// <c>SHARPEMU_MSL_LDSSIZE=0</c> declares all of it.</param>
/// <param name="DeadMaskBallotElision">Skip a wave64 VCC or EXEC ballot whose 64-bit pair
/// nothing reads before it is overwritten, which saves the two threadgroup barriers the
/// cross-simdgroup exchange costs. <c>SHARPEMU_MSL_MASKBALLOT=0</c> materializes every
/// ballot.</param>
/// <param name="ElideByteBias">Drop the per-buffer byte bias (the packed memory-offset
/// bytes of the shader data) from every buffer address. The Metal host never writes
/// those bytes, so each bias is zero and the read and add are dead work.
/// <c>SHARPEMU_MSL_BYTEBIAS=1</c> keeps them.</param>
/// <param name="MipStatisticsFunctionConstant">Guard each GET_LOD_STATS counter site with the
/// function constant <see cref="Gen5MslShader.MipStatisticsFunctionConstantName"/>, so the
/// host compiles the counters out of a pixel pipeline until the title asks for LOD
/// statistics. The MSL text does not depend on when that happens, only the function the host
/// makes of it. <c>SHARPEMU_LOD_STATS=always</c> leaves the sites unguarded: a pipeline has
/// the counters from the first draw.</param>
/// <param name="GraphicsLoopStepCap">Charge the step cap on every loop iteration of a structured
/// vertex or pixel program too. The cap is for a mistranslated exit condition that would wedge
/// the queue; a graphics program's runaway loop is ended by the GPU watchdog, and the counter
/// is a register and a compare on every back edge. Compute and mesh programs keep the cap
/// either way. <c>SHARPEMU_SHADER_MAX_STEPS_GRAPHICS=1</c> restores it.</param>
/// <param name="LaneSpillCopies">Serve a V_READLANE_B32 that reloads an SGPR the guest compiler
/// spilled to a VGPR lane from a per-thread copy taken at the spill: for wave64 it saves the
/// cross-simdgroup exchange and its barrier, and it keeps the spill when the lane is missing from
/// a partial simdgroup (see <see cref="Ir.Gen5LaneSpillAnalysis"/>). <c>SHARPEMU_MSL_SPILLCOPY=0</c>
/// reads every lane, except in a stage that models a single lane, where only the copy is right.</param>
/// <param name="PersistentWaitFences">Make every S_WAITCNT of a persistent-thread kernel a
/// device-scope memory fence. Such a kernel hands work between workgroups through memory: a
/// group stores an item, waits for its stores (S_WAITCNT_VSCNT), then publishes it with an
/// atomic, and a consumer loads the published index and waits before it loads the item. The
/// guest GPU's L2 makes a completed store visible to every CU; Metal orders nothing between a
/// plain store and a relaxed atomic, so another workgroup could take the index before the item,
/// and nothing makes the store leave the producer's cache soon: a consumer polled until it did.
/// UE5's two Nanite culling kernels took 58 and 34 ms of a 260 ms Black Myth: Wukong cinematic
/// frame doing that at 64 workgroups, and 0.1 ms with the fences; with more workgroups they
/// also handed out stale clusters (black speckles over the army).
/// <c>SHARPEMU_MSL_PERSISTENT_FENCES=0</c> leaves S_WAITCNT a no-op there too.</param>
/// <param name="PersistentRecordLocks">Make a persistent-thread kernel's multi-dword buffer
/// records one unit to other workgroups: a STORE_DWORDX2-X4 takes the sequence lock of its
/// first dword and a GLC LOAD_DWORDX3/X4 reads under it, as a GLC LOAD_DWORDX2 already does. The
/// guest writes and reads such a record with one instruction, which other CUs see whole; here
/// each dword is its own access, and UE5's Nanite culling read queue records half written.
/// <c>SHARPEMU_MSL_PERSISTENT_RECORDS=0</c> accesses them dword by dword.</param>
/// <param name="DeviceAddressSpans">Resolve a multi-dword global or device-buffer access (GLOBAL_LOAD/STORE
/// DWORDX2-X4, BUFFER_LOAD/STORE through a device descriptor) once for the whole span instead of
/// walking the page table per dword: a span inside one 16 KB page indexes off the one pointer and
/// one that crosses a page falls back to the per-dword path. <c>SHARPEMU_MSL_DEVICESPAN=0</c>
/// resolves every dword alone.</param>
/// <param name="EarlyFragmentTests">Declare <c>[[early_fragment_tests]]</c> on a pixel function whose
/// guest DB_SHADER_CONTROL asks for early Z (<see cref="ShaderCompileRequest.PixelEarlyDepth"/>): Metal
/// only tests depth before the shader on its own for a function that writes no memory, so a shader
/// with buffer or image stores ran for fragments the guest hardware would have rejected first.
/// <c>SHARPEMU_MSL_EARLYZ=0</c> leaves the choice to Metal.</param>
/// <param name="VectorDwordLoads">Read the dwords of an S_BUFFER_LOAD/S_LOAD_DWORDXn from a bound
/// buffer, and of a BUFFER_LOAD_DWORDXn with a contiguous address, in runs of up to four behind one
/// bounds check (sharpemu_load_dwords) instead of one checked load per dword. A run that crosses
/// the end of the binding still reads each dword alone, so nothing a shader sees changes.
/// <c>SHARPEMU_MSL_VECLOAD=0</c> loads dword by dword.</param>
/// <param name="ThreadgroupSizeHint">Declare a compute kernel's workgroup size as
/// <c>[[max_total_threads_per_threadgroup(N)]]</c>, so the compiler budgets registers for the N
/// threads the dispatch launches rather than the device's 1024. Only a size the dispatch is
/// known to use (more than one thread) is declared. <c>SHARPEMU_MSL_TGHINT=0</c> leaves it
/// out.</param>
/// <param name="RuntimeDwordFormatLoads">Read identity-swizzled 32-bit formatted buffer
/// components as one checked run when the current descriptor permits it. Other formats,
/// swizzles and bounds retain the general decoder. <c>SHARPEMU_MSL_RUNTIME_DWORD_FORMAT=0</c>
/// disables this run-time fast path.</param>
/// <param name="NativeFloatMinMax">Lower V_MIN/MAX/MIN3/MAX3/MED3_F32 outside IEEE mode to float
/// compares and selects on the operand bits, where that gives the bit-level helpers' answer for
/// every input: against an inline constant, and between two registers while FLOAT_MODE flushes
/// f32 input denormals. Everything else keeps the helpers. <c>SHARPEMU_MSL_FMINMAX=0</c> keeps
/// the helpers everywhere.</param>
/// <param name="ConstantTableSlots">Read a flattened-table word at a slot fixed at translation
/// time without the bounds select: the shader reports the highest such slot
/// (<see cref="Gen5MslShader.FlattenedTableMinimumWords"/>) and the host zero-pads the table it
/// uploads to it, so a slot past the evaluated table still reads 0.
/// <c>SHARPEMU_MSL_TABLEPAD=0</c> keeps the select.</param>
/// <param name="FastReciprocals">Lower V_RCP/V_RSQ_F32 to the fast:: forms, retaining
/// input flush and special results (0, infinity, negative, NaN). Device sweeps check a
/// one-ULP budget against the precise forms. V_SQRT_F32 stays precise because fast::sqrt
/// exceeded that budget. <c>SHARPEMU_MSL_FASTRCP=0</c> keeps the precise forms.</param>
/// <param name="ContractPixelCompute">Leave out <c>#pragma clang fp contract(off)</c> in pixel and
/// compute programs, so the relaxed math mode may fuse a multiply and an add. V_MAD_F32 rounds
/// the product on the guest, so a fused result can differ by an ULP; vertex and mesh programs,
/// which feed positions, keep the pragma either way. Off by default;
/// <c>SHARPEMU_MSL_CONTRACT=1</c> turns it on.</param>
/// <param name="FusedLaneReads">Two V_READLANE_B32 in a row from constant lanes of a guest wave64
/// share one exchange (two value slots, one barrier) instead of one each. The wave-scan and
/// reduction idiom reads lane 31 and lane 63 back to back. A pair whose second lane is not an
/// inline constant keeps one exchange each. <c>SHARPEMU_MSL_READLANE_FUSE=0</c> keeps one
/// exchange per read.</param>
/// <param name="FuseLegacyMultiplyAdd">Emit V_MAD_F32, V_MADAK/MADMK_F32 and V_MAC_F32 as one fused
/// multiply-add in compute programs and in pixel programs that export no depth. The guest rounds the
/// product before the add, so the fused result differs wherever that rounding mattered: by at most half
/// an ULP of the product in the sum, and a result just under the smallest normal flushes to zero where
/// the guest kept the addend (Rdna2AluConformanceTests, which runs with this off, would fail the MAD/MAC forms with it on). It never
/// touches compares, NaN ordering or any other instruction, unlike <see cref="ContractPixelCompute"/>.
/// Vertex, mesh and depth-exporting pixel programs, which feed positions and depth, never fuse. The heavy
/// Demon's Souls kernels are mostly V_MAD_F32, each two operations unfused: about 5 ms of an 82 ms frame.
/// The fused form is not bit-exact for MAD/MAC. On by default; <c>SHARPEMU_MSL_FUSE_MAD=0</c> restores
/// the exact two-operation form.</param>
public sealed record Gen5MslCodegenOptions(
    bool StructuredControlFlow = true,
    bool RegisterAllocation = true,
    bool ForceRegisterInitialization = false,
    bool ExecGuardElision = true,
    bool BoundedRelativeMoves = true,
    bool RawDwordAccess = true,
    bool UniformTablesInConstantSpace = true,
    bool DispatchThreadgroupMemory = true,
    bool DeadMaskBallotElision = true,
    bool ElideByteBias = true,
    bool MipStatisticsFunctionConstant = true,
    bool GraphicsLoopStepCap = false,
    bool LaneSpillCopies = true,
    bool PersistentWaitFences = true,
    bool PersistentRecordLocks = true,
    bool DeviceAddressSpans = true,
    bool EarlyFragmentTests = true,
    bool VectorDwordLoads = true,
    bool ThreadgroupSizeHint = true,
    bool NativeFloatMinMax = true,
    bool ConstantTableSlots = true,
    bool FastReciprocals = true,
    bool ContractPixelCompute = false,
    bool RuntimeDwordFormatLoads = true,
    bool FusedLaneReads = true,
    bool FuseLegacyMultiplyAdd = true)
{
    /// <summary>Diagnostic threshold for moving mesh LDS from threadgroup memory to the
    /// device pool, in bytes. The supported mesh allocation is at most 16 KiB. Zero
    /// selects the device pool for every nonempty allocation; 16384 keeps all allocations
    /// in threadgroup memory. The default preserves the existing 12 KiB policy.</summary>
    public uint MeshDeviceLdsThresholdBytes { get; init; } = 12288;

    /// <summary>Experimental structured mesh exits, enabled with SHARPEMU_MSL_MESH_EXIT_JOIN=1.
    /// A single hardware wave may also publish its output at a loop-limit exit.</summary>
    public bool MeshExitJoin { get; init; }

    /// <summary>Constant indexing of provably invariant private scratch slots.
    /// SHARPEMU_MSL_STATIC_SCRATCH=0 retains dynamic addressing.</summary>
    public bool StaticScratchSlots { get; init; } = true;

    /// <summary>Experimental removal of pure ALU guards when inactive values cannot
    /// be observed. SHARPEMU_MSL_UNOBSERVED_ALU=1 enables this for wave32 compute
    /// and single-wave mesh shaders; =all also for pixel, vertex and wave64 compute
    /// programs (<see cref="UnobservedAluAllStages"/>).</summary>
    public bool UnobservedAluWrites { get; init; }

    /// <summary>Consecutive lane-local VALU instructions under one EXEC share a single
    /// "if (exec)" block instead of a guard on every write (Gen5MslTranslator.ExecGuard.cs).
    /// SHARPEMU_MSL_EXEC_RUNS=0 guards each write again.</summary>
    public bool ExecRuns { get; init; } = true;

    /// <summary>Tests only: every EXEC run fails the check of its text. No instruction a run holds does, and what
    /// follows a refusal has to work all the same.</summary>
    internal bool RefuseExecRuns { get; init; }

    /// <summary>Tests only: the step limit of this program in place of SHARPEMU_SHADER_MAX_STEPS, so that reaching it
    /// takes a moment. A mesh shader that spins to the usual limit can hang a busy GPU.</summary>
    internal int? StepLimit { get; init; }

    /// <summary>EXEC guard elision follows a saved full EXEC that the guest parks in a VGPR
    /// lane (V_WRITELANE_B32) and reloads (V_READLANE_B32) before restoring it, so the code
    /// after such an if counts as running with every lane set again
    /// (<see cref="Ir.Gen5ExecFullAnalysis"/>). SHARPEMU_MSL_EXEC_LANE_SPILLS=0 stops at the
    /// first spilled mask, as before.</summary>
    public bool ExecLaneSpills { get; init; } = true;

    /// <summary>EXEC guard elision knows a whole-wave-mode section (S_OR_SAVEEXEC exec, -1 or
    /// S_ORN2_SAVEEXEC exec, exec up to the move of the saved mask back into EXEC) runs with
    /// every lane set, and the lane-exact unobserved writes count the lanes such a section wakes
    /// as reading only what it reads and what they read once it hands EXEC back
    /// (<see cref="Ir.Gen5LaneObservationAnalysis"/>), not every register live after its entry.
    /// SHARPEMU_MSL_EXEC_WWM=0 treats the entry as an unknown EXEC write, as before.</summary>
    public bool ExecWholeWave { get; init; } = true;

    /// <summary>Cheaper exact wrappers around the f32 transcendentals: the denormal flush tests
    /// the exponent field alone (a zero field is a zero or a denormal, both of which become the
    /// zero of their sign), and V_SQRT/RSQ/LOG_F32 pick the ISA's 0xFFC00000 from the flushed
    /// operand's sign instead of testing the result and the operand for NaN.
    /// SHARPEMU_MSL_CHEAP_FLOAT_WRAPPERS=0 keeps the previous forms.</summary>
    public bool CheapFloatWrappers { get; init; } = true;

    /// <summary>Leaves out what the GPU does by itself around the f32 instructions. In every stage: V_RCP and V_EXP_F32 without a
    /// flush of the operand and the result, and V_CVT_U32_F32 without a clamp, give the same bits for all 2^32 inputs;
    /// V_RSQ and V_FRACT_F32 as well but for the bits of a NaN; the sine and cosine of a turn are the fast forms (two of 2.1
    /// billion differ). Compute programs and pixel programs without a depth export, the ones
    /// <see cref="FuseLegacyMultiplyAdd"/> applies to, also take
    /// <list type="bullet">
    /// <item>V_LOG_F32 as the native log2: exact for powers of two, within one ulp for all but 0.02 % of the inputs and four for
    /// those, against the guest's polynomial;</item>
    /// <item>V_SQRT_F32 as the fast form and one Newton step: exact for squares, within two ulp for all;</item>
    /// <item>V_MIN, V_MAX, V_MIN3, V_MAX3 and V_MED3_F32 with two constants as fmin and fmax, while FLOAT_MODE flushes f32 input
    /// denormals: a NaN still gives the other operand, but either zero may come out of two, and a denormal may stay one;</item>
    /// <item>V_CVT_PKRTZ_F16_F32 without <see cref="PackHalfStep"/>: halves below 2^-14 rounded to the nearest step of 2^-24, not toward zero;</item>
    /// <item>an output scale without the positive zero it makes of a negative one;</item>
    /// <item>V_CUBESC_F32 and V_CUBETC_F32 without the flush of their operands: a denormal may stay one.</item>
    /// </list>
    /// Every program takes V_CUBEID_F32 and V_CUBEMA_F32 without that flush, and the conversion of a pixel program's own
    /// position to an unsigned integer as a cast (Gen5MslTranslator.PixelPosition.cs); both keep every bit.
    /// SHARPEMU_MSL_NATIVE_FLOAT_EDGES=0 emits the guest's rules around each.</summary>
    public bool NativeFloatEdges { get; init; } = true;

    /// <summary>A DPP read whose source lane is known to have a thread takes the value, or the zero of an EXEC-clear lane, from
    /// that lane with one shuffle: quad_perm in a pixel program (a derivative taken by hand), every DPP16 control in a compute
    /// program whose SIMD-groups are full. A ROW_MASK and BANK_MASK that gate nothing are left out
    /// (Gen5MslTranslator.QuadSwizzle.cs). The results are the same bits. SHARPEMU_MSL_RUNNING_LANE_SWIZZLES=0 asks the wave for
    /// every read.</summary>
    public bool RunningLaneSwizzles { get; init; } = true;

    /// <summary>A compute program's threads test their ids only against a thread count the dispatch has, and the launch mask of a
    /// group the dispatch can end inside comes from three counts, not from a loop over its lanes
    /// (Gen5MslTranslator.LeanEntry.cs). SHARPEMU_MSL_LEAN_ENTRY=0 emits both as before.</summary>
    public bool LeanComputeEntry { get; init; } = true;

    /// <summary>V_SIN_F32 and V_COS_F32 as sinpi and cospi of the operand's fraction of a turn, without tests around them, in
    /// the programs <see cref="NativeFloatEdges"/> takes the native log2 in. Over all 2^32 inputs on an M4 the results are NaN for
    /// the same ones and at most 2.2e-7 from the other form's; a sample against double precision is at most 1.3e-7 off, the
    /// other form 2.2e-7. The sine of a negative zero is a positive one.
    /// SHARPEMU_MSL_HALF_TURN_TRIG=0 reduces the operand to one turn first.</summary>
    public bool HalfTurnTrig { get; init; } = true;

    /// <summary>The fast path of a formatted load tests with one comparison that its run of dwords is aligned and inside the
    /// binding (Gen5MslTranslator.RunTests.cs). SHARPEMU_MSL_ROTATED_RUN_TESTS=0 makes the three tests.</summary>
    public bool RotatedRunTests { get; init; } = true;

    /// <summary>V_CVT_PKRTZ_F16_F32 as half() and one step back where that rounded away from zero: the guest's bits for every
    /// input, without a clamp or a test for infinity (Gen5MslTranslator.HalfTowardZero.cs).
    /// SHARPEMU_MSL_PACK_HALF_STEP=0 keeps the clamp and the bit mask.</summary>
    public bool PackHalfStep { get; init; } = true;

    /// <summary>A wave64 compute group of at most 32 threads that must run as one wave, and whose EXEC never holds a lane the
    /// launch left off, runs as one simdgroup and not as two with the upper one idle (Gen5MslTranslator's PadsToOneSimdgroup).
    /// SHARPEMU_MSL_NARROW_PARTIAL_WAVES=0 pads it to 64 threads.</summary>
    public bool NarrowPartialWaves { get; init; } = true;

    /// <summary>What the bound images and samplers decide - a store's channel order and range, a comparison's function and view -
    /// is a function constant beside the buffer words (<see cref="BufferWordConstants"/>, Gen5MslTranslator.StateWords.cs).
    /// SHARPEMU_MSL_STATE_WORD_CONSTANTS=0 has the program read it.</summary>
    public bool StateWordConstants { get; init; } = true;

    /// <summary>A texel address is compared with its extent once, as unsigned. SHARPEMU_MSL_UNSIGNED_TEXEL_GUARDS=0 compares
    /// it with zero and with the extent.</summary>
    public bool UnsignedTexelGuards { get; init; } = true;

    /// <summary>A pixel program that asks its wave something asks its quad: which fragments share a wave is not the program's to
    /// know, and a wave of one quad is one the guest makes (Gen5MslTranslator.QuadWaves.cs). SHARPEMU_MSL_QUAD_WAVES=0 makes the
    /// SIMD-group the wave.</summary>
    public bool QuadWaves { get; init; } = true;

    /// <summary>What a pixel program with host interpolants interpolates lies in as few vectors as hold it
    /// (Gen5InterpolantPacking). Its vertex stage follows the process-wide setting, so only a test sets it here.</summary>
    public bool PackInterpolants { get; init; } = Gen5InterpolantPacking.Enabled;

    /// <summary>Values that choose between two results compute both and select (sharpemu_pick, sharpemu_fmax_f32 and
    /// sharpemu_element_in_range in Templates/prelude.msl): V_MIN/MAX/SQRT/RSQ/FRACT/CVT_F32, the first set bit of a mask
    /// and the range check of a V# in scalar registers. With ?: and &amp;&amp; in place Metal keeps each as branches. The results
    /// are the same; 14 large compute programs (most of 4 to 5 million characters) compile with a sixth less work, to 28 % fewer
    /// instructions (compiler service instructions retired, pipeline statistics on an M4).
    /// SHARPEMU_MSL_BRANCHLESS_VALUES=0 keeps the previous forms.</summary>
    public bool BranchlessValues { get; init; } = true;

    /// <summary>In a one-wave wave64 compute group, an S_CBRANCH_EXECZ over a forward body that
    /// holds only lane-local work, narrows EXEC only and leaves no live scalar value behind tests
    /// each half's own lanes, so the S_AND_SAVEEXEC before it needs no exchange between the two
    /// simdgroups (Gen5MslTranslator.HalfBranches.cs). SHARPEMU_MSL_HALF_BRANCHES=0 tests the
    /// whole wave's EXEC, as before.</summary>
    public bool HalfLocalExecBranches { get; init; } = true;

    /// <summary><see cref="HalfLocalExecBranches"/> in a compute group of several bridged waves too, whose
    /// halves otherwise poll each other at a pair barrier for every such branch.
    /// SHARPEMU_MSL_GROUP_HALF_BRANCHES=0 keeps it to one-wave groups.</summary>
    public bool HalfLocalGroupBranches { get; init; } = true;

    /// <summary>A scan of the rows that a wave64 compute program makes to reduce a register over the wave (four DPP row
    /// shifts, V_PERMLANEX16, reads of lanes 31 and 63) as one SIMD-group reduction a half and one exchange, where nothing
    /// else reads the scan (<see cref="Ir.Gen5WaveScanAnalysis"/>, Gen5MslTranslator.WaveScans.cs).
    /// SHARPEMU_MSL_WAVE_SCANS=0 emits the scan as written.</summary>
    public bool WaveScanReductions { get; init; } = true;

    /// <summary>In a wave64 compute program, an S_CBRANCH_VCCZ/VCCNZ on a compare of wave scalars, and a V_READFIRSTLANE of
    /// a register that holds one value in every lane, without an exchange between the wave's halves
    /// (<see cref="Ir.Gen5WaveUniformAnalysis"/>, Gen5MslTranslator.WaveUniform.cs). SHARPEMU_MSL_WAVE_UNIFORM=0 exchanges
    /// them as if the lanes could differ.</summary>
    public bool WaveUniformValues { get; init; } = true;

    /// <summary>DS_WRITE_B8/B16 and DS_READ_U8/I8/U16/I16 on a group's LDS as byte and short accesses. Before, a store
    /// merged its bits into the dword with a compare-exchange loop, which lanes storing the two halves of one dword
    /// retry, and a short load read two dwords. SHARPEMU_MSL_SUBWORD_LDS=0 emits those.</summary>
    public bool NativeSubwordLds { get; init; } = true;

    /// <summary>Lane-local ALU writes that no masked-off lane reads back run without their
    /// EXEC guard, outside EXEC runs (<see cref="Ir.Gen5LaneObservationAnalysis"/>), in compute,
    /// pixel, vertex and single-wave mesh programs. SHARPEMU_MSL_UNOBSERVED_LANES=0 guards them
    /// again.</summary>
    public bool LaneExactUnobservedWrites { get; init; } = true;

    /// <summary>The lane-exact unobserved writes follow EXEC nested below a narrowed EXEC: a save of
    /// EXEC into an SGPR pair (S_MOV, S_AND, S_ANDN2, S_CSELECT of EXEC) ends what the restore from that
    /// pair tagged, as S_AND_SAVEEXEC already did, and an image instruction without implicit derivatives
    /// reads its address registers in its own lane only (Gen5LaneObservationAnalysis.NestedMasks).
    /// SHARPEMU_MSL_UNOBSERVED_NESTED=0 keeps the previous analysis.</summary>
    public bool NestedMaskUnobservedWrites { get; init; } = true;

    /// <summary>The lane-exact unobserved writes use exact register sets for image, buffer and DPP instructions,
    /// know which saved masks EXEC covers and follow a mask through mask operations, and the results of loads,
    /// samples and DPP operations drop their guard as well, not only those of lane-local ALU writes
    /// (Gen5LaneObservationAnalysis exactLanes). SHARPEMU_MSL_UNOBSERVED_EXACT=0 keeps the previous analysis.</summary>
    public bool ExactLaneUnobservedWrites { get; init; } = true;

    /// <summary>The exact unobserved-write analysis keeps track of the lanes a restore of EXEC wakes where it lost them
    /// before, so large shaders drop the guards smaller ones already did (Gen5LaneObservationAnalysis spilledMasks).
    /// In every wave size: V_MOVRELS_B32 is a read of the registers M0 can reach, or of all of them, instead of a reason
    /// to give up on the program; EXEC made of two saved masks wakes lanes of the first (the end of a waterfall loop);
    /// and a whole-wave section passes on what a saved mask bounds, with the value a reduction takes from the lanes that
    /// were on. In a 32-lane guest wave: a saved EXEC is followed through the VGPR lane it is parked in, a mask is one
    /// SGPR, so a compare into VCC_LO leaves the EXEC saved in VCC_HI alone, and V_READFIRSTLANE_B32 reads a running lane
    /// where EXEC is known not to be zero (Gen5ExecNonZeroAnalysis).
    /// SHARPEMU_MSL_UNOBSERVED_SPILLED=0 keeps the previous analysis.</summary>
    public bool SpilledMaskUnobservedWrites { get; init; } = true;

    /// <summary>An LDS access whose address the program itself keeps inside the group's allocation (masks, shifts, bit
    /// fields, the thread's place in its group, a dominating comparison: <see cref="Ir.Gen5UnsignedRangeAnalysis"/>) is
    /// emitted without its range test, and without wrapping the index where only running lanes reach it. Every other
    /// access keeps the test. SHARPEMU_MSL_LDS_RANGE_PROOF=0 tests them all.</summary>
    public bool LdsRangeProof { get; init; } = true;

    /// <summary><see cref="BoundedRelativeMoves"/> also bounds an index that vector code selects among constants: the
    /// lowest set bit of a mask built with V_CNDMASK_B32 and V_OR_B32, scaled with V_LSHL_ADD_U32, which is how
    /// compilers pick a shadow cascade (Gen5MoveRelativeOffsets selects). The move then chooses among the few registers
    /// of those records; unbounded it is a switch over every register the program names, which keeps all of them alive up
    /// to it. SHARPEMU_MSL_MOVREL_SELECTS=0 leaves such a move unbounded.</summary>
    public bool SelectedRelativeMoves { get; init; } = true;

    /// <summary>A waterfall loop, which goes round once for each descriptor or register index the lanes hold, runs once with
    /// each lane's own (<see cref="Ir.Gen5OnePassWaterfallAnalysis"/>, Gen5MslTranslator.OnePassWaterfalls.cs).
    /// SHARPEMU_MSL_ONE_PASS_WATERFALLS=0 keeps the loops.</summary>
    public bool OnePassWaterfalls { get; init; } = true;

    /// <summary>The unobserved-write elision for every stage but multi-wave mesh shaders.
    /// The analysis follows lanes, not simdgroups: a value an inactive lane never reads
    /// back after EXEC widens is dead in that lane whether the guest wave is one Apple
    /// simdgroup or two.</summary>
    public bool UnobservedAluAllStages { get; init; }

    /// <summary>Experimental separation of fused geometry input and output capacities,
    /// with complete wave64 execution. SHARPEMU_MSL_GEOMETRY_CAPACITY=1.</summary>
    public bool GeometryOutputCapacity { get; init; }

    /// <summary>Single-run loads for statically known packed formats.
    /// SHARPEMU_MSL_PACKED_FORMAT_LOADS=0 restores component loads; partial trailing elements retain the decoder.</summary>
    public bool PackedFormatLoads { get; init; } = true;

    /// <summary>A BUFFER_LOAD_FORMAT_* whose word 3 is known at translate time bounds each selected component
    /// at its own 32-bit address (elementAddress + offset, wrapping at 2^32) when the selected run does not
    /// fit as a whole, as the hardware and upstream's SPIR-V do (7cf0ac568): a component past the top of the
    /// byte space reads the binding's first bytes. The run that fits stays one compare.
    /// SHARPEMU_METAL_FORMAT_LOAD_COMPONENT_BOUNDS=0 bounds the whole run again.</summary>
    public bool FormatLoadComponentBounds { get; init; } = true;

    /// <summary>A program with at least this many BUFFER_LOAD_FORMAT_* decodes the formats only known on the device
    /// through one helper (format_load_prelude.msl) instead of inline at every load, which Metal compiles in seconds
    /// instead of minutes for a program with hundreds. The whole-dword fast path stays inline. Below it the program is
    /// emitted as before. SHARPEMU_MSL_DECODED_FORMAT_LOADS=N sets it; 0 never calls the helper.</summary>
    public int DecodedFormatLoadThreshold { get; init; } = 16;

    /// <summary>Decode a BUFFER_LOAD_FORMAT_* whose format is only known on the device through
    /// sharpemu_format_fetch (format_fetch_prelude.msl) at any count: one element load, and only the
    /// components the destinations select converted, with the general decoder's results. Covers the
    /// bound, non-GLC path; the whole-dword fast path stays inline. SHARPEMU_MSL_FORMAT_FETCH=0 keeps
    /// the inline decoder and the DecodedFormatLoadThreshold helper.</summary>
    public bool FormatFetch { get; init; } = true;

    /// <summary>The same for a BUFFER_LOAD_FORMAT_* or TBUFFER_LOAD_FORMAT_* through a V# the program loads itself,
    /// which has no host binding: sharpemu_device_format_fetch (device_format_fetch_prelude.msl) places, checks and
    /// looks up the element once instead of once per component, and converts only the selected ones. Not a GLC or a
    /// split (GCN) access.
    /// SHARPEMU_MSL_DEVICE_FORMAT_FETCH=0 emits every component at the load, as before.</summary>
    public bool DeviceFormatFetch { get; init; } = true;

    /// <summary>Make each run-time buffer word of a portable program a function constant
    /// (PortableBufferWord.ConstantsEnabled); null follows that process-wide switch. Set by tests.</summary>
    public bool? BufferWordConstants { get; init; }

    /// <summary>A program with more guest instructions than this reads its buffer words at run time only and declares
    /// no function constants (<see cref="BufferWordConstants"/>), so it has one pipeline and no variants.
    /// Undefined constants cost large compute programs a seventh of their compile, and each variant the whole compile again,
    /// for up to 9 % fewer instructions once built.
    /// SHARPEMU_MSL_BUFFER_WORD_CONSTANT_LIMIT=N sets it; 0 is no limit.</summary>
    public int BufferWordConstantInstructionLimit { get; init; } = Gen5MslTranslator.BufferWordConstantInstructionLimit;

    /// <summary>A program with more BUFFER_LOAD_FORMAT_* than this keeps the run-time decode alone at
    /// every site whose word 3 is a function constant (<see cref="BufferWordConstants"/>): each such site
    /// otherwise carries the constant form as well, and a library with hundreds builds slower.</summary>
    public int FormatFetchConstantSiteLimit { get; init; } = Gen5MslTranslator.FormatFetchConstantSiteLimit;

    /// <summary>Experimental guarded forwarding of the last 128-bit LDS write in a
    /// single-wave mesh subgroup. SHARPEMU_MSL_MESH_LDS_FORWARDING=1.</summary>
    public bool MeshLdsForwarding { get; init; }

    /// <summary>Constant-address-space bindings for scalar-only buffers
    /// in mesh shaders without device-memory writes. SHARPEMU_MSL_SCALAR_CONSTANT_BUFFERS=0 disables this.</summary>
    public bool ScalarConstantBuffers { get; init; } = true;

    /// <summary><see cref="ScalarConstantBuffers"/> in vertex and pixel shaders too: Black Myth: Wukong +3%,
    /// Ghost of Tsushima and Grand Theft Auto V unchanged. SHARPEMU_MSL_SCALAR_CONSTANT_STAGES=mesh keeps them
    /// to mesh shaders; =graphics keeps them out of compute shaders (<see cref="ScalarConstantBuffersAllStages"/>).</summary>
    public bool ScalarConstantBuffersGraphicsStages { get; init; } = true;

    /// <summary><see cref="ScalarConstantBuffers"/> in compute shaders too, every wave of a dispatch then reads a
    /// wave-uniform dword through Apple's uniform path instead of a load per lane: Silent Hill's heaviest
    /// compute dispatch 5.3-6.6 -> 2.9-3.8 ms. A compute shader that writes a buffer, global or flat address
    /// is refused, unlike a graphics one (only image stores are let through).
    /// SHARPEMU_MSL_SCALAR_CONSTANT_STAGES=graphics or =mesh turns it off.</summary>
    public bool ScalarConstantBuffersAllStages { get; init; } = true;

    /// <summary><see cref="ScalarConstantBuffers"/> in a shader that writes other device resources: the binding
    /// itself is still read only by scalar loads without GLC/DLC, which do not see the shader's own vector
    /// stores on the guest either (the scalar cache is not coherent with them).
    /// SHARPEMU_MSL_SCALAR_CONSTANT_BESIDE_WRITES=0 refuses such shaders.</summary>
    public bool ScalarConstantBuffersBesideWrites { get; init; } = true;

    /// <summary>Read a raw buffer dword (sharpemu_load_dword and the runs sharpemu_load_dwords makes)
    /// at an index clamped into the binding and select zero for one past the end, instead of
    /// branching around the load. Every dword is what the checked form reads; only the branch
    /// per load is gone, which lets the compiler issue a shader's constant-buffer loads together
    /// (about a quarter of the time of the branching form on uniform four-dword loads in a
    /// device micro-benchmark). SHARPEMU_MSL_BRANCHLESS_LOADS=0 keeps the branch.</summary>
    public bool BranchlessDwordLoads { get; init; } = true;

    /// <summary>Experimental compact threadgroup bank for frequently addressed LDS
    /// regions, retaining device storage for other addresses. SHARPEMU_MSL_MESH_HOT_LDS=1.</summary>
    public bool MeshHotLds { get; init; }

    /// <summary>Bridge the guest wave64s of a compute threadgroup of several whole waves, each
    /// across its two simdgroups, instead of running each 32-wide simdgroup as a wave
    /// (Gen5MslTranslator's IsBridgedComputeWaves). SHARPEMU_BRIDGE_COMPUTE_WAVES=0 runs every
    /// multi-wave compute group as simdgroup waves.</summary>
    public bool BridgeComputeWaves { get; init; } = true;

    /// <summary>With <see cref="BridgeComputeWaves"/>, a multi-wave group whose LDS takes the whole threadgroup memory
    /// is bridged anyway, its waves' slots and pair counters in the top dwords of the LDS allocation (as a one-wave
    /// group's slots are). Kept as simdgroup waves instead, its halves cannot combine: one title's list builder
    /// 0x9EDE70E7901E2979 (128 threads, 32 KB LDS) read its total from lane 31 instead of 63, and the passes walking
    /// its lists ran to the step cap. SHARPEMU_MSL_ALIAS_BRIDGE_LDS=0 keeps such groups as simdgroup waves.</summary>
    public bool AliasComputeBridgeIntoLds { get; init; } = true;

    /// <summary>With <see cref="AliasComputeBridgeIntoLds"/>, the bridge of such a group lives in a slot of a device pool
    /// (the pair_locks table) instead of the top dwords of its LDS: the guest owns all 32 KB, and a wave that stores
    /// there while other waves still exchange overwrote their slots and pair counters. One title's 0xE23B9FE882B3462A
    /// (1024 threads, 32 KB) stores 32 bytes per thread after a loop whose exit is a bridged ballot; its last wave's
    /// stores landed on every wave's pair counter, and the waves still looping ran 20 s until the step cap, the GPU
    /// watchdog killed the command buffers and macOS stopped taking the process's work. SHARPEMU_MSL_DEVICE_BRIDGE=0
    /// aliases the LDS again.</summary>
    public bool DeviceComputeBridge { get; init; } = true;

    /// <summary>A returning DS_ADD/DS_SUB on shared LDS gives each lane what lane order on the hardware gives it (the
    /// word plus the operands of the lanes below it on the same word), which a program may rank by: one title's radix-sort
    /// scatter 0xE1AA279EB25996FA did, and Metal's own order within a simdgroup made the sort unstable.
    /// SHARPEMU_MSL_LDS_ATOMIC_ORDER=0 issues the plain atomic per lane.</summary>
    public bool LaneOrderedLdsAtomics { get; init; } = true;

    /// <summary>With <see cref="BridgeComputeWaves"/>, bridge every such group (GTA V's BVH-build
    /// radix sort needs its whole waves for row shifts, an EXEC of lanes 32..63 and LDS totals)
    /// rather than only a program that reads a lane 32..63 by number (Ghost of Tsushima's light
    /// culler). SHARPEMU_MSL_MULTIWAVE64=0 bridges only those programs.</summary>
    public bool MultiWaveCompute64 { get; init; } = true;

    /// <summary>With <see cref="MultiWaveCompute64"/>, bridge only a program whose results could tell
    /// its waves were run as wave32 halves (Gen5MslTranslator.WholeWaves.cs).
    /// SHARPEMU_MSL_MULTIWAVE64_BY_NEED=0 bridges every such group.</summary>
    public bool MultiWaveComputeByNeed { get; init; } = true;

    /// <summary>A lane mask written to an SGPR pair by a wave64 program clears the high register of the pair where the
    /// wave has only 32 lanes on the host, as a write to VCC or EXEC does, and EXEC_HI stays clear in a compute wave run
    /// as 32-wide halves (Gen5MslTranslator's MaskIsOneRegister and RunsAsHalfWaves).
    /// SHARPEMU_MSL_MASK_PAIRS=0 leaves the high register as it was.</summary>
    public bool LaneMaskPairs { get; init; } = true;

    /// <summary>With <see cref="BridgeComputeWaves"/>, bridge also a multi-wave group a dispatch by thread count can end
    /// inside, its launched waves running whole (Gen5MslTranslator's BridgesPartialGroup).
    /// SHARPEMU_MSL_BRIDGE_PARTIAL_GROUPS=0 keeps such groups as simdgroup waves.</summary>
    public bool BridgePartialComputeGroups { get; init; } = true;

    /// <summary>IMAGE_BVH_INTERSECT_RAY's box nodes on the float unit, with planes rounded to nearest where their error
    /// cannot change the result and corrected to the hardware's rounding toward zero elsewhere, for every ray but axis-parallel ones and those that start on a coordinate plane
    /// (sharpemu_bvh_float_ray in Templates/bvh_prelude.msl). The same result as the integer planes.
    /// SHARPEMU_MSL_BVH_FLOAT_BOXES=0 computes every plane with integers.</summary>
    public bool FloatBvhBoxes { get; init; } = true;

    /// <summary>The ray intersection instructions through one node lookup and one box test without out-of-line
    /// functions and arrays (Templates/bvh_node_prelude.msl): the stack those need slows every trip of a traversal,
    /// also where they never run. The same result bit for bit. SHARPEMU_MSL_BVH_NODE_TEST=0 keeps the test of bvh_prelude.msl,
    /// as does SHARPEMU_MSL_BVH_FLOAT_BOXES=0.</summary>
    public bool InlineBvhNodeTest { get; init; } = true;

    /// <summary>In a bridged multi-wave compute group, meet at a threadgroup barrier for the
    /// exchanges of blocks every wave runs alike, instead of at the wave's pair barrier
    /// (Gen5MslTranslator.GroupWaves.cs). SHARPEMU_MSL_GROUP_BARRIERS=0 keeps the pair barriers.</summary>
    public bool GroupUniformBarriers { get; init; } = true;

    /// <summary>In a bridged multi-wave compute group, run a lane-local loop that branches only
    /// on EXEC in each half on its own, without exchanging EXEC per trip
    /// (Gen5MslTranslator.GroupWaves.cs). SHARPEMU_MSL_HALF_LOOPS=0 exchanges per trip.</summary>
    public bool HalfLocalWaveLoops { get; init; } = true;

    /// <summary>Limit how many threadgroups of a compute program share a GPU core when they wait for each other: one of a
    /// program that polls what another group writes, four of one that takes pair locks (Gen5MslTranslator.GroupWaits.cs).
    /// SHARPEMU_MSL_GROUP_WAITS=0 lets the GPU pack them.</summary>
    public bool LimitWaitingGroups { get; init; } = true;

    /// <summary>An image access over many indirect candidates of one class and form reads its
    /// texture by a runtime element of the class array instead of one case per candidate
    /// (Gen5MslTranslator.Resources.cs, TryGroupImageCandidates). SHARPEMU_MSL_INDEXED_CANDIDATES=0
    /// keeps the cases.</summary>
    public bool IndexedImageCandidates { get; init; } = true;

    /// <summary>The copies of one callee that a program linked per record holds at a call site share one body, entered
    /// from each record's entry with the record's slot (Gen5MslTranslator.SharedCalls.cs), instead of one inlined copy
    /// per record. SHARPEMU_METAL_SHARED_CALL_BODIES=0 inlines every copy.</summary>
    public bool SharedCallBodies { get; init; } = true;

    /// <summary>The stand-in for S_MEMTIME / S_MEMREALTIME (MSL has no shader clock) moves 2^32 + 1 ahead per read
    /// instead of 1, as upstream's SPIR-V fallback moves 2^32 (Gen5SpirvTranslator.ReadShaderClock): a guest wait on
    /// the 64-bit difference of two reads for fewer than 2^32 ticks then ends at its next read, where a step of 1
    /// spun the loop once per tick; a wait on the low dword alone still sees it move by 1 per read.
    /// SHARPEMU_METAL_SHADER_CLOCK_STEP=0 steps by 1 again.</summary>
    public bool ShaderClockWideStep { get; init; } = true;

    /// <summary>Each structured loop charges the step cap against a counter of its own, set to zero each time the
    /// loop is entered, as upstream's SPIR-V does (378277e5d8): the budget neither carries from one loop to the next
    /// nor lets an inner loop reset its parent's count, so nested and consecutive loops that together run more than
    /// the cap complete. The PC dispatcher keeps its one counter. SHARPEMU_SHADER_MAX_STEPS_PER_LOOP=0 charges every
    /// structured loop of an invocation against one shared counter again.</summary>
    public bool PerLoopStepCounters { get; init; } = true;

    /// <summary>An access through a guest pointer translates the address with two loads from a flat table the host puts
    /// in front of the sorted ranges (<see cref="Resources.DeviceAddressFlatLayout"/>, address_flat_prelude.msl), instead of a
    /// remembered range, a granule index and a binary search at every access: one program of 4,563 guest instructions had
    /// 72,550 native ones, 34,000 this way. Words, dropped stores and what is reported are the same.
    /// SHARPEMU_MSL_FLAT_ADDRESSES=0 searches again; the host reads the same variable and leaves the flat table out.</summary>
    public bool FlatDeviceAddresses { get; init; } = true;

    /// <summary>The device-address lookup of a pixel program has no atomics, and where the pass shades once per pixel over more
    /// depth samples (PixelPerPixelSampleInputs) no function of it is called: either makes Metal shade every sample, twice the
    /// work or more in a two-sample pass. It reports by one byte a page and granule. Needs <see cref="FlatDeviceAddresses"/>.
    /// SHARPEMU_MSL_PER_PIXEL_WALKS=0 has the lookup of the other stages again.</summary>
    public bool PerPixelDeviceWalks { get; init; } = true;

    /// <summary>The dwords of a BUFFER_LOAD_DWORDXn or an S_BUFFER_LOAD_DWORDXn through a V# the program loads itself share one range
    /// test, one placement and one look into the flat table, four at a time (Gen5MslTranslator.SharedLoads.cs), instead of one each.
    /// Words and reports are the same. Needs <see cref="FlatDeviceAddresses"/>. SHARPEMU_MSL_SHARED_LOAD_TESTS=0 emits each dword on its own.</summary>
    public bool SharedLoadTests { get; init; } = true;

    /// <summary>The per-dword path of a multi-dword device-address access whose span did not resolve whole (it
    /// crosses a 16 KB page or is unmapped; <see cref="DeviceAddressSpans"/>) calls out-of-line copies of the dword load
    /// and store (sharpemu_load_device_dword_fallback, Gen5MslTranslator.Resources.cs) instead of inlining the page-table
    /// walk once per dword: a 16-byte load inlined it four times beside its span. The span's own resolve stays inline,
    /// so the common path is unchanged; words, fault feedback and the range cache are the same functions'.
    /// SHARPEMU_MSL_DEVICE_FALLBACK_CALLS=0 inlines every dword's walk again.</summary>
    public bool DeviceFallbackCalls { get; init; } = true;

    /// <summary>A pixel program reads the bindless heap without atomics and, where the pass shades once per pixel over more
    /// depth samples, without the functions of <see cref="HeapHelperThreshold"/>, for the reason given at
    /// <see cref="PerPixelDeviceWalks"/>: the program of Ghost of Tsushima's near ground took 4.9 ms of a two-sample pass and
    /// 2.2 of a one-sample one. It marks an element by a byte of its own (Gen5MslArgumentLayout.HeapPixelMarkWordBase), so no lane
    /// loses another's mark, and asks for more records by a plain store. SHARPEMU_MSL_PER_PIXEL_HEAP=0 has the atomics
    /// again.</summary>
    public bool PerPixelHeapReads { get; init; } = true;

    /// <summary>A program that reads through one scalar base address many times (GLOBAL_LOAD_DWORDxN with SADDR), and
    /// loads that base from memory or gets it as user data, walks the page table once, where the base is written, and
    /// indexes the host range behind it at each load after one compare (Gen5MslTranslator.AddressRegions.cs). A load
    /// outside the range takes the walk in an out-of-line call; words and faults are the same. A range that reports its
    /// lookups may report more of them.
    /// SHARPEMU_MSL_ADDRESS_REGIONS=0 walks the table for every load again.</summary>
    public bool AddressRegions { get; init; } = true;

    /// <summary>Which programs are written with labelled breaks (MslLabelledControlFlow.cs), a form every control flow
    /// graph has. By default those the structured attempts give up on, which the PC dispatcher ran before: Metal hoists
    /// whatever does not change out of a loop, at a cost that grows with the program for each such value, and the
    /// dispatcher is one loop around the whole program: one of 4.3 MB took 16 s to compile, and 3 s in this form.
    /// SHARPEMU_MSL_LABELLED_FLOW=0 leaves them to the dispatcher again; =always writes every program this way.</summary>
    public Gen5MslLabelledFlow LabelledFlow { get; init; } = Gen5MslLabelledFlow.AsLastResort;

    /// <summary>A program with at least this many bindless heap accesses calls functions for the record lookup, the
    /// element's mark and a load's three numeric classes (Gen5MslTranslator.HeapHelpers.cs) instead of repeating that code
    /// at every access, which Metal compiles in a fraction of the time. Below it the program is emitted as before.
    /// SHARPEMU_MSL_HEAP_HELPERS=N sets it; 0 never calls them.</summary>
    public int HeapHelperThreshold { get; init; } = 32;

    /// <summary>A pixel program that never needs another lane of its wave, by a proof over its data flow
    /// (<see cref="Ir.Gen5SingleLaneAnalysis"/>), keeps the fragment's own bit in its mask registers instead of a ballot of the
    /// SIMD-group, and each fragment takes its branches alone (Gen5MslTranslator.SingleLane.cs). The picture is the same.
    /// SHARPEMU_MSL_PIXEL_SINGLE_LANE=0 keeps the ballots in every program.</summary>
    public bool SinglePixelLanes { get; init; } = true;

    /// <summary>A pixel program that does need another lane still keeps the fragment's own bit in its mask registers when the
    /// same analysis shows that nothing reads them as numbers. The lanes stay real for the instructions that read one, and a
    /// branch with such an instruction behind it is taken by the whole wave, by simd_any of the bit.
    /// SHARPEMU_MSL_PIXEL_LANE_BITS=0 keeps the ballots in these programs.</summary>
    public bool PixelLaneBits { get; init; } = true;

    /// <summary>A wave32 compute program keeps each lane's own bit in its mask registers where the same analysis can follow
    /// them, and its lanes take a branch over a body that needs no other lane on their own. The wave is asked, by a ballot or
    /// simd_any, only where an instruction reads a mask as a number or another lane (Gen5MslTranslator.ComputeLaneBits.cs).
    /// SHARPEMU_MSL_COMPUTE_LANE_BITS=0 keeps the ballots in every compute program.</summary>
    public bool ComputeLaneBits { get; init; } = true;

    /// <summary>A body each half of a wave64 compute wave may skip alone is skipped by each lane on its own, if nothing in it
    /// asks for a lane that is off (Gen5MslTranslator.LaneSkips.cs). SHARPEMU_MSL_LANE_SKIPS=0 leaves it to the half.</summary>
    public bool LaneSkips { get; init; } = true;

    /// <summary>For both of these, scalars a pixel program parks in the lanes of a VGPR, saved masks among them, are followed
    /// there and back as the copies they are (Gen5SingleLaneAnalysis.Spills.cs) instead of counting as a use of another lane.
    /// SHARPEMU_MSL_PIXEL_LANE_SPILLS=0 keeps the ballots in every program that parks one.</summary>
    public bool PixelLaneSpills { get; init; } = true;

    /// <summary>For both of these, a mask read as a number is no reason to keep the ballots when nothing asks for what is made
    /// of it. SHARPEMU_MSL_PIXEL_UNREAD_MASKS=0 judges every read.</summary>
    public bool PixelUnreadMasks { get; init; } = true;

    /// <summary>With <see cref="PixelLaneBits"/>, a scalar instruction that reads a mask as a number gets a ballot of its own, and
    /// the rest of the program keeps the lane's bits. SHARPEMU_MSL_PIXEL_MASK_NUMBERS=0 keeps the ballots in these
    /// programs.</summary>
    public bool PixelMaskNumbers { get; init; } = true;

    public static Gen5MslCodegenOptions FromEnvironment { get; } = new(
        StructuredControlFlow: Environment.GetEnvironmentVariable("SHARPEMU_MSL_STRUCTURED") != "0",
        RegisterAllocation: Environment.GetEnvironmentVariable("SHARPEMU_MSL_REGALLOC") != "0",
        ForceRegisterInitialization: Environment.GetEnvironmentVariable("SHARPEMU_MSL_REGINIT") == "1",
        ExecGuardElision: Environment.GetEnvironmentVariable("SHARPEMU_MSL_EXECGUARD") != "0",
        BoundedRelativeMoves: Environment.GetEnvironmentVariable("SHARPEMU_MSL_MOVREL") != "0",
        RawDwordAccess: Environment.GetEnvironmentVariable("SHARPEMU_MSL_DWORDACCESS") != "0",
        UniformTablesInConstantSpace:
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_CONSTANTTABLES") != "0",
        DispatchThreadgroupMemory: Environment.GetEnvironmentVariable("SHARPEMU_MSL_LDSSIZE") != "0",
        DeadMaskBallotElision:
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_MASKBALLOT") != "0",
        ElideByteBias: Environment.GetEnvironmentVariable("SHARPEMU_MSL_BYTEBIAS") != "1",
        MipStatisticsFunctionConstant: Environment.GetEnvironmentVariable("SHARPEMU_LOD_STATS") != "always",
        GraphicsLoopStepCap: Environment.GetEnvironmentVariable("SHARPEMU_SHADER_MAX_STEPS_GRAPHICS") == "1",
        LaneSpillCopies: Environment.GetEnvironmentVariable("SHARPEMU_MSL_SPILLCOPY") != "0",
        PersistentWaitFences: Environment.GetEnvironmentVariable("SHARPEMU_MSL_PERSISTENT_FENCES") != "0",
        PersistentRecordLocks: Environment.GetEnvironmentVariable("SHARPEMU_MSL_PERSISTENT_RECORDS") != "0",
        DeviceAddressSpans: Environment.GetEnvironmentVariable("SHARPEMU_MSL_DEVICESPAN") != "0",
        EarlyFragmentTests: Environment.GetEnvironmentVariable("SHARPEMU_MSL_EARLYZ") != "0",
        VectorDwordLoads: Environment.GetEnvironmentVariable("SHARPEMU_MSL_VECLOAD") != "0",
        ThreadgroupSizeHint: Environment.GetEnvironmentVariable("SHARPEMU_MSL_TGHINT") != "0",
        NativeFloatMinMax: Environment.GetEnvironmentVariable("SHARPEMU_MSL_FMINMAX") != "0",
        ConstantTableSlots: Environment.GetEnvironmentVariable("SHARPEMU_MSL_TABLEPAD") != "0",
        FastReciprocals: Environment.GetEnvironmentVariable("SHARPEMU_MSL_FASTRCP") != "0",
        ContractPixelCompute: Environment.GetEnvironmentVariable("SHARPEMU_MSL_CONTRACT") == "1",
        RuntimeDwordFormatLoads: Environment.GetEnvironmentVariable("SHARPEMU_MSL_RUNTIME_DWORD_FORMAT") != "0",
        FusedLaneReads: Environment.GetEnvironmentVariable("SHARPEMU_MSL_READLANE_FUSE") != "0",
        FuseLegacyMultiplyAdd: Environment.GetEnvironmentVariable("SHARPEMU_MSL_FUSE_MAD") != "0")
    {
        UnobservedAluWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_ALU") is "1" or "all",
        UnobservedAluAllStages = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_ALU") == "all",
        ExecRuns = Environment.GetEnvironmentVariable("SHARPEMU_MSL_EXEC_RUNS") != "0",
        ExecLaneSpills = Environment.GetEnvironmentVariable("SHARPEMU_MSL_EXEC_LANE_SPILLS") != "0",
        ExecWholeWave = Environment.GetEnvironmentVariable("SHARPEMU_MSL_EXEC_WWM") != "0",
        BranchlessValues = Environment.GetEnvironmentVariable("SHARPEMU_MSL_BRANCHLESS_VALUES") != "0",
        BufferWordConstantInstructionLimit = int.TryParse(
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_BUFFER_WORD_CONSTANT_LIMIT"), out var constantLimit)
                ? Math.Max(constantLimit, 0) : Gen5MslTranslator.BufferWordConstantInstructionLimit,
        CheapFloatWrappers = Environment.GetEnvironmentVariable("SHARPEMU_MSL_CHEAP_FLOAT_WRAPPERS") != "0",
        RunningLaneSwizzles = Environment.GetEnvironmentVariable("SHARPEMU_MSL_RUNNING_LANE_SWIZZLES") != "0",
        HalfTurnTrig = Environment.GetEnvironmentVariable("SHARPEMU_MSL_HALF_TURN_TRIG") != "0",
        RotatedRunTests = Environment.GetEnvironmentVariable("SHARPEMU_MSL_ROTATED_RUN_TESTS") != "0",
        LeanComputeEntry = Environment.GetEnvironmentVariable("SHARPEMU_MSL_LEAN_ENTRY") != "0",
        NativeFloatEdges = Environment.GetEnvironmentVariable("SHARPEMU_MSL_NATIVE_FLOAT_EDGES") != "0",
        PackHalfStep = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PACK_HALF_STEP") != "0",
        StateWordConstants = Environment.GetEnvironmentVariable("SHARPEMU_MSL_STATE_WORD_CONSTANTS") != "0",
        UnsignedTexelGuards = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNSIGNED_TEXEL_GUARDS") != "0",
        NarrowPartialWaves = Environment.GetEnvironmentVariable("SHARPEMU_MSL_NARROW_PARTIAL_WAVES") != "0",
        QuadWaves = Environment.GetEnvironmentVariable("SHARPEMU_MSL_QUAD_WAVES") != "0",
        HalfLocalExecBranches = Environment.GetEnvironmentVariable("SHARPEMU_MSL_HALF_BRANCHES") != "0",
        WaveScanReductions = Environment.GetEnvironmentVariable("SHARPEMU_MSL_WAVE_SCANS") != "0",
        WaveUniformValues = Environment.GetEnvironmentVariable("SHARPEMU_MSL_WAVE_UNIFORM") != "0",
        LdsRangeProof = Environment.GetEnvironmentVariable("SHARPEMU_MSL_LDS_RANGE_PROOF") != "0",
        NativeSubwordLds = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SUBWORD_LDS") != "0",
        HalfLocalGroupBranches = Environment.GetEnvironmentVariable("SHARPEMU_MSL_GROUP_HALF_BRANCHES") != "0",
        LaneExactUnobservedWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_LANES") != "0",
        NestedMaskUnobservedWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_NESTED") != "0",
        ExactLaneUnobservedWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_EXACT") != "0",
        OnePassWaterfalls = Environment.GetEnvironmentVariable("SHARPEMU_MSL_ONE_PASS_WATERFALLS") != "0",
        SelectedRelativeMoves = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MOVREL_SELECTS") != "0",
        SpilledMaskUnobservedWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_UNOBSERVED_SPILLED") != "0",
        GeometryOutputCapacity = Environment.GetEnvironmentVariable("SHARPEMU_MSL_GEOMETRY_CAPACITY") == "1",
        PackedFormatLoads = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PACKED_FORMAT_LOADS") != "0",
        FormatLoadComponentBounds = Environment.GetEnvironmentVariable("SHARPEMU_METAL_FORMAT_LOAD_COMPONENT_BOUNDS") != "0",
        FormatFetch = Environment.GetEnvironmentVariable("SHARPEMU_MSL_FORMAT_FETCH") != "0",
        DeviceFormatFetch = Environment.GetEnvironmentVariable("SHARPEMU_MSL_DEVICE_FORMAT_FETCH") != "0",
        DecodedFormatLoadThreshold = int.TryParse(
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_DECODED_FORMAT_LOADS"), out var decodedLoads)
                ? Math.Max(decodedLoads, 0) : 16,
        MeshLdsForwarding = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MESH_LDS_FORWARDING") == "1",
        ScalarConstantBuffers = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SCALAR_CONSTANT_BUFFERS") != "0",
        ScalarConstantBuffersGraphicsStages = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SCALAR_CONSTANT_STAGES") != "mesh",
        ScalarConstantBuffersAllStages = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SCALAR_CONSTANT_STAGES") is not ("mesh" or "graphics"),
        ScalarConstantBuffersBesideWrites = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SCALAR_CONSTANT_BESIDE_WRITES") != "0",
        MeshHotLds = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MESH_HOT_LDS") == "1",
        BranchlessDwordLoads = Environment.GetEnvironmentVariable("SHARPEMU_MSL_BRANCHLESS_LOADS") != "0",
        StaticScratchSlots = Environment.GetEnvironmentVariable("SHARPEMU_MSL_STATIC_SCRATCH") != "0",
        MeshExitJoin = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MESH_EXIT_JOIN") == "1",
        DeviceFallbackCalls = Environment.GetEnvironmentVariable("SHARPEMU_MSL_DEVICE_FALLBACK_CALLS") != "0",
        FlatDeviceAddresses = Environment.GetEnvironmentVariable("SHARPEMU_MSL_FLAT_ADDRESSES") != "0",
        PerPixelDeviceWalks = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PER_PIXEL_WALKS") != "0",
        PerPixelHeapReads = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PER_PIXEL_HEAP") != "0",
        SharedLoadTests = Environment.GetEnvironmentVariable("SHARPEMU_MSL_SHARED_LOAD_TESTS") != "0",
        AddressRegions = Environment.GetEnvironmentVariable("SHARPEMU_MSL_ADDRESS_REGIONS") != "0",
        BridgeComputeWaves = Environment.GetEnvironmentVariable("SHARPEMU_BRIDGE_COMPUTE_WAVES") != "0",
        AliasComputeBridgeIntoLds = Environment.GetEnvironmentVariable("SHARPEMU_MSL_ALIAS_BRIDGE_LDS") != "0",
        DeviceComputeBridge = Environment.GetEnvironmentVariable("SHARPEMU_MSL_DEVICE_BRIDGE") != "0",
        LaneOrderedLdsAtomics = Environment.GetEnvironmentVariable("SHARPEMU_MSL_LDS_ATOMIC_ORDER") != "0",
        MultiWaveCompute64 = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MULTIWAVE64") != "0",
        MultiWaveComputeByNeed = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MULTIWAVE64_BY_NEED") != "0",
        LaneMaskPairs = Environment.GetEnvironmentVariable("SHARPEMU_MSL_MASK_PAIRS") != "0",
        BridgePartialComputeGroups = Environment.GetEnvironmentVariable("SHARPEMU_MSL_BRIDGE_PARTIAL_GROUPS") != "0",
        FloatBvhBoxes = Environment.GetEnvironmentVariable("SHARPEMU_MSL_BVH_FLOAT_BOXES") != "0",
        InlineBvhNodeTest = Environment.GetEnvironmentVariable("SHARPEMU_MSL_BVH_NODE_TEST") != "0",
        GroupUniformBarriers = Environment.GetEnvironmentVariable("SHARPEMU_MSL_GROUP_BARRIERS") != "0",
        HalfLocalWaveLoops = Environment.GetEnvironmentVariable("SHARPEMU_MSL_HALF_LOOPS") != "0",
        LimitWaitingGroups = Environment.GetEnvironmentVariable("SHARPEMU_MSL_GROUP_WAITS") != "0",
        IndexedImageCandidates = Environment.GetEnvironmentVariable("SHARPEMU_MSL_INDEXED_CANDIDATES") != "0",
        SharedCallBodies = Environment.GetEnvironmentVariable("SHARPEMU_METAL_SHARED_CALL_BODIES") != "0",
        HeapHelperThreshold = int.TryParse(Environment.GetEnvironmentVariable("SHARPEMU_MSL_HEAP_HELPERS"), out var heapHelpers)
            ? Math.Max(heapHelpers, 0) : 32,
        LabelledFlow = Environment.GetEnvironmentVariable("SHARPEMU_MSL_LABELLED_FLOW") switch
        {
            "0" => Gen5MslLabelledFlow.Never,
            "always" => Gen5MslLabelledFlow.Always,
            _ => Gen5MslLabelledFlow.AsLastResort,
        },
        ComputeLaneBits = Environment.GetEnvironmentVariable("SHARPEMU_MSL_COMPUTE_LANE_BITS") != "0",
        LaneSkips = Environment.GetEnvironmentVariable("SHARPEMU_MSL_LANE_SKIPS") != "0",
        PixelLaneBits = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PIXEL_LANE_BITS") != "0",
        PixelLaneSpills = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PIXEL_LANE_SPILLS") != "0",
        PixelMaskNumbers = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PIXEL_MASK_NUMBERS") != "0",
        PixelUnreadMasks = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PIXEL_UNREAD_MASKS") != "0",
        SinglePixelLanes = Environment.GetEnvironmentVariable("SHARPEMU_MSL_PIXEL_SINGLE_LANE") != "0",
        ShaderClockWideStep = Environment.GetEnvironmentVariable("SHARPEMU_METAL_SHADER_CLOCK_STEP") != "0",
        PerLoopStepCounters = Environment.GetEnvironmentVariable("SHARPEMU_SHADER_MAX_STEPS_PER_LOOP") != "0",
        MeshDeviceLdsThresholdBytes = uint.TryParse(
            Environment.GetEnvironmentVariable("SHARPEMU_MSL_MESH_LDS_THRESHOLD"), out var threshold)
                ? Math.Min(threshold, 16384u) : 12288u,
    };
}

/// <summary>When a program is written with labelled breaks (<see cref="Gen5MslCodegenOptions.LabelledFlow"/>).</summary>
public enum Gen5MslLabelledFlow
{
    /// <summary>Never: what the structured attempts cannot express runs in the PC dispatcher.</summary>
    Never,

    /// <summary>When the structured attempts cannot express the program.</summary>
    AsLastResort,

    /// <summary>Always, without trying the structured attempts, to test the form on programs they do express.</summary>
    Always,
}
