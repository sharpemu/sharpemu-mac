// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using System.Runtime.CompilerServices;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.Libs.Agc;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu.GpuCommands.Registers;
using SharpEmu.Libs.Gpu.Rendering;
using SharpEmu.Libs.Tests.Gpu.Scheduling;
using SharpEmu.Tests.Shared;
using Xunit;
using static SharpEmu.Libs.Gpu.GpuCommands.Registers.ShaderRegisterOffset;

namespace SharpEmu.Libs.Tests.Gpu.GpuCommands;

// The command thread uses register snapshots and their parts again only once all the work queued while they could be read
// has run. Sets a live switch, so it runs with the other tests that do.
[Collection(SchedulingStateCollection.Name)]
public sealed class StreamObjectsTests(Xunit.Abstractions.ITestOutputHelper output) : IDisposable
{
    private sealed class Sink : AgcExports.IDeferredWorkSink
    {
        public long Queued, Ran;
        public bool IsProducerThread => true;
        public bool CountsItems => true;
        public long QueuedItems => Queued;
        public long RanItems => Ran;
        public long EnqueueDeferred(AgcExports.DeferredWork work, bool isDraw) => ++Queued;
    }

    private static readonly uint[] Offsets =
    [
        SpiShaderPgmLoPs, SpiShaderUserDataPs0, SpiShaderPgmLoEs, SpiShaderUserDataGs0, SpiShaderUserDataHs0,
        SpiShaderUserDataVs0, SpiShaderUserDataEs0, ComputePgmLo, ComputeUserData0,
    ];

    private readonly int _previous = LiveSwitches.StreamObjectReuse.Value;
    private readonly Sink _sink = new();

    public void Dispose() => LiveSwitches.StreamObjectReuse.SetNow(_previous);

    private static RegisterBanks NewBanks() => new(static message => new InvalidOperationException(message));

    private static void Write(RegisterBanks banks, uint offset, uint value) =>
        RegisterWriteTable.WriteShaderPacket(banks, new PacketContext(PacketHeader.Make(3, PacketOpcode.SetShaderRegister), 0x1000, 0, 100, 100), offset, [value]);

    private static uint[] Contents(RegisterBanks banks)
    {
        var words = new List<uint>();
        void Address(ulong value) { words.Add((uint)value); words.Add((uint)(value >> 32)); }
        void Scalars(UserScalarRegisters scalars) { words.AddRange(scalars.ValueSpan(UserScalarRegisters.Capacity)); words.Add(scalars.Count); }
        Address(banks.Shader.Vertex.ExportAddress);
        Address(banks.Shader.Pixel.Address);
        Address(banks.Shader.Compute.Address);
        Scalars(banks.Shader.Vertex.HullUserScalars);
        Scalars(banks.Shader.Vertex.GeometryUserScalars);
        Scalars(banks.Shader.Vertex.LegacyVertexUserScalars);
        Scalars(banks.Shader.Vertex.ExportUserScalars);
        Scalars(banks.Shader.Pixel.UserScalars);
        Scalars(banks.Shader.Compute.UserScalars);
        return [.. words];
    }

    // Random writes, snapshots queued one or several times, and a worker that is anything from idle to far behind: every
    // snapshot reads as it was taken until its work has run.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void ASnapshotNeverChangesBeforeItsWorkHasRun(int seed)
    {
        LiveSwitches.StreamObjectReuse.SetNow(StreamObjects.VerifyMode);
        var random = new System.Random(seed);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        var queued = new Queue<(RegisterBanks Snapshot, long Serial, uint[] Contents)>();
        var seen = new HashSet<RegisterBanks>(ReferenceEqualityComparer.Instance);
        const int draws = 4000;
        for (var draw = 0; draw < draws; draw++)
        {
            for (var write = random.Next(4); write > 0; write--)
            {
                Write(banks, Offsets[random.Next(Offsets.Length)] + 0u, (uint)random.Next(1, 1 << 20));
            }

            var snapshot = banks.SnapshotFor(objects);
            seen.Add(snapshot);
            Assert.Equal(Contents(banks), Contents(snapshot));
            queued.Enqueue((snapshot, snapshot.SnapshotSerial, Contents(snapshot)));
            _sink.Queued++;
            for (var run = random.Next(3); run > 0 && queued.Count > 0; run--)
            {
                var (done, serial, contents) = queued.Dequeue();
                Assert.Equal(contents, Contents(done));
                done.VerifySnapshot(serial);
                _sink.Ran++;
            }
        }

        Assert.InRange(seen.Count, 1, draws / 4);
    }

    [Fact]
    public void NothingIsUsedAgainWhileItsWorkIsQueued()
    {
        LiveSwitches.StreamObjectReuse.SetNow(1);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        var stages = new HashSet<object>(ReferenceEqualityComparer.Instance);
        for (var draw = 0; draw < 100; draw++)
        {
            Write(banks, SpiShaderUserDataPs0, (uint)draw + 1);
            var snapshot = banks.SnapshotFor(objects);
            _sink.Queued++;
            Assert.True(stages.Add(snapshot));
            Assert.True(stages.Add(snapshot.Shader.Pixel));
            Assert.True(stages.Add(snapshot.Shader.Pixel.UserScalars));
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(0, false)]
    public void ASteadyStreamAllocatesNoSnapshots(int mode, bool none)
    {
        LiveSwitches.StreamObjectReuse.SetNow(mode);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        var value = 1u;
        void Draws()
        {
            for (var draw = 0; draw < 500; draw++)
            {
                foreach (var offset in Offsets)
                {
                    Write(banks, offset, ++value);
                }

                var snapshot = banks.SnapshotFor(objects);
                var job = (objects.Take(objects.Jobs) ?? new ParallelProgramPrefetch.Job()).For(snapshot, 0);
                _sink.Queued++;
                objects.Retire(objects.Jobs, job);
                _sink.Ran = Math.Max(_sink.Queued - 64, 0);
            }
        }

        var bytes = AllocationMeasurement.SteadyState(Draws, Draws);
        output.WriteLine($"mode {mode}: {bytes / 500} B a draw");
        if (none) Assert.Equal(0, bytes);
        else Assert.True(bytes > 500 * 1000, $"{bytes}");
    }

    // A worker that says work has run which has not is what a wrong end of life looks like: the check names it.
    [Fact]
    public void VerifyFailsOnAPartUsedAgainTooEarly()
    {
        LiveSwitches.StreamObjectReuse.SetNow(StreamObjects.VerifyMode);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        Write(banks, SpiShaderUserDataPs0, 1);
        var held = banks.SnapshotFor(objects);
        var serial = held.SnapshotSerial;
        _sink.Ran = long.MaxValue;
        Write(banks, SpiShaderUserDataPs0, 2);
        held.VerifySnapshot(serial);
        banks.SnapshotFor(objects);
        Write(banks, SpiShaderUserDataPs0, 3);
        Assert.Throws<InvalidOperationException>(() => held.VerifySnapshot(serial));
    }

    [Fact]
    public void TheSameObjectWithAnotherSnapshotIsNotTheBanksSeenBefore()
    {
        LiveSwitches.StreamObjectReuse.SetNow(1);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        var first = banks.SnapshotFor(objects);
        var mark = new RegisterBanksMark(first);
        Assert.True(mark.Is(first));
        Assert.True(mark.Is(banks.SnapshotFor(objects)));
        Write(banks, SpiShaderUserDataPs0, 5);
        var second = banks.SnapshotFor(objects);
        Assert.Same(first, second);
        Assert.False(mark.Is(second));
        Assert.True(default(RegisterBanksMark).IsNone);
        Assert.False(default(RegisterBanksMark).Is(null));
    }

    // Whoever took a snapshot that is not queued work may keep it for ever, with every part it shares.
    [Fact]
    public void ASnapshotForOtherWorkEndsTheReuse()
    {
        LiveSwitches.StreamObjectReuse.SetNow(1);
        var objects = new StreamObjects(_sink, null);
        var banks = NewBanks();
        _sink.Ran = long.MaxValue;
        banks.SnapshotFor(objects);
        Write(banks, SpiShaderUserDataPs0, 1);
        var kept = banks.Snapshot();
        var contents = Contents(kept);
        for (var draw = 0u; draw < 20; draw++)
        {
            Write(banks, SpiShaderUserDataPs0, 100 + draw);
            Write(banks, ComputeUserData0, 100 + draw);
            banks.SnapshotFor(objects);
        }

        Assert.Equal(contents, Contents(kept));
    }

    // A field a stage gains must be copied into the object used again, too.
    [Fact]
    public void AStageSharedIntoAnObjectHasEveryFieldOfTheOther()
    {
        Check<VertexStageRegisters>(static (from, to) => from.ShareInto(to));
        Check<PixelStageRegisters>(static (from, to) => from.ShareInto(to));
        Check<ComputeStageRegisters>(static (from, to) => from.ShareInto(to));

        static void Check<T>(Action<T, T> share) where T : class, new()
        {
            var from = Filled<T>();
            var to = new T();
            share(from, to);
            foreach (var field in Fields(typeof(T)))
            {
                Assert.Equal(field.GetValue(from), field.GetValue(to));
            }
        }
    }

    [Fact]
    public void AJobUsedAgainIsANewJob()
    {
        var banks = NewBanks().Snapshot();
        var used = Filled<ParallelProgramPrefetch.Job>().For(banks, 7, true, 3);
        var fresh = new ParallelProgramPrefetch.Job().For(banks, 7, true, 3);
        foreach (var field in Fields(typeof(ParallelProgramPrefetch.Job)))
        {
            Assert.Equal(field.GetValue(fresh), field.GetValue(used));
        }
    }

    private static FieldInfo[] Fields(Type type) => type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);

    // Every field unlike a new object's.
    private static T Filled<T>() where T : class, new()
    {
        var filled = new T();
        foreach (var field in Fields(typeof(T)))
        {
            var type = Nullable.GetUnderlyingType(field.FieldType) ?? field.FieldType;
            if (type == typeof(string))
            {
                field.SetValue(filled, "used");
            }
            else if (!type.IsValueType)
            {
                field.SetValue(filled, type == typeof(object) ? new object() : RuntimeHelpers.GetUninitializedObject(type));
            }
            else
            {
                var value = RuntimeHelpers.GetUninitializedObject(type);
                Fill(value, type);
                field.SetValue(filled, value);
            }
        }

        return filled;

        // The first bytes of the boxed value, in whatever field they are.
        static void Fill(object boxed, Type type)
        {
            if (type.IsPrimitive || type.IsEnum)
            {
                ref var data = ref Unsafe.As<Box>(boxed).First;
                data = 1;
                return;
            }

            foreach (var field in Fields(type))
            {
                if (field.FieldType.IsPrimitive || field.FieldType.IsEnum)
                {
                    var inner = RuntimeHelpers.GetUninitializedObject(field.FieldType);
                    Unsafe.As<Box>(inner).First = 1;
                    field.SetValue(boxed, inner);
                }
            }
        }
    }

    private sealed class Box
    {
        public byte First;
    }
}
