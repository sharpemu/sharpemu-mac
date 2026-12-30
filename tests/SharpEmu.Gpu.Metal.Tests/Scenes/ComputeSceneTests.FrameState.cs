// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

// A frame state saved at a frame boundary and loaded by another host over the same memory (docs/macos/frame-replay.md).
public sealed partial class ComputeSceneTests
{
    private sealed class DccFrames
    {
        private readonly SceneRig _rig;
        private readonly ulong _surface;
        private readonly ulong _keys;
        private readonly ulong _values;
        private readonly ulong _seen;
        private readonly uint[] _compressed;

        public DccFrames(SceneRig rig)
        {
            _rig = rig;
            _surface = rig.Memory.Allocate(0x10000, 0x10000);
            rig.Memory.Write<uint>(_surface, Enumerable.Repeat(OldTexel, 0x4000).ToArray());
            _keys = rig.Memory.Allocate(0x1000, 0x10000);
            rig.Memory.Write(_keys, Enumerable.Repeat((byte)0xC0, 0x1000).ToArray());
            _compressed = Descriptors.Texture(_surface, R32Uint, DccSide, DccSide, tileMode: 27);
            _compressed[6] = (1u << 21) | ((uint)((_keys >> 8) & 0xFF) << 24);
            _compressed[7] = (uint)(_keys >> 16);
            _values = rig.ColorTarget(DccStored, DccStored);
            var pitch = SceneDraws.LinearPitchBytes(DccStored, 4) / 4;
            rig.Memory.Write<uint>(_values, Enumerable.Range(0, (int)(pitch * DccStored)).Select(static i => (uint)i).ToArray());
            _seen = rig.ColorTarget(DccSide, DccSide);
        }

        // Stores a corner of the fast-cleared surface.
        public void First() => Copy(Descriptors.Texture(_values, R32Uint, DccStored, DccStored), _compressed, DccStored);

        // Loads all of the surface.
        public uint[] Second()
        {
            Copy(_compressed, Descriptors.Texture(_seen, R32Uint, DccSide, DccSide), DccSide);
            return _rig.ReadImage<uint>(_seen, DccSide, DccSide);
        }

        public byte[][] Memory
        {
            get
            {
                var (surface, keys) = (new byte[0x10000], new byte[0x1000]);
                Assert.True(_rig.Memory.TryRead(_surface, surface));
                Assert.True(_rig.Memory.TryRead(_keys, keys));
                return [surface, keys];
            }

            set
            {
                _rig.Memory.Write(_surface, value[0]);
                _rig.Memory.Write(_keys, value[1]);
            }
        }

        private void Copy(uint[] source, uint[] destination, uint side)
        {
            var pm4 = new ScenePm4();
            var table = _rig.Memory.Upload<uint>([.. destination, side, side, side, side], 16);
            Setup(_rig, pm4, ComputeScenePrograms.HzbCopy, [.. source, Descriptors.Lo(table), Descriptors.Hi(table)], 8, 8, 1,
                groupIdY: true, threadIdComponents: 1).DispatchDirect(side / 8, side / 8, 1);
            CsFlush(pm4);
            _rig.Submit(pm4);
            Assert.Empty(_rig.Fatals);
        }
    }

    [Fact]
    public void NothingTheImageCacheSavesIsRefusedLater() =>
        Assert.Empty(SharpEmu.Libs.Gpu.FrameState.PlainGraph.FindUnsavable(typeof(SharpEmu.Gpu.Metal.V2.MetalImageCache), SharpEmu.Gpu.Metal.V2.MetalImageCache.SavedFields));

    // The surface's keys still spell the clear out after the corner was stored: a host that knew only memory would clear it again.
    [Fact]
    public void AnotherHostGoesOnFromASavedFrameWithTheSameBytes()
    {
        byte[] state;
        byte[][] memory;
        uint[] expected;
        // One rig at a time: the last one made owns this thread as its worker.
        using (var rig = CreateRig())
        {
            if (rig is null) return;
            var frames = new DccFrames(rig);
            frames.First();
            var saved = new MemoryStream();
            Assert.Empty(rig.Host.SaveFrameState(new BinaryWriter(saved)));
            state = saved.ToArray();
            memory = frames.Memory;
            expected = frames.Second();
        }

        Assert.Equal(StoredCornerOver(0xFFFFFFFF), expected);
        Assert.Equal(expected, GoOn(state, memory, images: true));
        // The proof that this scene needs the saved metadata state.
        Assert.NotEqual(expected, GoOn(state, memory, images: false));
    }

    private uint[] GoOn(byte[] state, byte[][] memory, bool images)
    {
        using var rig = CreateRig()!;
        var frames = new DccFrames(rig) { Memory = memory };
        Assert.Empty(rig.Host.LoadFrameState(new BinaryReader(new MemoryStream(state)), images));
        return frames.Second();
    }
}
