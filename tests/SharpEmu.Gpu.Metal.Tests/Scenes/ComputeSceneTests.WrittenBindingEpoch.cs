// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

public sealed partial class ComputeSceneTests
{
    // A written storage binding over a window view's bytes: in place (one window covers it), the GPU orders the store
    // before later work, so only the view's own binding version moves; staged (SHARPEMU_METAL_V2_STAGE_ALL, switched on
    // once the view exists, since a texture is not made a window view under it), the store reaches the view's bytes only
    // at the write-back, so the global binding epoch moves too. The choice was made from a second resolution (ResolveWritable) that knows
    // neither staging nor a shared copy, so a staged store left every memo keyed on the global epoch holding.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AWrittenStorageBindingMovesTheGlobalEpochOnlyWhenItsStoreIsNotInPlace(bool stageEverything)
    {
        var savedViews = MetalLinearWindowView.Enabled;
        var savedStage = MetalGuestMemory.StageEverything;
        MetalLinearWindowView.Enabled = true;
        MetalGuestMemory.StageEverything = false;
        try
        {
            using var rig = CreateRig();
            if (rig is null) return;
            const uint size = 64;
            const uint float32 = 22; // IMG_FORMAT 32_FLOAT
            var bytes = (ulong)SceneDraws.LinearPitchBytes(size, 4) * size;
            var image = rig.Memory.Allocate(bytes, 0x10000);
            var other = rig.Memory.Allocate(bytes, 0x10000);
            rig.Memory.Write(image, new byte[bytes]);
            rig.Memory.Write(other, new byte[bytes]);
            uint[] table =
            [
                .. Descriptors.Texture(image, float32, size, size),
                .. Descriptors.Texture(other, float32, size, size),
                .. Descriptors.Sampler(forceUnnormalized: true),
            ];
            var tableAddress = rig.Memory.Upload<uint>(table, 256);
            var sample = Setup(rig, new ScenePm4(), SampleAddOneStore, [(uint)tableAddress, (uint)(tableAddress >> 32)], size, size,
                threadIdComponents: 1).DispatchDirect(1, 1, 1);
            rig.Submit(CsFlush(sample));
            Assert.Empty(rig.Fatals);

            var cache = rig.Host.ImageCache;
            var view = cache.ImagesOverForTest(image, bytes).FirstOrDefault(static candidate => candidate.IsWindowLinearView);
            Assert.True(view is not null, "the sampled texture is not a window view");
            MetalGuestMemory.StageEverything = stageEverything;
            var (epoch, version) = (cache.Epochs.Binding, view.BindingVersion);
            var epochs = new List<long>();
            for (var dispatch = 0; dispatch < 2; dispatch++)
            {
                var before = cache.Epochs.Binding;
                rig.Submit(CsFlush(Setup(rig, new ScenePm4(), ComputeScenePrograms.AtomicAdd, Vsharp(image, 4, 16), 64)
                    .DispatchDirect(1, 1, 1)));
                epochs.Add(cache.Epochs.Binding - before);
            }

            Output.WriteLine($"stageEverything={stageEverything} epoch {epoch}->{cache.Epochs.Binding} per dispatch=[{string.Join(",", epochs)}] " +
                $"version {version}->{view.BindingVersion} word0={rig.Read<uint>(image, 1)[0]}");
            Assert.Empty(rig.Fatals);
            Assert.Equal(128u, rig.Read<uint>(image, 1)[0]);
            Assert.True(view.BindingVersion > version, "the view's own stamps still hold after a store into its bytes");
            if (stageEverything)
            {
                Assert.All(epochs, moved => Assert.True(moved > 0, "a staged store into a window view left the global memos holding"));
            }
            else
            {
                Assert.All(epochs, moved => Assert.Equal(0L, moved));
            }
        }
        finally
        {
            MetalLinearWindowView.Enabled = savedViews;
            MetalGuestMemory.StageEverything = savedStage;
        }
    }
}
