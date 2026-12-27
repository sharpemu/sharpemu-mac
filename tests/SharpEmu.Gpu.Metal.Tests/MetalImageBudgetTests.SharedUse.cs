// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using SharpEmu.Libs.Gpu.Images;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

public sealed unsafe partial class MetalImageBudgetTests
{
    // Uses noted for many images at once (MetalImageSharedUse) leave each image with what noting it by itself does: the
    // submission it retires after, the tick eviction goes by, and the tick of its last use before the frame. Images join and
    // leave, are in two groups, and are used by themselves in between, over frames and collections.
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void AUseNotedForManyImagesIsTheOneNotedForEach(int seed)
    {
        if (!RequireDevice()) return;
        const int images = 6;
        const int groups = 2;
        using var rig = new Rig(Device.Value);
        MetalCachedImage Make(int at) => rig.Cache.GetImage(rig.Acquire(GuestBase + (ulong)at * 0x10000, ImageRole.Texture));
        var together = Enumerable.Range(0, images).Select(Make).ToArray();
        var apart = Enumerable.Range(images, images).Select(Make).ToArray();
        var shared = Enumerable.Range(0, groups).Select(static _ => new MetalImageSharedUse()).ToArray();
        var members = Enumerable.Range(0, groups).Select(static _ => new Dictionary<MetalCachedImage, int>()).ToArray();
        var random = new Random(seed);
        var (groupUses, leaves) = (0, 0);
        for (var step = 0; step < 600; step++)
        {
            var image = random.Next(images);
            var group = random.Next(groups);
            var what = random.Next(20);
            switch (what)
            {
                case < 7:
                    using (rig.Cache.HoldForReacquire())
                    {
                        rig.Cache.NoteSharedUseHeld(shared[group], members[group].Keys);
                        foreach (var member in members[group].Values)
                        {
                            rig.Cache.NoteTextureUseHeld(apart[member]);
                        }
                    }

                    groupUses += members[group].Count;
                    break;
                case < 9:
                    Use(image);
                    break;
                case < 12:
                    // An image joins as it has just been looked up.
                    if (!members[group].ContainsKey(together[image]))
                    {
                        Use(image);
                        rig.Cache.JoinSharedUse(together[image], shared[group]);
                        members[group].Add(together[image], image);
                    }

                    break;
                case < 14:
                    if (members[group].Remove(together[image]))
                    {
                        rig.Cache.LeaveSharedUse(together[image], shared[group]);
                        leaves++;
                    }

                    break;
                case < 16:
                    rig.Cache.MarkFrame();
                    break;
                case < 18:
                    rig.Cache.Collect();
                    break;
                default:
                    rig.Harness.Submit();
                    rig.Harness.Begin();
                    break;
            }

            for (var index = 0; index < images; index++)
            {
                Assert.True((apart[index].LastUseSerial, apart[index].LastAccessTick, apart[index].PreviousUseTick) ==
                    (together[index].LastUseSerial, together[index].LastAccessTick, together[index].PreviousUseTick),
                    $"step {step} ({what}), image {index}: apart ({apart[index].LastUseSerial}, {apart[index].LastAccessTick}, " +
                    $"{apart[index].PreviousUseTick}), together ({together[index].LastUseSerial}, {together[index].LastAccessTick}, {together[index].PreviousUseTick})");
            }
        }

        Assert.True(groupUses > 200 && leaves > 5, $"uses {groupUses}, leaves {leaves}");

        void Use(int index)
        {
            using var held = rig.Cache.HoldForReacquire();
            rig.Cache.NoteTextureUseHeld(together[index]);
            rig.Cache.NoteTextureUseHeld(apart[index]);
        }
    }
}
