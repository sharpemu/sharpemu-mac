// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.InteropServices;
using SharpEmu.Libs.Gpu.Scheduling;

namespace SharpEmu.Gpu.Metal.V2;

/// <summary>
/// Tells a <see cref="Metal4CommandBuffer"/> what became of each part of it the queue ran. A block is lent to one commit
/// at a time and knows by its number whose commit that is; there are as many as there were commits running at once.
/// </summary>
internal static unsafe class Metal4Feedback
{
    private static readonly object Gate = new();
    private static readonly List<(nint Block, Metal4CommandBuffer? Owner, Metal4Commands? Commands)> Blocks = new();
    private static readonly Stack<int> Free = new();

    /// <summary>
    /// A block for one commit of <paramref name="owner"/>, given back when it is called; the owner then hears that it is
    /// done with <paramref name="commands"/>.
    /// </summary>
    public static nint Lend(Metal4CommandBuffer owner, Metal4Commands? commands = null)
    {
        lock (Gate)
        {
            if (!Free.TryPop(out var number))
            {
                number = Blocks.Count;
                var made = MetalGlobalBlock.TryCreate((nint)(delegate* unmanaged<nint, nint, void>)&Invoke, number);
                if (made is null)
                {
                    throw GpuFatal.Fatal("A Metal 4 commit cannot be followed: the process has no Objective-C block runtime.");
                }

                Blocks.Add(((nint)made, null, null));
            }

            var block = Blocks[number].Block;
            Blocks[number] = (block, owner, commands);
            return block;
        }
    }

    // On a dispatch queue's thread: an MTL4CommitFeedback, or the MTLCommandBuffer of a classic part.
    [UnmanagedCallersOnly]
    private static void Invoke(nint block, nint outcome)
    {
        try
        {
            Metal4CommandBuffer? owner;
            Metal4Commands? commands;
            lock (Gate)
            {
                var number = ((MetalGlobalBlock*)block)->Context;
                (_, owner, commands) = Blocks[number];
                Blocks[number] = (block, null, null);
                Free.Push(number);
            }

            owner?.PartFinished(outcome, commands);
        }
        catch (Exception exception)
        {
            // Nothing above this frame can take an exception, and a completion nobody hears of hangs the host.
            SharpEmu.Logging.ConsoleFileMirror.FailFast("A Metal 4 completion could not be handled.", exception);
        }
    }
}
