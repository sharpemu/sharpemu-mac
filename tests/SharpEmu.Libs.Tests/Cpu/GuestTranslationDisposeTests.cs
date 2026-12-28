// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

public sealed class GuestTranslationDisposeTests
{
    // A thread that raises the event while another disposes the backend still holds the handler it read before.
    [GuestExecutionFact]
    public void ACodeChangeRaisedBesideTheDisposeIsIgnored()
    {
        if (!GuestExecution.IsTranslated) return;
        var modules = new ModuleManager();
        modules.Freeze();
        var backend = new DirectExecutionBackend(modules);
        var translation = backend.Translation!;
        var changed = typeof(HostMemory).GetField(nameof(HostMemory.CodeChanged), BindingFlags.Static | BindingFlags.NonPublic)!;
        var handler = ((Action<ulong, ulong>)changed.GetValue(null)!).GetInvocationList()
            .Cast<Action<ulong, ulong>>().Single(entry => ReferenceEquals(entry.Target, translation));
        handler(0x8_0000_0000, 0x4000);
        backend.Dispose();
        handler(0x8_0000_0000, 0x4000);
    }
}
