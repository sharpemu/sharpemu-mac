// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

namespace SharpEmu.HLE;

/// <summary>
/// On an assembly whose handlers are stand-ins (a test's own exports): <see cref="ModuleManager.Freeze"/> warms the
/// handlers' classes, the assemblies of <paramref name="reachable"/> and <see cref="Namespaces"/>, which is all that a guest
/// thread calling such a handler runs, instead of the whole assembly and everything it refers to.
/// </summary>
/// <remarks>
/// The test assembly refers to every part of the emulator, the launcher and both GPU backends included, and is itself larger
/// than the HLE. Warming all of it compiled 103,000 methods in each process that ran one guest program: 10 s of CPU time,
/// most of a test's run.
/// </remarks>
[AttributeUsage(AttributeTargets.Assembly)]
public sealed class HleWarmupAttribute(params Type[] reachable) : Attribute
{
    public IReadOnlyList<Type> Reachable { get; } = reachable;

    /// <summary>Types whose namespaces are warmed, not their whole assemblies.</summary>
    public Type[] Namespaces { get; set; } = [];
}
