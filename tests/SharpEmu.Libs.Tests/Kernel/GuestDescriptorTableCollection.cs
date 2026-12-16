// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Xunit;

namespace SharpEmu.Libs.Tests.Kernel;

/// <summary>
/// The test classes that open and close guest descriptors outside the KernelMemoryCompatState collection.
/// </summary>
/// <remarks>
/// The process has one guest descriptor table and a new descriptor is the lowest free number, so a class
/// that checks a closed descriptor stays closed (a second close fails) sees it reopened by another class
/// running beside it. They run one after another; the rest of the assembly still runs beside them.
/// </remarks>
[CollectionDefinition(Name)]
public sealed class GuestDescriptorTableCollection
{
    public const string Name = "GuestDescriptorTable";
}
