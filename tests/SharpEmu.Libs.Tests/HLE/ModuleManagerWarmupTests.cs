// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Reflection;
using SharpEmu.HLE;
using Xunit;

namespace SharpEmu.Libs.Tests.HLE;

// The warm-up ModuleManager.Freeze runs for handlers of an assembly with HleWarmupAttribute, as this one is
// (HleWarmupScope.cs).
public sealed class ModuleManagerWarmupTests
{
    // Warmed: the handler's outermost class with everything nested in it, where the compiler puts a handler's closures, and
    // the assemblies and namespaces the attribute names. Not warmed: any other class of this assembly.
    [Fact]
    public void FreezeWarmsTheHandlersClassAndNotTheRestOfItsAssembly()
    {
        var modules = new ModuleManager();
        modules.RegisterExports([new ExportedFunction("warm-up", "warmUpTest#", "a stand-in", Generation.Gen5, Handlers.Inner.Handle)]);

        modules.Freeze();

        Assert.True(_outerInitialized);
        Assert.True(_siblingInitialized);
        Assert.False(BystanderInitialized);
        var assembly = typeof(ModuleManagerWarmupTests).Assembly;
        var scope = assembly.GetCustomAttribute<HleWarmupAttribute>()!;
        var types = scope.Reachable.Select(type => type.Assembly).Distinct().SelectMany(reachable => reachable.GetTypes())
            .Concat(scope.Namespaces.SelectMany(named => named.Assembly.GetTypes().Where(type => type.Namespace == named.Namespace)))
            .Concat(assembly.GetTypes().Where(type => type.FullName!.Split('+')[0] == typeof(ModuleManagerWarmupTests).FullName))
            .Count(type => !type.ContainsGenericParameters);
        // An initializer that throws is no warmed type.
        Assert.InRange(modules.Warmed.Types, types - 5, types);
    }

    private static bool _outerInitialized, _siblingInitialized;

    internal static bool BystanderInitialized;

    private static class Handlers
    {
        static Handlers() => _outerInitialized = true;

        internal static class Inner
        {
            internal static int Handle(CpuContext context) => 0;
        }

        private static class Sibling
        {
            static Sibling() => _siblingInitialized = true;
        }
    }
}

// Nothing uses it: only a warm-up of the whole assembly runs its initializer.
internal static class ModuleManagerWarmupBystander
{
    static ModuleManagerWarmupBystander() => ModuleManagerWarmupTests.BystanderInitialized = true;
}
