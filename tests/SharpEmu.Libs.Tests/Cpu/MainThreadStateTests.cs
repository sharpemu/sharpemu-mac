// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu;
using SharpEmu.Core.Cpu.Native;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.Libs.Tests.Kernel;
using Xunit;

namespace SharpEmu.Libs.Tests.Cpu;

/// <summary>The module starts and the process entry all run on the one main thread.</summary>
[Collection(KernelMemoryCompatStateCollection.Name)]
public sealed class MainThreadStateTests : IDisposable
{
    private const ulong Entry = 0x1_0000;

    public MainThreadStateTests() => GuestTlsTemplate.Reset();

    public void Dispose() => GuestTlsTemplate.Reset();

    [Fact]
    public void ThreadLocalsSetByAModuleStartReachTheNextOneAndTheEntry()
    {
        GuestTlsTemplate.RegisterModule(1, [0x11, 0x22, 0x33, 0x44], 0x40, 8);
        var (staticAddress, lateAddress) = (0UL, 0UL);
        var seen = new List<(ulong Static, ulong Late, ulong StaticValue, ulong LateValue)>();
        using var dispatcher = Dispatcher(new VirtualMemory(), context =>
        {
            if (seen.Count == 0)
            {
                Assert.True(context.TryReadUInt64(GuestTlsTemplate.ResolveAddress(context, 1, 0), out var initial));
                Assert.Equal(0x44332211UL, initial);
                // A module the first start loads itself: its block is a dynamic one.
                GuestTlsTemplate.RegisterModule(2, [], 0x40, 8);
                staticAddress = GuestTlsTemplate.ResolveAddress(context, 1, 8);
                lateAddress = GuestTlsTemplate.ResolveAddress(context, 2, 8);
                Assert.True(context.TryWriteUInt64(staticAddress, 0xAAAA));
                WriteHost(lateAddress, 0xBBBB);
                seen.Add((staticAddress, lateAddress, 0xAAAA, 0xBBBB));
                return;
            }

            var address = GuestTlsTemplate.ResolveAddress(context, 1, 8);
            var late = GuestTlsTemplate.ResolveAddress(context, 2, 8);
            Assert.True(context.TryReadUInt64(address, out var value));
            seen.Add((address, late, value, late == lateAddress ? ReadHost(late) : 0));
        });

        Start(dispatcher, "first.prx");
        Start(dispatcher, "second.prx");
        Enter(dispatcher);

        Assert.Equal(3, seen.Count);
        Assert.All(seen, state => Assert.Equal((staticAddress, lateAddress, 0xAAAAUL, 0xBBBBUL), state));
    }

    [Fact]
    public void ANewProcessImageStartsWithFreshThreadLocals()
    {
        var memory = new VirtualMemory();
        var values = new List<ulong>();
        using var dispatcher = Dispatcher(memory, context =>
        {
            var address = GuestTlsTemplate.ResolveAddress(context, 1, 0);
            Assert.True(context.TryReadUInt64(address, out var value));
            values.Add(value);
            Assert.True(context.TryWriteUInt64(address, 0xDEAD));
        });

        GuestTlsTemplate.RegisterModule(1, [1], 0x40, 8);
        Enter(dispatcher);
        // What the loader does for the main image of the next process.
        memory.Clear();
        GuestTlsTemplate.Reset();
        GuestTlsTemplate.RegisterModule(1, [2], 0x40, 8);
        Enter(dispatcher);

        Assert.Equal([1UL, 2UL], values);
    }

    private static CpuDispatcher Dispatcher(IVirtualMemory memory, Action<CpuContext> guest) =>
        new(memory, new ModuleManager(), new GuestBackend(guest));

    private static void Start(CpuDispatcher dispatcher, string module) =>
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchModuleInitializer(
            Entry, Generation.Gen5, moduleName: module, executionOptions: Native));

    private static void Enter(CpuDispatcher dispatcher) =>
        Assert.Equal(OrbisGen2Result.ORBIS_GEN2_OK, dispatcher.DispatchEntry(
            Entry, Generation.Gen5, executionOptions: Native));

    private static CpuExecutionOptions Native => new() { CpuEngine = CpuExecutionEngine.NativeOnly };

    private static unsafe void WriteHost(ulong address, ulong value) => *(ulong*)address = value;

    private static unsafe ulong ReadHost(ulong address) => *(ulong*)address;

    private sealed class GuestBackend(Action<CpuContext> guest) : INativeCpuBackend
    {
        public string BackendName => "guest-callback-test";

        public string? LastError => null;

        public bool TryExecute(
            CpuContext context,
            ulong entryPoint,
            Generation generation,
            IReadOnlyDictionary<ulong, string> importStubs,
            IReadOnlyDictionary<string, ulong> runtimeSymbols,
            CpuExecutionOptions executionOptions,
            out OrbisGen2Result result)
        {
            guest(context);
            result = OrbisGen2Result.ORBIS_GEN2_OK;
            return true;
        }
    }
}
