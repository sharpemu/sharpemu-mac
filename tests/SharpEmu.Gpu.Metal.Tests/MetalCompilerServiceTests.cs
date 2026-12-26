// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Gpu.Metal.V2;
using Xunit;

namespace SharpEmu.Gpu.Metal.Tests;

// Compiles share one process of the system's, and one that brings it down fails all of them (MetalCompilerService).
public sealed class MetalCompilerServiceTests
{
    private const nint WentAway = 1;
    private const nint Invalid = 2;

    private static string Describe(nint error) => error == WentAway
        ? "Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. This error occurred after multiple retries."
        : "program_source:1:1: error: unknown type name";

    // The service: a shader it cannot take fails whatever compiles beside it, and itself.
    private sealed class Service
    {
        private readonly object _gate = new();
        private readonly HashSet<int> _running = [];
        private readonly HashSet<int> _failed = [];

        public int MostAtOnceAfterTheFirst { get; private set; }

        public nint Compile(int id, bool bringsItDown, Barrier? together, ref nint error)
        {
            lock (_gate)
            {
                _running.Add(id);
                if (together is null)
                {
                    MostAtOnceAfterTheFirst = Math.Max(MostAtOnceAfterTheFirst, _running.Count);
                }
            }

            // Every first attempt is under way before one of them brings the service down.
            together?.SignalAndWait();
            lock (_gate)
            {
                if (bringsItDown)
                {
                    _failed.UnionWith(_running);
                }
            }

            together?.SignalAndWait();
            Thread.Sleep(together is null ? 5 : 0);
            lock (_gate)
            {
                _running.Remove(id);
                if (!_failed.Remove(id))
                {
                    return 100 + id;
                }
            }

            error = WentAway;
            return 0;
        }
    }

    [Fact]
    public void WhatFailedBesideTheShaderToBlameIsBuiltAlone()
    {
        const int compiles = 4;
        var service = new Service();
        using var together = new Barrier(compiles);
        var made = new nint[compiles];
        var errors = new nint[compiles];
        var attempts = new int[compiles];
        var threads = Enumerable.Range(0, compiles).Select(id => new Thread(() =>
        {
            made[id] = MetalCompilerService.Run(
                (ref nint next) => service.Compile(id, bringsItDown: id == 0, attempts[id]++ == 0 ? together : null, ref next),
                $"compile {id}", Describe, [1, 20], ref errors[id]);
        })).ToArray();
        foreach (var thread in threads)
        {
            thread.Start();
        }

        foreach (var thread in threads)
        {
            Assert.True(thread.Join(TimeSpan.FromSeconds(20)));
        }

        Assert.Equal([0, 101, 102, 103], made);
        Assert.Equal([WentAway, 0, 0, 0], errors);
        // The one to blame had both attempts alone; each of the others needed one.
        Assert.Equal([3, 2, 2, 2], attempts);
        Assert.Equal(1, service.MostAtOnceAfterTheFirst);
    }

    [Fact]
    public void AShaderThatDoesNotCompileIsNotTriedAgain()
    {
        var attempts = 0;
        nint error = 0;
        var made = MetalCompilerService.Run(
            (ref nint next) =>
            {
                attempts++;
                next = Invalid;
                return 0;
            },
            "an invalid shader", Describe, [1, 1], ref error);

        Assert.Equal(0, made);
        Assert.Equal(Invalid, error);
        Assert.Equal(1, attempts);
    }

    [Theory]
    [InlineData("Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED.", true)]
    [InlineData("XPC_ERROR_CONNECTION_INVALID", true)]
    [InlineData("program_source:4:2: error: use of undeclared identifier", false)]
    [InlineData(null, false)]
    public void OnlyAServiceThatWentAwayIsAFailureOfTheService(string? description, bool failure) =>
        Assert.Equal(failure, MetalCompilerService.IsFailure(description));
}
