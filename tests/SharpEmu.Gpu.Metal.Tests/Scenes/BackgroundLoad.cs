// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Numerics;
using System.Runtime.ExceptionServices;
using SharpEmu.HLE.Host;

namespace SharpEmu.Gpu.Metal.Tests.Scenes;

/// <summary>
/// Threads beside a bench's own that keep the other cores busy: some with arithmetic in registers (they cost the clock
/// alone), some copying within 64 MB of their own (they also take the shared cache and the memory's bandwidth).
/// </summary>
internal sealed class BackgroundLoad : IDisposable
{
    private readonly HostQosThread[] _threads;
    private volatile bool _stop;
    private double _sink;

    internal BackgroundLoad(int spinning, int copying)
    {
        _threads = [.. Enumerable.Range(0, spinning).Select(_ => Start("bench spinner", Spin)), .. Enumerable.Range(0, copying).Select(_ => Start("bench copier", Copy))];
    }

    private static HostQosThread Start(string name, Action body) =>
        HostQosThread.TryStart(name, HostThreadQos.UserInteractive, 8 << 20, body, out var errno)
            ?? throw new InvalidOperationException($"No native thread: errno={errno}.");

    /// <summary>Runs <paramref name="body"/> on a thread of the class the GPU worker has: a pool thread is put on the efficiency cores for part of its time.</summary>
    internal static void OnPerformanceThread(string name, Action body)
    {
        ExceptionDispatchInfo? failure = null;
        var thread = Start(name, () =>
        {
            try
            {
                body();
            }
            catch (Exception exception)
            {
                failure = ExceptionDispatchInfo.Capture(exception);
            }
        });
        while (!thread.Join(1000))
        {
        }

        failure?.Throw();
    }

    private void Spin()
    {
        var a = new Vector<float>(1.0001f);
        var b = new Vector<float>(0.5f);
        var c = b;
        var d = a;
        while (!_stop)
        {
            for (var step = 0; step < 4096; step++)
            {
                b = b * a + a;
                c = c * a + b;
                d = d * a + c;
            }

            b = c = d = new Vector<float>(0.5f);
        }

        _sink += Vector.Sum(b);
    }

    private void Copy()
    {
        var words = new ulong[8 << 20];
        while (!_stop)
        {
            var half = words.Length / 2;
            for (var at = 0; at < half && !_stop; at += 1 << 13) words.AsSpan(at, 1 << 13).CopyTo(words.AsSpan(half + at));
        }
    }

    public void Dispose()
    {
        _stop = true;
        foreach (var thread in _threads) _ = thread.Join(5000);
    }
}
