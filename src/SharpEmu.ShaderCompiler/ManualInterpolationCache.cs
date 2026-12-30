// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Runtime.CompilerServices;
using System.Text;
using SharpEmu.ShaderCompiler.Resources;

namespace SharpEmu.ShaderCompiler;

/// <summary>
/// <see cref="Gen5ManualInterpolation.Analyze"/> once per pixel program and inputs. The analysis takes up to 64 passes over
/// the program, 100 ms on the large ones. The draw that first uses the program needs its result before it can look for a
/// translation, and the translation needs it again: in a large game that was up to a third of what the program resolver did,
/// with the GPU worker waiting. The result is a few hundred bytes, so it also goes to the game's shader analysis folder.
/// </summary>
public static class ManualInterpolationCache
{
    internal const string Extension = ".interpolation";
    private const int Version = 2;

    private sealed record Result(uint[] Controls, uint CustomMask, uint InputAddress, bool Wave32, bool Precise,
        Gen5ManualInterpolationPlan? Plan, string Reason);

    private sealed class Results
    {
        public volatile Result[] Known = [];
    }

    private static readonly ConditionalWeakTable<Gen5ShaderProgram, Results> Programs = new();
    private static long _analyzed;
    private static long _loaded;

    /// <summary>Analyses run, and results taken from the disk, since the process started.</summary>
    internal static (long Analyzed, long Loaded) Totals => (Interlocked.Read(ref _analyzed), Interlocked.Read(ref _loaded));

    /// <summary>The same as <see cref="Gen5ManualInterpolation.Analyze"/>, whose parameters these are.</summary>
    public static Gen5ManualInterpolationPlan? Analyze(Gen5ShaderProgram program, ReadOnlySpan<uint> controls,
        uint customInterpolationMask, uint inputAddress, bool wave32, out string reason) =>
        Analyze(program, controls, customInterpolationMask, inputAddress, wave32, ScalarGraphDiskCache.GameFolder, out reason);

    internal static Gen5ManualInterpolationPlan? Analyze(Gen5ShaderProgram program, ReadOnlySpan<uint> controls,
        uint customInterpolationMask, uint inputAddress, bool wave32, string? folder, out string reason)
    {
        var results = Programs.GetValue(program, static _ => new Results());
        var precise = Gen5ManualInterpolation.Precise;
        if (Find(results, controls, customInterpolationMask, inputAddress, wave32, precise) is not { } result)
        {
            // Two threads that need it at once (the resolver and a prewarm) run it once.
            lock (results)
            {
                result = Find(results, controls, customInterpolationMask, inputAddress, wave32, precise);
                if (result is null)
                {
                    result = LoadOrAnalyze(program, controls, customInterpolationMask, inputAddress, wave32, precise, folder);
                    results.Known = [.. results.Known, result];
                }
            }
        }

        reason = result.Reason;
        return result.Plan;
    }

    private static Result? Find(Results results, ReadOnlySpan<uint> controls, uint customMask, uint inputAddress, bool wave32, bool precise)
    {
        foreach (var result in results.Known)
        {
            if (result.CustomMask == customMask && result.InputAddress == inputAddress && result.Wave32 == wave32 &&
                result.Precise == precise && controls.SequenceEqual(result.Controls))
            {
                return result;
            }
        }

        return null;
    }

    private static Result LoadOrAnalyze(Gen5ShaderProgram program, ReadOnlySpan<uint> controls, uint customMask, uint inputAddress,
        bool wave32, bool precise, string? folder)
    {
        var inputs = controls.ToArray();
        string? key = null, path = null;
        if (folder is not null)
        {
            key = ScalarGraphDiskCache.KeyOf(program, writer =>
            {
                writer.Write(Extension);
                writer.Write(Version);
                writer.Write(inputs.Length);
                foreach (var control in inputs)
                {
                    writer.Write(control);
                }

                writer.Write(customMask);
                writer.Write(inputAddress);
                writer.Write(wave32);
                writer.Write(precise);
            });
            path = Path.Combine(folder, key + Extension);
            if (ScalarGraphDiskCache.TryLoad(path) is { } bytes && TryRead(bytes, key, out var stored, out var storedReason))
            {
                Interlocked.Increment(ref _loaded);
                return new(inputs, customMask, inputAddress, wave32, precise, stored, storedReason);
            }
        }

        var plan = Gen5ManualInterpolation.Analyze(program, controls, customMask, inputAddress, wave32, out var reason);
        Interlocked.Increment(ref _analyzed);
        if (path is not null)
        {
            try
            {
                ScalarGraphDiskCache.Store(folder!, path, Write(key!, plan, reason));
            }
            catch (Exception error) when (ScalarGraphDiskCache.IsCacheFailure(error))
            {
                // The next session analyzes it again.
            }
        }

        return new(inputs, customMask, inputAddress, wave32, precise, plan, reason);
    }

    internal static byte[] Write(string key, Gen5ManualInterpolationPlan? plan, string reason)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(key);
            writer.Write(reason);
            writer.Write(plan is not null);
            if (plan is not null)
            {
                writer.Write(plan.Attributes);
                writer.Write(plan.UnreadAttributes);
                writer.Write(plan.Barycentrics);
                writer.Write(plan.LeavesFirstPhases);
                writer.Write(plan.Interpolants.Count);
                foreach (var interpolant in plan.Interpolants)
                {
                    writer.Write(interpolant.Location);
                    writer.Write((byte)interpolant.Kind);
                    writer.Write(interpolant.Barycentric);
                }

                writer.Write(plan.SmoothInputs.Count);
                foreach (var input in plan.SmoothInputs)
                {
                    writer.Write(input.Location);
                    writer.Write(input.Channels);
                    writer.Write(input.Barycentric);
                }

                writer.Write(plan.Rewrites.Count);
                foreach (var rewrite in plan.Rewrites)
                {
                    writer.Write(rewrite.Pc);
                    writer.Write(rewrite.Register);
                    writer.Write(rewrite.Location);
                    writer.Write(rewrite.Channel);
                    writer.Write((byte)rewrite.Kind);
                    writer.Write(rewrite.Scale);
                    writer.Write(rewrite.Offset);
                    writer.Write(rewrite.Clamp);
                    writer.Write(rewrite.Bytes);
                }
            }
        }

        return stream.ToArray();
    }

    internal static bool TryRead(byte[] bytes, string key, out Gen5ManualInterpolationPlan? plan, out string reason)
    {
        plan = null;
        reason = string.Empty;
        try
        {
            using var reader = new BinaryReader(new MemoryStream(bytes, writable: false), Encoding.UTF8);
            if (reader.ReadString() != key)
            {
                return false;
            }

            reason = reader.ReadString();
            if (!reader.ReadBoolean())
            {
                return true;
            }

            var attributes = reader.ReadUInt32();
            var unread = reader.ReadUInt32();
            var barycentrics = reader.ReadUInt32();
            var leavesFirstPhases = reader.ReadBoolean();
            var interpolants = new Gen5Interpolant[checked((int)reader.ReadUInt32())];
            for (var index = 0; index < interpolants.Length; index++)
            {
                interpolants[index] = new(reader.ReadUInt32(), (Gen5InterpolantKind)reader.ReadByte(), reader.ReadUInt32());
            }

            var smooth = new Gen5SmoothInput[checked((int)reader.ReadUInt32())];
            for (var index = 0; index < smooth.Length; index++)
            {
                smooth[index] = new(reader.ReadUInt32(), reader.ReadUInt32(), reader.ReadUInt32());
            }

            var rewrites = new List<Gen5InterpolationRewrite>();
            for (var left = reader.ReadInt32(); left > 0; left--)
            {
                rewrites.Add(new(reader.ReadUInt32(), reader.ReadUInt32(), reader.ReadUInt32(), reader.ReadUInt32(),
                    (Gen5InterpolantKind)reader.ReadByte(), reader.ReadSingle(), reader.ReadSingle(), reader.ReadBoolean(), reader.ReadUInt32()));
            }

            plan = new Gen5ManualInterpolationPlan
            {
                Attributes = attributes,
                UnreadAttributes = unread,
                Interpolants = interpolants,
                SmoothInputs = smooth,
                Rewrites = rewrites,
                Barycentrics = barycentrics,
                LeavesFirstPhases = leavesFirstPhases,
            };
            return true;
        }
        catch (Exception error) when (ScalarGraphDiskCache.IsCacheFailure(error))
        {
            return false;
        }
    }
}
