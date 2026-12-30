// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text.RegularExpressions;
using SharpEmu.ShaderCompiler.Resources;
using Xunit;

namespace SharpEmu.ShaderCompiler.Metal.Tests;

/// <summary>
/// A vertex function that can write device memory runs once for every index: Metal reuses no vertex of it, and one store or
/// atomic that never executes is enough (3.1x the time on a mesh with six triangles a vertex). So a vertex program whose
/// guest code writes nothing must have no write in reach of its entry point: no counter, no fault bit, no step report.
/// On the vertex programs of two games the scan below agrees with the pipeline statistics (device stores and atomics) of
/// every one that compiles alone.
/// </summary>
public sealed partial class MslVertexWriteGuardTests
{
    // buffer_store_dword v0, off, s[8:11], 0 before the exports: the guest's own write.
    private static readonly uint[] StoringVertex = [0x7E000280, 0xE0700000, 0x80020000, .. Gen5ComputeFixtures.VertexWords];

    public static TheoryData<string> Programs() =>
    [
        "exports", "interpolants", "culling-triangle", "buffer-fetch", "present-quad", "loop", "far-jump-loop", "shared-latch-loop",
        "multi-exit-loop", "exit-arm-join", "early-out", "typed-load", "read-first-lane",
    ];

    private static uint[] Head(Gen5ComputeFixture fixture)
    {
        // The compute program without its end and its buffer stores (MUBUF opcodes 0x18 to 0x1F, two words each).
        var words = new List<uint>();
        for (var at = 0; at < fixture.Words.Length; at++)
        {
            var word = fixture.Words[at];
            if (word >> 26 == 0x38 && ((word >> 18) & 0x7F) is >= 0x18 and <= 0x1F)
            {
                // Two s_nop, so that every branch keeps its distance.
                words.Add(0xBF800000);
                words.Add(0xBF800000);
                at++;
            }
            else
            {
                words.Add(word);
            }
        }

        Assert.Equal(0xBF810000u, words[^1]);
        words.RemoveAt(words.Count - 1);
        return [.. words];
    }

    private static string Source(string program)
    {
        uint[] Vertex(Gen5ComputeFixture fixture) => [.. Head(fixture), .. Gen5ComputeFixtures.VertexWords];
        var decoded = program switch
        {
            "culling-triangle" => Gen5NggFixtures.CullingTriangle(),
            "buffer-fetch" => Gen5NggFixtures.BufferFetchTriangle(),
            "present-quad" => Gen5MslLoadElisionTests.PresentQuad(),
            _ => null,
        };
        if (decoded is not null)
        {
            var request = Gen5ComputeFixtures.RequestOrThrow(decoded, ShaderStage.Vertex);
            Assert.True(Gen5MslTranslator.TryCompileProgram(request, out var shader, out var error), error);
            return shader.Source;
        }

        return Gen5ComputeFixtures.CompileStageRequestOrThrow(program switch
        {
            "exports" or "interpolants" => Gen5ComputeFixtures.VertexWords,
            "loop" => Vertex(Gen5ComputeFixtures.Loop),
            "far-jump-loop" => Vertex(Gen5ComputeFixtures.FarJumpLoop),
            "shared-latch-loop" => Vertex(Gen5ComputeFixtures.SharedLatchLoop),
            "multi-exit-loop" => Vertex(Gen5ComputeFixtures.MultiExitLoopFirst),
            "exit-arm-join" => Vertex(Gen5ComputeFixtures.ExitArmJoin(1)),
            "early-out" => Vertex(Gen5ComputeFixtures.EarlyOutTail(1)),
            "typed-load" => Vertex(Gen5ComputeFixtures.TypedLoad),
            "read-first-lane" => Vertex(Gen5ComputeFixtures.Wave64ReadFirstLane),
            "store" => StoringVertex,
            _ => throw new ArgumentOutOfRangeException(nameof(program)),
        }, ShaderStage.Vertex, requiredVertexOutputCount: program == "interpolants" ? 4 : 1).Source;
    }

    [Theory]
    [MemberData(nameof(Programs))]
    public void AVertexProgramGainsNoDeviceWrite(string program) => Assert.Empty(DeviceWrites(Source(program)));

    [Fact]
    public void TheScanFindsTheWritesThereAre()
    {
        Assert.NotEmpty(DeviceWrites(Source("store")));

        // A fault bit behind a helper, a store through a parameter, and neither in a function nothing calls.
        const string text = """
            static inline void unused(device uint* b) { b[0] = 1u; }
            static inline uint resolve(device atomic_uint* faults, uint page)
            {
                atomic_fetch_or_explicit(faults + page, 1u, memory_order_relaxed);
                return page;
            }
            static inline uint load(device atomic_uint* faults) { return resolve(faults, 3u); }
            __attribute__((noinline)) static uint4 outside(device atomic_uint* faults, uint page) { return uint4(resolve(faults, page)); }
            static inline void put(device uint* b, uint i) { if (i < 4u) { b[i] = 1u; } }
            static inline uint get(device uint* b, uint i) { return b[i] == 1u ? b[i] : 0u; }
            vertex VsOut CALLER(uint id [[vertex_id]]) { BODY }
            """;
        string With(string body) => text.Replace("CALLER", "gen5_vs").Replace("BODY", body);
        Assert.Equal(["resolve"], DeviceWrites(With("uint x = load(f);")));
        Assert.Equal(["resolve"], DeviceWrites(With("uint4 x = outside(f, 1u);")));
        Assert.Equal(["put"], DeviceWrites(With("put(b, 1u);")));
        Assert.Empty(DeviceWrites(With("uint x = get(b, 1u);")));
        Assert.Empty(DeviceWrites(With("return {};")));
    }

    /// <summary>The functions in reach of the vertex entry point that write device memory.</summary>
    private static string[] DeviceWrites(string source)
    {
        var functions = new Dictionary<string, List<(string Parameters, string Body)>>(StringComparer.Ordinal);
        string? entry = null;
        foreach (Match match in Header().Matches(source))
        {
            var open = match.Index + match.Length - 1;
            var close = Matching(source, open, '(', ')');
            var body = close + 1;
            while (body < source.Length && char.IsWhiteSpace(source[body])) body++;
            if (body >= source.Length || source[body] != '{') continue;
            var name = match.Groups["name"].Value;
            if (!functions.TryGetValue(name, out var overloads)) functions[name] = overloads = [];
            overloads.Add((source[open..close], source[body..Matching(source, body, '{', '}')]));
            if (match.Groups["type"].Value.Contains("vertex ", StringComparison.Ordinal)) entry = name;
        }

        Assert.NotNull(entry);
        var seen = new HashSet<string>(StringComparer.Ordinal) { entry };
        var pending = new Stack<string>([entry]);
        var writers = new SortedSet<string>(StringComparer.Ordinal);
        while (pending.TryPop(out var name))
        {
            foreach (var (parameters, body) in functions[name])
            {
                if (Atomic().Matches(body).Any(static match => !match.Value.Contains("threadgroup", StringComparison.Ordinal)) ||
                    CastStore().IsMatch(body) || body.Contains(".write(", StringComparison.Ordinal) ||
                    DevicePointer().Matches(parameters).Any(pointer => Regex.IsMatch(body,
                        $@"(\b{pointer.Groups["name"].Value}\s*\[[^;\]]*\]|\*\s*{pointer.Groups["name"].Value}\b|\*\s*\({pointer.Groups["name"].Value}\b[^;)]*\))\s*=(?!=)")))
                {
                    writers.Add(name);
                }

                foreach (Match call in Call().Matches(body))
                {
                    var callee = call.Groups["name"].Value;
                    if (functions.ContainsKey(callee) && seen.Add(callee)) pending.Push(callee);
                }
            }
        }

        return [.. writers];
    }

    private static int Matching(string text, int at, char open, char close)
    {
        var depth = 0;
        for (; at < text.Length; at++)
        {
            depth += text[at] == open ? 1 : text[at] == close ? -1 : 0;
            if (depth == 0) return at;
        }

        throw new InvalidOperationException("unbalanced source");
    }

    [GeneratedRegex(@"^(?:\[\[[^\]\n]*\]\]\s*)?(?<type>(?!return\b|else\b|using\b|struct\b)[A-Za-z_][\w:<>, ()*&]*[ *&])(?<name>\w+)\(", RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex Header();

    [GeneratedRegex(@"\batomic_(?:store|exchange|fetch_\w+|compare_exchange_\w+)_explicit\([^,;]*", RegexOptions.CultureInvariant)]
    private static partial Regex Atomic();

    [GeneratedRegex(@"\*\s*\(\s*\(device (?!const)[^)]*\)[^;=]*\)\s*=(?!=)", RegexOptions.CultureInvariant)]
    private static partial Regex CastStore();

    [GeneratedRegex(@"device (?!const)[\w ]+\*\s*(?<name>\w+)", RegexOptions.CultureInvariant)]
    private static partial Regex DevicePointer();

    [GeneratedRegex(@"\b(?<name>\w+)\s*\(", RegexOptions.CultureInvariant)]
    private static partial Regex Call();
}
