// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;
using SharpEmu.Core.Loader;
using Xunit;

namespace SharpEmu.Libs.Tests.Loader;

public sealed class Ps5ParamJsonReaderTests
{
    [Theory]
    [InlineData("UP8103-PPSA18454_00-0936750542714392", "PPSA18454")]
    [InlineData(" EP8293-PPSA20591_00-0571511008440793 ", "PPSA20591")]
    [InlineData("UP8103-PPSA18454", null)]
    [InlineData("UP8103_PPSA18454_00-0936750542714392", null)]
    [InlineData("UP8103-ppsa18454_00-0936750542714392", null)]
    [InlineData("UP8103-PPSA1845X_00-0936750542714392", null)]
    [InlineData("", null)]
    [InlineData(null, null)]
    public void TheTitleIdIsReadFromAContentId(string? contentId, string? expected)
    {
        Assert.Equal(expected, Ps5ParamJsonReader.TitleIdFromContentId(contentId));
    }

    [Theory]
    [InlineData("[\"UP8103-PPSA18454_00-0936750542714392\",\"EP8293-PPSA20591_00-0571511008440793\"]", "PPSA18454")]
    [InlineData("[\"not a content id\",\"EP8293-PPSA20591_00-0571511008440793\"]", "PPSA20591")]
    [InlineData("[]", null)]
    [InlineData("{\"contentId\":\"UP8103-PPSA18454_00-0936750542714392\"}", null)]
    [InlineData("not json", null)]
    public void TheTitleIdIsReadFromContentIdsJson(string json, string? expected)
    {
        Assert.Equal(expected, Ps5ParamJsonReader.TryReadContentIdsTitleId(Encoding.UTF8.GetBytes(json)));
    }

    [Fact]
    public void AParamJsonWithoutATitleIdFallsBackToItsContentId()
    {
        var json = "{\"contentId\":\"UP8103-PPSA18454_00-0936750542714392\",\"contentVersion\":\"01.000.000\"}";

        var (_, titleId, version, _) = Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json));

        Assert.Equal("PPSA18454", titleId);
        Assert.Equal("01.000.000", version);
    }

    [Fact]
    public void AParamJsonTitleIdWinsOverItsContentId()
    {
        var json = "{\"titleId\":\"PPSA00001\",\"contentId\":\"UP8103-PPSA18454_00-0936750542714392\"}";

        Assert.Equal("PPSA00001", Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json)).TitleId);
    }

    [Theory]
    [InlineData("{}", 448, 12288)]
    [InlineData("""{"kernel":{"flexibleMemorySize":312475648}}""", 298, 12438)]
    [InlineData("""{"kernel":{"flexibleMemorySize":1073741824}}""", 1024, 11712)]
    [InlineData("""{"kernel":{"cpuPageTableSize":268435456,"gpuPageTableSize":268435456},"amm":{"pagetableMemorySizeInMib":256}}""", 448, 11712)]
    public void SplitsTitleMemoryBetweenTheConfiguredPools(string json, ulong flexibleMiB, ulong directMiB)
    {
        Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json), out _, out var budget);
        Assert.Equal(flexibleMiB << 20, budget!.Value.FlexibleBytes);
        Assert.Equal(directMiB << 20, budget.Value.DirectBytes);
    }

    [Theory]
    [InlineData("""{"flexibleMemorySize":1048576,"cpuPageTableSize":268435456}""", 448, 12096)]
    [InlineData("""{"flexibleMemorySize":1543503872}""", 448, 12288)]
    [InlineData("""{"flexibleMemorySize":-1}""", 448, 12288)]
    [InlineData("""{"flexibleMemorySize":312475648,"cpuPageTableSize":"invalid"}""", 298, 12438)]
    [InlineData("""{"cpuPageTableSize":12884901888,"gpuPageTableSize":1073741824}""", 448, 64)]
    public void IgnoresInvalidSizesAndRetainsValidFields(string kernel, ulong flexibleMiB, ulong directMiB)
    {
        var json = $$$"""{"titleId":"TEST","kernel":{{{kernel}}},"amm":{"pagetableMemorySizeInMib":18446744073709551615}}""";
        var info = Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json), out _, out var budget);
        Assert.Equal("TEST", info.TitleId);
        Assert.Equal(flexibleMiB << 20, budget!.Value.FlexibleBytes);
        Assert.Equal(directMiB << 20, budget.Value.DirectBytes);
    }

    [Fact]
    public void ReadsTheConceptIdSharedByRegionalReleases()
    {
        var json = """
            { "titleId": "PPSA04263", "conceptId": "201930", "contentVersion": "01.000.000",
              "localizedParameters": { "defaultLanguage": "en-US", "en-US": { "titleName": "Test" } } }
            """;
        var info = Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json));
        Assert.Equal("PPSA04263", info.TitleId);
        Assert.Equal("201930", info.ConceptId);
        Assert.Equal("Test", info.Title);
        Assert.Equal("01.000.000", info.Version);
    }

    [Fact]
    public void ConceptIdIsNullWhenParamJsonHasNone()
    {
        var info = Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes("""{ "titleId": "PPSA00001" }"""));
        Assert.Equal("PPSA00001", info.TitleId);
        Assert.Null(info.ConceptId);
    }

    [Theory]
    [InlineData("4194304", true)]
    [InlineData("4456512", true)]
    [InlineData("262208", false)]
    [InlineData("0", false)]
    [InlineData("\"4194304\"", false)]
    [InlineData("null", false)]
    public void ReadsPs5ProSupportFromAttribute3(string attribute3, bool expected)
    {
        var json = $$"""{ "attribute3": {{attribute3}} }""";
        Ps5ParamJsonReader.TryReadPs5Param(Encoding.UTF8.GetBytes(json), out var supportsPs5Pro);
        Assert.Equal(expected, supportsPs5Pro);
    }
}
