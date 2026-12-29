// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Text;

namespace SharpEmu.ShaderCompiler.Metal;

/// <summary>
/// The primitive index of the ObjPrimID write (<c>Gen5PixelObjectId.ObjectIdAndPrimitiveId</c>): the pixel program reads
/// it as <c>[[primitive_id]]</c>. A vertex pipeline's rasterizer counts it over the draw. A mesh pipeline's counts only
/// inside one mesh threadgroup, so its mesh function has to write it, in a form of the program built when a pipeline
/// needs one (like the point and rectangle-list forms): every other pipeline keeps the program's own MSL and its caches.
/// A rectangle list's rasterizer counts the two triangles each rectangle is drawn as (Gen5MslRectangleList), so its pixel
/// program is built in a form that halves the count.
/// </summary>
public static class Gen5MslPrimitiveId
{
    internal const string FragmentParameter = "sharpemu_primitive_id";
    private const string Attribute = "[[primitive_id]]";

    /// <summary>Whether a translated pixel program reads the primitive index.</summary>
    public static bool IsRead(Gen5MslShader pixel)
    {
        if (pixel.Stage != Gen5MslStage.Pixel)
        {
            throw new ArgumentException($"The primitive index is a pixel program's input, not a {pixel.Stage} one's.", nameof(pixel));
        }

        return pixel.Source.Contains($"{FragmentParameter} {Attribute}", StringComparison.Ordinal);
    }

    /// <summary>The source of a translated pixel program drawn with a rectangle list: the index of the rectangle.</summary>
    public static string BuildRectanglePixelSource(string pixelSource)
    {
        const string Parameter = $"    uint {FragmentParameter} {Attribute}";
        const string Triangle = "sharpemu_rect_triangle";
        var lines = pixelSource.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        var parameter = Array.FindIndex(lines, static line => line.StartsWith(Parameter, StringComparison.Ordinal));
        var body = parameter < 0 ? -1 : Array.IndexOf(lines, "{", parameter);
        if (body < 0 || Array.FindIndex(lines, parameter + 1, static line => line.StartsWith(Parameter, StringComparison.Ordinal)) >= 0)
        {
            throw new InvalidOperationException("The pixel program has no single primitive index parameter to halve.");
        }

        lines[parameter] = lines[parameter].Replace(FragmentParameter, Triangle, StringComparison.Ordinal);
        lines[body] = $"{{\n    const uint {FragmentParameter} = {Triangle} >> 1u;";
        return string.Join('\n', lines);
    }

    /// <summary>
    /// The source of a translated mesh program that also writes each primitive's index in the draw. It is the index the
    /// program's own GS primitive id register starts with, so the primitives of a program whose GS half emits another
    /// number of primitives than it takes carry the index of their lane's input primitive.
    /// </summary>
    public static string BuildMeshSource(Gen5MslShader mesh)
    {
        if (mesh.Stage != Gen5MslStage.Mesh)
        {
            throw new ArgumentException($"Only a mesh program writes the primitive index, not a {mesh.Stage} one.", nameof(mesh));
        }

        const string Struct = Gen5MslTranslator.MeshPrimitiveStructName;
        const string Member = $"    uint {FragmentParameter} {Attribute};";
        const string Store = $"        primitive.{FragmentParameter} = sharpemu_mesh_prim_slot;";
        var outputType = $"using {Gen5MslTranslator.MeshOutputTypeName} = mesh<{Gen5MslTranslator.MeshVertexStructName}, ";
        var hasPrimitiveData = !mesh.Source.Contains(outputType + "void, ", StringComparison.Ordinal);
        var lines = mesh.Source.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n');
        var lastIndex = Array.FindLastIndex(lines,
            static line => line.StartsWith($"        {Gen5MslTranslator.MeshOutputName}.set_index(", StringComparison.Ordinal));
        var source = new StringBuilder(mesh.Source.Length + 512);
        int declared = 0, stored = 0;
        for (var index = 0; index < lines.Length; index++)
        {
            var line = lines[index];
            if (!hasPrimitiveData && line.StartsWith(outputType, StringComparison.Ordinal))
            {
                source.Append("struct ").Append(Struct).Append("\n{\n").Append(Member).Append("\n};\n\n");
                line = line.Replace(outputType + "void, ", $"{outputType}{Struct}, ", StringComparison.Ordinal);
                declared++;
            }

            source.Append(line).Append(index + 1 < lines.Length ? "\n" : string.Empty);
            if (hasPrimitiveData && line == "{" && index > 0 && lines[index - 1] == $"struct {Struct}")
            {
                source.Append(Member).Append('\n');
                declared++;
            }

            if (hasPrimitiveData && line == $"        {Struct} primitive = {{}};")
            {
                source.Append(Store).Append('\n');
                stored++;
            }

            if (!hasPrimitiveData && index == lastIndex)
            {
                source.Append("        ").Append(Struct).Append(" primitive = {};\n").Append(Store).Append('\n');
                source.Append($"        {Gen5MslTranslator.MeshOutputName}.set_primitive(sharpemu_tg_index, primitive);\n");
                stored++;
            }
        }

        if (declared != 1 || stored != 1)
        {
            throw new InvalidOperationException($"The mesh program has no single place for the primitive index: declared={declared} stored={stored}.");
        }

        return source.ToString();
    }
}
