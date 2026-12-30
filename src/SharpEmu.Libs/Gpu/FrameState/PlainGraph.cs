// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SharpEmu.Libs.Gpu.FrameState;

/// <summary>
/// Writes and reads plain state (numbers, structs, arrays, lists, dictionaries and classes of them) field by field, by name. Anything
/// else in the graph, a delegate or a handle, is an error, never skipped. A field one side does not know is reported in
/// <see cref="Notes"/>: the recording and the build that replays it may differ, and the reader decides whether that matters.
/// </summary>
public sealed class PlainGraph
{
    private const byte Null = 0;
    private const byte New = 1;
    private const byte Seen = 2;

    private readonly Dictionary<object, int> _ids = new(ReferenceEqualityComparer.Instance);
    private readonly List<object> _objects = [];

    public List<string> Notes { get; } = [];

    // Types that got fields at their end since, and fields that were held as another type: what an older recording may hold.
    private readonly Dictionary<Type, int> _shorter = [];
    private readonly Dictionary<(string Saved, Type Now), (Type Was, Func<object?, object?> Convert)> _former = [];

    /// <summary>A recording may hold <typeparamref name="T"/> in its first <paramref name="bytes"/> bytes: the fields behind them are zero then.</summary>
    public PlainGraph AllowShorter<T>(int bytes) where T : struct
    {
        _shorter[typeof(T)] = bytes;
        return this;
    }

    /// <summary>A recording may hold a field of type <typeparamref name="TNow"/> as <typeparamref name="TWas"/>.</summary>
    public PlainGraph AllowFormer<TWas, TNow>(Func<TWas, TNow> convert) where TWas : class where TNow : class
    {
        _former[(typeof(TWas).ToString(), typeof(TNow))] = (typeof(TWas), was => was is null ? null : convert((TWas)was));
        return this;
    }

    public void Write(BinaryWriter writer, object? value, Type type)
    {
        if (type.IsValueType)
        {
            if (Nullable.GetUnderlyingType(type) is { } inner)
            {
                writer.Write(value is not null);
                if (value is not null)
                {
                    Write(writer, value, inner);
                }
            }
            else if (IsPlainBytes(type))
            {
                var bytes = BytesOf(value!, type);
                writer.Write(bytes.Length);
                writer.Write(bytes);
            }
            else
            {
                WriteFields(writer, value!, type);
            }

            return;
        }

        if (value is null)
        {
            writer.Write(Null);
            return;
        }

        if (_ids.TryGetValue(value, out var id))
        {
            writer.Write(Seen);
            writer.Write(id);
            return;
        }

        var actual = value.GetType();
        if (typeof(Delegate).IsAssignableFrom(actual) || actual.IsPointer || actual == typeof(object))
        {
            throw new NotSupportedException($"{actual} is no plain state.");
        }

        _ids.Add(value, _ids.Count);
        writer.Write(New);
        if (actual != type)
        {
            throw new NotSupportedException($"A {actual} is held as {type}; plain state is held as what it is.");
        }

        switch (value)
        {
            case string text:
                writer.Write(text);
                break;
            case Array array:
                var element = type.GetElementType()!;
                writer.Write(array.Length);
                if (IsPlainBytes(element))
                {
                    var bytes = new byte[checked(array.Length * SizeOf(element))];
                    ArrayBytes(array, bytes, write: false);
                    writer.Write(bytes.Length);
                    writer.Write(bytes);
                }
                else
                {
                    foreach (var item in array)
                    {
                        Write(writer, item, element);
                    }
                }

                break;
            case IEnumerable set when IsSet(type):
                var members = set.Cast<object>().ToArray();
                writer.Write(members.Length);
                foreach (var member in members)
                {
                    Write(writer, member, type.GetGenericArguments()[0]);
                }

                break;
            case IDictionary dictionary when type.IsGenericType:
                var pair = type.GetGenericArguments();
                writer.Write(dictionary.Count);
                foreach (DictionaryEntry entry in dictionary)
                {
                    Write(writer, entry.Key, pair[0]);
                    Write(writer, entry.Value, pair[1]);
                }

                break;
            case IList list when type.IsGenericType:
                writer.Write(list.Count);
                foreach (var item in list)
                {
                    Write(writer, item, type.GetGenericArguments()[0]);
                }

                break;
            default:
                WriteFields(writer, value, type);
                break;
        }
    }

    public object? Read(BinaryReader reader, Type type)
    {
        if (type.IsValueType)
        {
            if (Nullable.GetUnderlyingType(type) is { } inner)
            {
                return reader.ReadBoolean() ? Read(reader, inner) : null;
            }

            if (IsPlainBytes(type))
            {
                var length = reader.ReadInt32();
                if (length != SizeOf(type) && _shorter.TryGetValue(type, out var shorter) && length == shorter)
                {
                    Note($"the recording's {type.Name} is of an older build: its newest fields are zero");
                    return FromBytes([.. reader.ReadBytes(length), .. new byte[SizeOf(type) - length]], type);
                }

                if (length != SizeOf(type))
                {
                    throw new InvalidDataException($"The recording holds {length} bytes for a {type}, this build has {SizeOf(type)}.");
                }

                return FromBytes(reader.ReadBytes(length), type);
            }

            var boxed = RuntimeHelpers.GetUninitializedObject(type);
            ReadFields(reader, boxed, type);
            return boxed;
        }

        switch (reader.ReadByte())
        {
            case Null:
                return null;
            case Seen:
                return _objects[reader.ReadInt32()];
            case New:
                break;
            default:
                throw new InvalidDataException($"The recording's state is damaged at a {type}.");
        }

        var slot = _objects.Count;
        _objects.Add(null!);
        if (type == typeof(string))
        {
            return _objects[slot] = reader.ReadString();
        }

        if (type.IsArray)
        {
            var element = type.GetElementType()!;
            var array = Array.CreateInstance(element, reader.ReadInt32());
            _objects[slot] = array;
            if (IsPlainBytes(element))
            {
                var length = reader.ReadInt32();
                if (length != checked(array.Length * SizeOf(element)))
                {
                    throw new InvalidDataException($"The recording holds {length} bytes for {array.Length} {element}.");
                }

                ArrayBytes(array, reader.ReadBytes(length), write: true);
            }
            else
            {
                for (var index = 0; index < array.Length; index++)
                {
                    array.SetValue(Read(reader, element), index);
                }
            }

            return array;
        }

        if (IsSet(type))
        {
            var set = Activator.CreateInstance(type)!;
            _objects[slot] = set;
            var add = type.GetMethod("Add")!;
            for (var count = reader.ReadInt32(); count > 0; count--)
            {
                add.Invoke(set, [Read(reader, type.GetGenericArguments()[0])]);
            }

            return set;
        }

        if (type.IsGenericType && typeof(IDictionary).IsAssignableFrom(type))
        {
            var dictionary = (IDictionary)Activator.CreateInstance(type)!;
            _objects[slot] = dictionary;
            var pair = type.GetGenericArguments();
            for (var count = reader.ReadInt32(); count > 0; count--)
            {
                var key = Read(reader, pair[0])!;
                dictionary.Add(key, Read(reader, pair[1]));
            }

            return dictionary;
        }

        if (type.IsGenericType && typeof(IList).IsAssignableFrom(type))
        {
            var list = (IList)Activator.CreateInstance(type)!;
            _objects[slot] = list;
            for (var count = reader.ReadInt32(); count > 0; count--)
            {
                list.Add(Read(reader, type.GetGenericArguments()[0]));
            }

            return list;
        }

        // Constructed where it can be, so that a field the recording does not have keeps its initial value.
        var created = type.GetConstructor(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, Type.EmptyTypes) is { } make
            ? make.Invoke(null)
            : RuntimeHelpers.GetUninitializedObject(type);
        _objects[slot] = created;
        ReadFields(reader, created, type);
        return created;
    }

    /// <summary>What the named fields of a type can come to hold that <see cref="Write"/> refuses, found without any value.</summary>
    public static IReadOnlyList<string> FindUnsavable(Type owner, IReadOnlyList<string> names)
    {
        var found = new List<string>();
        var seen = new HashSet<Type>();
        foreach (var name in names)
        {
            Follow(Field(owner, name)?.FieldType ?? throw new MissingFieldException(owner.FullName, name), name);
        }

        return found;

        void Follow(Type type, string path)
        {
            if (!seen.Add(type) || type == typeof(string) || (type.IsValueType && Nullable.GetUnderlyingType(type) is null && IsPlainBytes(type)))
            {
                return;
            }

            if (type.IsInterface || type.IsAbstract || type.IsPointer || type == typeof(object) || typeof(Delegate).IsAssignableFrom(type))
            {
                found.Add($"{path}: {type}");
            }
            else if (type.IsArray)
            {
                Follow(type.GetElementType()!, path + "[]");
            }
            else if (type.IsGenericType && (Nullable.GetUnderlyingType(type) is not null || IsSet(type) || typeof(IDictionary).IsAssignableFrom(type) || typeof(IList).IsAssignableFrom(type)))
            {
                foreach (var argument in type.GetGenericArguments())
                {
                    Follow(argument, $"{path}<{argument.Name}>");
                }
            }
            else
            {
                foreach (var field in FieldsOf(type))
                {
                    Follow(field.FieldType, $"{path}.{field.Name}");
                }
            }
        }
    }

    /// <summary>The named instance fields of <paramref name="owner"/> alone. Auto properties go by their name.</summary>
    public void WriteNamed(BinaryWriter writer, object owner, IReadOnlyList<string> names)
    {
        writer.Write(names.Count);
        foreach (var name in names)
        {
            var field = Field(owner.GetType(), name)
                ?? throw new MissingFieldException(owner.GetType().FullName, name);
            writer.Write(name);
            WriteSized(writer, field.GetValue(owner), field.FieldType);
        }
    }

    public void ReadNamed(BinaryReader reader, object owner, IReadOnlyList<string> names)
    {
        var missing = new HashSet<string>(names, StringComparer.Ordinal);
        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            var name = reader.ReadString();
            missing.Remove(name);
            ReadSized(reader, Field(owner.GetType(), name), owner, name);
        }

        foreach (var name in missing)
        {
            Note($"the recording has no {owner.GetType().Name}.{name}; it keeps its initial value");
        }
    }

    internal static FieldInfo? Field(Type type, string name)
    {
        const BindingFlags Own = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        return type.GetField(name, Own) ?? type.GetField($"<{name}>k__BackingField", Own);
    }

    internal static IEnumerable<FieldInfo> FieldsOf(Type type)
    {
        for (var level = type; level is not null && level != typeof(object) && level != typeof(ValueType); level = level.BaseType)
        {
            foreach (var field in level.GetFields(
                         BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                yield return field;
            }
        }
    }

    private void WriteFields(BinaryWriter writer, object value, Type type)
    {
        var fields = FieldsOf(type).ToArray();
        writer.Write(fields.Length);
        foreach (var field in fields)
        {
            writer.Write(field.Name);
            WriteSized(writer, field.GetValue(value), field.FieldType);
        }
    }

    private void ReadFields(BinaryReader reader, object target, Type type)
    {
        var known = FieldsOf(type).ToDictionary(static field => field.Name, StringComparer.Ordinal);
        for (var count = reader.ReadInt32(); count > 0; count--)
        {
            var name = reader.ReadString();
            known.Remove(name, out var field);
            ReadSized(reader, field, target, name);
        }

        foreach (var name in known.Keys)
        {
            Note($"the recording has no {type.Name}.{name}; it keeps its initial value");
        }
    }

    // A field this build does not have cannot be stepped over: objects in it would shift every later reference. Refused.
    private void ReadSized(BinaryReader reader, FieldInfo? field, object target, string name)
    {
        var text = reader.ReadString();
        if (field is not null && _former.TryGetValue((text, field.FieldType), out var former))
        {
            field.SetValue(target, former.Convert(Read(reader, former.Was)));
            Note($"the recording's {target.GetType().Name}.{name} is of an older build and was converted");
            return;
        }

        if (field is null || field.FieldType.ToString() != text)
        {
            throw new InvalidDataException(
                $"The recording holds {target.GetType().Name}.{name} as {text}, this build {(field is null ? "has no such field" : $"as {field.FieldType}")}: " +
                "it was made by a build with another register state. Record again.");
        }

        field.SetValue(target, Read(reader, field.FieldType));
    }

    // Once each: a queue has many of the same.
    private void Note(string text)
    {
        if (!Notes.Contains(text))
        {
            Notes.Add(text);
        }
    }

    private void WriteSized(BinaryWriter writer, object? value, Type type)
    {
        writer.Write(type.ToString());
        Write(writer, value, type);
    }

    private static bool IsSet(Type type) => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(HashSet<>);

    private static bool IsPlainBytes(Type type) =>
        type.IsValueType && !type.IsPointer && type != typeof(nint) && type != typeof(nuint) && Nullable.GetUnderlyingType(type) is null &&
        !(bool)typeof(RuntimeHelpers).GetMethod(nameof(RuntimeHelpers.IsReferenceOrContainsReferences))!.MakeGenericMethod(type).Invoke(null, null)!;

    private static int SizeOf(Type type) => (int)Call(nameof(SizeOfCore), type)!;

    private static byte[] BytesOf(object value, Type type) => (byte[])Call(nameof(BytesOfCore), type, value)!;

    private static object FromBytes(byte[] bytes, Type type) => Call(nameof(FromBytesCore), type, bytes)!;

    private static void ArrayBytes(Array array, byte[] bytes, bool write) =>
        Call(nameof(ArrayBytesCore), array.GetType().GetElementType()!, array, bytes, write);

    private static object? Call(string name, Type type, params object[] arguments) =>
        typeof(PlainGraph).GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)!.MakeGenericMethod(type).Invoke(null, arguments);

    private static int SizeOfCore<T>() => Unsafe.SizeOf<T>();

    private static byte[] BytesOfCore<T>(T value) where T : struct =>
        MemoryMarshal.AsBytes(new ReadOnlySpan<T>(in value)).ToArray();

    private static T FromBytesCore<T>(byte[] bytes) where T : struct => MemoryMarshal.Read<T>(bytes);

    private static void ArrayBytesCore<T>(T[] array, byte[] bytes, bool write) where T : struct
    {
        var view = MemoryMarshal.AsBytes(array.AsSpan());
        if (write)
        {
            bytes.CopyTo(view);
        }
        else
        {
            view.CopyTo(bytes);
        }
    }
}
