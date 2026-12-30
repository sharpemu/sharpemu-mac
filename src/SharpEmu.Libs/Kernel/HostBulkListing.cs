// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace SharpEmu.Libs.Kernel;

/// <summary>
/// A directory's names, kinds and file lengths from getattrlistbulk(2), which answers for a buffer full of entries at once.
/// The enumerator of .NET reads the names and then asks lstat for each file's length: over Demon's Souls' 19,694 folders and
/// 223,255 files that is two and a half times the instructions, nearly all of them spent entering and leaving the kernel.
/// </summary>
internal static unsafe partial class HostBulkListing
{
    /// <summary>SHARPEMU_DIR_INDEX_BULK=0 lists through .NET's enumerator again.</summary>
    internal static bool Enabled { get; } = OperatingSystem.IsMacOS() && !string.Equals(
        Environment.GetEnvironmentVariable("SHARPEMU_DIR_INDEX_BULK"), "0", StringComparison.Ordinal);

    // sys/attr.h
    [StructLayout(LayoutKind.Sequential)]
    private struct AttributeList
    {
        public ushort BitmapCount;
        public ushort Reserved;
        public uint Common;
        public uint Volume;
        public uint Directory;
        public uint File;
        public uint Fork;
    }

    private const ushort AttributeBitmapCount = 5;
    private const uint CommonName = 0x00000001;
    private const uint CommonObjectType = 0x00000008;
    private const uint CommonReturnedAttributes = 0x80000000;
    private const uint FileDataLength = 0x00000200;

    // An entry: its length, the attribute_set_t of what follows (five words), the name's attrreference_t (offset from itself,
    // length with the terminator), the object type, and for everything but a directory the data length.
    private const int ReturnedAt = 4;
    private const int NameAt = ReturnedAt + (5 * sizeof(uint));
    private const int ObjectTypeAt = NameAt + (2 * sizeof(uint));
    private const int DataLengthAt = ObjectTypeAt + sizeof(uint);

    // sys/vnode.h, enum vtype
    private const uint ObjectDirectory = 2;
    private const uint ObjectSymlink = 5;

    private const int OpenDirectory = 0x00100000;
    private const int OpenCloseOnExec = 0x01000000;
    private const int Interrupted = 4;
    private const int BufferBytes = 64 * 1024;

    [LibraryImport("libc", EntryPoint = "open", StringMarshalling = StringMarshalling.Utf8, SetLastError = true)]
    private static partial int Open(string path, int flags);

    [LibraryImport("libc", EntryPoint = "close")]
    private static partial int Close(int descriptor);

    [LibraryImport("libc", EntryPoint = "getattrlistbulk", SetLastError = true)]
    private static partial int GetAttributeListBulk(int directory, in AttributeList attributes, byte* buffer, nuint size, ulong options);

    /// <summary>
    /// Hands every entry of <paramref name="directory"/> to <paramref name="add"/> until it returns false.
    /// </summary>
    /// <returns>
    /// False when the directory cannot be opened or its volume leaves an entry's kind or length out. What was handed over by
    /// then is not a listing: the caller starts again with the enumerator, whose answer to an error it knows.
    /// </returns>
    internal static bool TryList(string directory, Func<string, HostDirectoryIndex.Entry, bool> add)
    {
        int descriptor;
        do
        {
            descriptor = Open(directory, OpenDirectory | OpenCloseOnExec);
        }
        while (descriptor < 0 && Marshal.GetLastPInvokeError() == Interrupted);
        if (descriptor < 0)
        {
            return false;
        }

        var buffer = ArrayPool<byte>.Shared.Rent(BufferBytes);
        try
        {
            var wanted = new AttributeList
            {
                BitmapCount = AttributeBitmapCount,
                Common = CommonReturnedAttributes | CommonName | CommonObjectType,
                File = FileDataLength,
            };
            fixed (byte* bytes = buffer)
            {
                while (true)
                {
                    var count = GetAttributeListBulk(descriptor, wanted, bytes, BufferBytes, 0);
                    if (count == 0)
                    {
                        return true;
                    }

                    if (count < 0)
                    {
                        if (Marshal.GetLastPInvokeError() == Interrupted)
                        {
                            continue;
                        }

                        return false;
                    }

                    var rest = new ReadOnlySpan<byte>(bytes, BufferBytes);
                    for (; count > 0; count--)
                    {
                        var length = (int)BinaryPrimitives.ReadUInt32LittleEndian(rest);
                        if (!TryParse(rest[..length], out var name, out var entry))
                        {
                            return false;
                        }

                        if (!add(name, entry))
                        {
                            return true;
                        }

                        rest = rest[length..];
                    }
                }
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
            _ = Close(descriptor);
        }
    }

    /// <summary>One entry of the buffer; false when its name, kind or (for a file) length was not returned.</summary>
    internal static bool TryParse(ReadOnlySpan<byte> bytes, out string name, out HostDirectoryIndex.Entry entry)
    {
        name = string.Empty;
        entry = default;
        const uint named = CommonName | CommonObjectType;
        if ((BinaryPrimitives.ReadUInt32LittleEndian(bytes[ReturnedAt..]) & named) != named)
        {
            return false;
        }

        var nameOffset = NameAt + BinaryPrimitives.ReadInt32LittleEndian(bytes[NameAt..]);
        var nameLength = BinaryPrimitives.ReadInt32LittleEndian(bytes[(NameAt + sizeof(int))..]);
        name = Encoding.UTF8.GetString(bytes.Slice(nameOffset, nameLength).TrimEnd((byte)0));
        switch (BinaryPrimitives.ReadUInt32LittleEndian(bytes[ObjectTypeAt..]))
        {
            case ObjectDirectory:
                entry = new HostDirectoryIndex.Entry(HostDirectoryIndex.Verdict.Directory, 0);
                return true;
            case ObjectSymlink:
                entry = new HostDirectoryIndex.Entry(HostDirectoryIndex.Verdict.Symlink, 0);
                return true;
        }

        // attribute_set_t: common, volume, directory, file, fork.
        if ((BinaryPrimitives.ReadUInt32LittleEndian(bytes[(ReturnedAt + (3 * sizeof(uint)))..]) & FileDataLength) == 0)
        {
            return false;
        }

        entry = new HostDirectoryIndex.Entry(HostDirectoryIndex.Verdict.File, BinaryPrimitives.ReadInt64LittleEndian(bytes[DataLengthAt..]));
        return true;
    }
}
