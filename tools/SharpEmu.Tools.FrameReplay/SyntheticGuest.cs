// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Runtime.InteropServices;
using SharpEmu.Core.Memory;
using SharpEmu.HLE;
using SharpEmu.HLE.Diagnostics;
using SharpEmu.HLE.GpuMemory;
using SharpEmu.HLE.Host;
using SharpEmu.Libs.Gpu.GpuCommands;
using SharpEmu.Libs.Gpu;
using SharpEmu.Libs.Gpu.FrameState;
using SharpEmu.Libs.Gpu.Pipelines;
using SharpEmu.Libs.VideoOut;

namespace SharpEmu.FrameReplay;

/// <summary>
/// A guest of a few pages that does to the GPU side what a title does within a frame: it answers labels by changing what the GPU has
/// just read, maps memory again and again, opens gates (a memory wait, a REWIND) behind its submission, creates a program late, and
/// shows a picture. Its frames are recorded, and a replay has to end with the same memory and the same picture.
/// </summary>
internal sealed unsafe class SyntheticGuest
{
    public const ulong Base = 0x20_0000_0000;
    public const ulong Bytes = 0x40000;
    private const int Frames = 5;
    private const ulong Chunk = 0x10000;
    private const ulong BackingBytes = 64UL << 20;

    private const ulong Called = 0x6000;
    private const ulong ShaderCode = 0x8000;
    private const ulong Input = 0xC000;
    private const ulong Counter = 0x10000;
    private const ulong Copies = 0x14000;
    private const ulong Labels = 0x18000;
    private const ulong Gate = 0x1C000;
    // One 64 KiB block of 128 x 128 pixels.
    private const ulong Display = 0x20000;
    private const uint DisplaySide = 128;
    private const ulong Tables = 0x3C000;
    private const ulong Extra = Base + 0x100000;

    // Every thread adds 1 to the first word of s[0:3]; s8 is the group's number.
    private static readonly uint[] AtomicAdd =
    [
        0x8F098608,             // s_lshl_b32 s9, s8, 6
        0x4A020009,             // v_add_nc_u32_e32 v1, s9, v0
        0x7E040281,             // v_mov_b32_e32 v2, 1
        0x7E080280,             // v_mov_b32_e32 v4, 0
        0xE0C82000, 0x80000204, // buffer_atomic_add v2, v4, s[0:3], 0 idxen
        0xBF810000,             // s_endpgm
    ];

    private readonly PhysicalVirtualMemory _memory;
    private readonly GuestGpuMemory _gpu;
    private readonly CpuContext _context;
    private readonly byte* _backing;
    private readonly int _display;
    private ulong _submission = 10;
    private uint _frame;
    private bool _extraMapped;
    private ulong _program = ShaderCode;

    private SyntheticGuest()
    {
        _memory = new PhysicalVirtualMemory(viewHost: HostViewMemory.Create(), backingBytes: BackingBytes, preReserveGuestAddressSpace: true);
        _backing = (byte*)_memory.BackingAliasRange.Base;
        _gpu = new GuestGpuMemory(_memory);
        GuestGpuMemoryHook.Attach(_gpu);
        // Kilobytes, not a game: the disk may be as full as it is.
        FrameRecorder.KeepFreeBytes = 0;
        FrameRecorder.Arm(_gpu);
        _context = new CpuContext(_memory, Generation.Gen5);
        Map(Base, Bytes, 0);
        Adopt(0);
        _display = OpenDisplay();
    }

    /// <summary>Records into a folder of its own under <paramref name="folder"/>, and writes the memory at its end to expected.bin there.</summary>
    public static void Record(string folder)
    {
        Directory.CreateDirectory(folder);
        var guest = new SyntheticGuest();
        guest.Start();
        guest.Frame();
        guest.Frame();
        LiveSwitches.FrameRecord.SetNow(Frames);
        var clock = Stopwatch.StartNew();
        while (Directory.GetFiles(folder, FrameRecordingFiles.Header, SearchOption.AllDirectories).Length == 0)
        {
            if (clock.Elapsed > TimeSpan.FromSeconds(60))
            {
                throw new TimeoutException("the frames were not recorded within 60 s; the lines above say why");
            }

            guest.Frame();
        }

        File.WriteAllBytes(Path.Combine(folder, "expected.bin"), new ReadOnlySpan<byte>(guest._backing, (int)Bytes).ToArray());
        // The last frame that is in the recording.
        Console.Error.WriteLine($"[SYNTHETIC] recorded, base=0x{Base:X} bytes=0x{Bytes:X} grey={Grey(guest._frame)}");
        FrameRecorder.EndRun();
    }

    // Grey, so that the order of the colours does not matter.
    private static uint Grey(uint frame) => 0x40 + (frame % 32 * 4);

    // ---- mappings, as the kernel makes them ----

    private void Map(ulong address, ulong size, ulong offset)
    {
        if (!_memory.TryMapBacked(address, size, offset, GuestPageProtection.Read | GuestPageProtection.Write, out var failure))
        {
            throw new InvalidOperationException($"0x{address:X} could not be mapped: {failure}");
        }

        GuestGpuMemoryHook.NoteMapped(address, size, GuestPageProtection.Read | GuestPageProtection.Write);
    }

    private void Adopt(ulong extra) => FrameReplayGuest.AdoptMappings(
        _memory, extra == 0 ? [(Base, Bytes, 0UL)] : [(Base, Bytes, 0UL), (Extra, Chunk, extra)], []);

    // As a streaming title does all the time: unmapped, and mapped again to another piece of memory.
    private void Remap(uint frame)
    {
        var offset = (16 + (frame % 3)) * Chunk;
        _gpu.RunMappingChange(() =>
        {
            if (_extraMapped)
            {
                GuestGpuMemoryHook.NoteUnmapped(Extra, Chunk);
                _ = _memory.TryUnmapBacked(Extra, Chunk);
            }

            Map(Extra, Chunk, offset);
            _extraMapped = true;
        });
        Adopt(offset);
        _extra = offset;
    }

    private ulong _extra;

    // ---- stores and looks ----

    private byte* Host(ulong address) => _backing + (address >= Extra ? _extra + (address - Extra) : address - Base);

    // As guest code stores: a watched page faults first. Threads of this process cannot fault, so the watch is asked.
    private void Store(ulong address, params uint[] words)
    {
        var bytes = MemoryMarshal.AsBytes(words.AsSpan());
        while (!bytes.IsEmpty)
        {
            var length = (int)Math.Min((ulong)bytes.Length, TrackerLayout.PageBytes - (address & (TrackerLayout.PageBytes - 1)));
            for (var tries = 0; !_gpu.Pages.Allows(address, FaultKind.Write); tries++)
            {
                if (tries == 1000 || !_gpu.TryResolveFault(FaultKind.Write, address))
                {
                    throw new InvalidOperationException($"the page of 0x{address:X} is not let go");
                }
            }

            bytes[..length].CopyTo(new Span<byte>(Host(address), length));
            Interlocked.MemoryBarrier();
            if (!_gpu.Pages.Allows(address, FaultKind.Write))
            {
                // Watched again in between, which a real store would have met.
                StoreForTheGuest(address, bytes[..length]);
            }

            address += (ulong)length;
            bytes = bytes[length..];
        }
    }

    // As a system call stores.
    private void StoreForTheGuest(ulong address, ReadOnlySpan<byte> bytes)
    {
        if (!_memory.TryWrite(address, bytes))
        {
            throw new InvalidOperationException($"0x{address:X} could not be written");
        }
    }

    private void WaitLabel(ulong label, uint value)
    {
        var word = (uint*)Host(Base + Labels + label);
        for (var clock = Stopwatch.StartNew(); Volatile.Read(ref *word) != value; Thread.Yield())
        {
            if (clock.Elapsed > TimeSpan.FromSeconds(30))
            {
                throw new TimeoutException($"label 0x{label:X} = 0x{value:X} of frame {_frame} did not come; it holds 0x{*word:X}");
            }
        }
    }

    // ---- frames ----

    private int OpenDisplay()
    {
        _context[CpuRegister.Rdi] = _context[CpuRegister.Rsi] = _context[CpuRegister.Rdx] = 0;
        var handle = VideoOutExports.VideoOutOpen(_context);
        // Attribute: tiling at 4, width and height at 0xC, option at 0x18, B8G8R8A8 sRGB at 0x20. No category and no option on the stack.
        Store(Base + Tables, 0, 0, 0, DisplaySide, DisplaySide, 0, 0, 0, 0, 0x80000000);
        Store(Base + Tables + 0x100, unchecked((uint)(Base + Display)), (uint)((Base + Display) >> 32));
        _context[CpuRegister.Rdi] = (ulong)handle;
        _context[CpuRegister.Rcx] = Base + Tables + 0x100;
        _context[CpuRegister.R8] = 1;
        _context[CpuRegister.R9] = Base + Tables;
        _context[CpuRegister.Rsp] = Base + Tables + 0x180;
        var registered = VideoOutExports.VideoOutRegisterBuffers2(_context);
        return handle > 0 && registered >= 0 ? handle : throw new InvalidOperationException($"no display: port {handle}, buffers 0x{registered:X}");
    }

    private void Start()
    {
        CreateProgram(ShaderCode);
        Submit(0x4000, [.. SetupOf(ShaderCode), .. Label(0, 0x7777)]);
        WaitLabel(0, 0x7777);
    }

    private void CreateProgram(ulong at)
    {
        var (code, header, userData) = (Base + at, Base + at + 0x1000, Base + at + 0x1100);
        Store(code, AtomicAdd);
        var words = new uint[0x60 / 4];
        (words[0], words[1]) = (0x34333231, 0x18);
        (words[2], words[3]) = ((uint)userData, (uint)(userData >> 32));
        (words[4], words[5]) = ((uint)code, (uint)(code >> 32));
        words[0x44 / 4] = (uint)AtomicAdd.Length * 4;
        Store(header, words);
        Store(userData, new uint[16]);
        if (!ShaderDescriptorSnapshot.TryCapture(_memory, header, out var snapshot))
        {
            throw new InvalidOperationException("the program's header could not be read");
        }

        FrameReplayGuest.RegisterShader(code, snapshot);
    }

    private void Submit(ulong at, uint[] words)
    {
        Store(Base + at, words);
        GuestGpu.Current.SubmitCommandStream(_memory, 0, Base + at, (uint)words.Length, ++_submission, null);
    }

    // Three submissions; between them the guest waits for the one before and changes what all of them read.
    private void Frame()
    {
        var frame = ++_frame;
        // Every fourth frame another program, registered where the recording runs already.
        if (frame % 4 == 0)
        {
            _program = _program == ShaderCode ? ShaderCode + 0x2000 : ShaderCode;
            CreateProgram(_program);
        }

        Store(Base + Input, (frame % 3) + 1, 1, 1);
        Submit(0, [.. SetupOf(_program), .. Work(), .. Label(0, (frame * 2) + 1)]);
        WaitLabel(0, (frame * 2) + 1);
        // What a system call would store, where the frame's first store came from guest code.
        ReadOnlySpan<uint> answer = [(frame % 4) + 11, 1, 1];
        StoreForTheGuest(Base + Input, MemoryMarshal.AsBytes(answer));
        Remap(frame);
        Store(Extra + (frame % 16 * 256), frame * 3, frame * 5, frame * 7);
        // The flip stands inside the submission: the frame ends with work of this very submission still to come.
        Submit(0x1000, [.. Copy(Copies + (frame % 64 * 16), Base + Input), .. Copy(Copies + 0x1000 + (frame % 64 * 16), Extra + (frame % 16 * 256)),
            .. Flip(frame), .. Work(), .. Label(0x40, (frame * 2) + 2)]);
        WaitLabel(0x40, (frame * 2) + 2);
        var rewinds = frame % 2 == 0;
        if (rewinds)
        {
            Store(Base + Called, Packet(0x59, 0));
        }

        // The GPU stands until the guest stores the gate, and answers at once: one look of the recorder finds store and label.
        Submit(0x2000, [.. rewinds ? Packet(0x3F, unchecked((uint)(Base + Called)), (uint)((Base + Called) >> 32), 2)
            : Packet(0x3C, 3u | (1u << 4), unchecked((uint)(Base + Gate)), (uint)((Base + Gate) >> 32), frame, uint.MaxValue, 10), .. Work(), .. Label(0x80, (frame * 2) + 3)]);
        Store(Base + Input, (frame % 5) + 21, 1, 1);
        Store(rewinds ? Base + Called + sizeof(uint) : Base + Gate, rewinds ? 0x8000_0000 : frame);
        WaitLabel(0x80, (frame * 2) + 3);
        if (GuestGpu.Current.BeginSubmitDone(_memory, out var wait) != IdleOutcome.Completed || (wait is not null && wait() != IdleOutcome.Completed))
        {
            throw new InvalidOperationException($"frame {frame} did not end");
        }
    }

    // ---- packets ----

    private static uint[] Packet(uint opcode, params uint[] payload) =>
        [0xC000_0000u | (((uint)payload.Length - 1) << 16) | (opcode << 8), .. payload];

    private static uint[] SetupOf(ulong program)
    {
        const ulong counter = Base + Counter;
        var code = Base + program;
        return
        [
            .. Packet(0x76, 0x207, 64, 1, 1),
            .. Packet(0x76, 0x20C, (uint)(code >> 8), (uint)(code >> 40)),
            .. Packet(0x76, 0x212, 0x3F | (0xF << 6), (8u << 1) | (1u << 7)),
            .. Packet(0x76, 0x240, unchecked((uint)counter), ((uint)(counter >> 32) & 0xFFFF) | (4u << 16), 1, 0xFAC | (77u << 12) | (1u << 24), 0, 0, 0, 0),
        ];
    }

    // The group counts are read from memory when the packet runs.
    private static uint[] Work() => [.. Packet(0x16, unchecked((uint)(Base + Input)), (uint)((Base + Input) >> 32), 1), .. Packet(0x46, 0x07 | (4u << 8))];

    private static uint[] Copy(ulong destination, ulong source) =>
        Packet(0x50, 0, (uint)source, (uint)(source >> 32), unchecked((uint)(Base + destination)), (uint)((Base + destination) >> 32), 12);

    private static uint[] Label(ulong label, uint value)
    {
        var address = Base + Labels + label;
        return Packet(0x49, 0x28u | (5u << 8), 1u << 29, (uint)address, (uint)(address >> 32), value, 0, 0);
    }

    private uint[] Flip(uint frame)
    {
        const ulong display = Base + Display;
        // Before drawing into the buffer a title waits until the display is through with it.
        const uint waitFlipPadMagic = 0x4b46574b;
        var ready = new uint[16];
        (ready[0], ready[1]) = (waitFlipPadMagic, (uint)_display);
        return
        [
            .. Packet(0x10, ready),
            .. Packet(0x50, 2u << 29, 0xFF000000 | (Grey(frame) * 0x010101), 0, unchecked((uint)display), (uint)(display >> 32), DisplaySide * DisplaySide * 4),
            0xC000_0000u | (4u << 16) | (0x10u << 8) | (0x17u << 2), (uint)_display, 0, 1, frame, 0,
        ];
    }
}
