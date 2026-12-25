// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using static SharpEmu.Libs.Gpu.GpuCommands.Registers.UserConfigRegisterOffset;

namespace SharpEmu.Libs.Gpu.GpuCommands.Registers;

// The user-config bank writers: primitive assembly and the ordered-append counters.
internal static partial class RegisterWriters
{
    // Registers AGC's default tables (sceAgcGetRegisterDefaults2) hand the game with a value of zero and nothing here
    // models: that value is the state every draw already assumes, any other asks for something unknown.
    private static readonly uint[] UnmodeledDefaultOffsets =
    [
        0x035, 0x036, 0x037, 0x038, 0x039, 0x03A, 0x03B, 0x03C,
        0x2BB, 0x2BC, 0x2BD, 0x2BE, 0x2BF,
        0x2C4, 0x2C5, 0x2C6, 0x2C7, 0x2C8, 0x2C9, 0x2CA, 0x2CB, 0x2CC, 0x2CD, 0x2CE, 0x2CF, 0x2D0, 0x2D1, 0x2D2, 0x2D3,
        0x2E4, 0x2E5, 0x2E6, 0x2E7, 0x2E8, 0x2E9, 0x2EA, 0x2EB,
    ];

    private static void DefaultOnlyEntry(RegisterBanks banks, uint offset, uint value)
    {
        if (value != 0)
        {
            throw banks.Fatal($"The user-config register is not modeled and its value is not the default: offset=0x{offset:X4} value=0x{value:X8}.");
        }
    }

    public static void FillUserConfig(RegisterPacketWriter?[] direct, RegisterWriter?[] indirect)
    {
        direct[VgtPrimitiveType] = PrimitiveTypePacket;
        direct[VgtIndexType] = IndexTypePacket;
        direct[VgtObjectId] = ObjectIdPacket;
        direct[GeMultiPrimIbResetEn] = PrimitiveResetControlPacket;
        direct[GeIndexOffset] = IndexOffsetPacket;
        direct[GdsOaCntl] = OrderedAppendPacket;
        direct[GdsOaCounter] = OrderedAppendPacket;
        direct[GdsOaAddress] = OrderedAppendPacket;

        foreach (var offset in UnmodeledDefaultOffsets)
        {
            indirect[offset] = DefaultOnlyEntry;
        }

        // The GE loads these only when GE_USER_VGPR_EN names them, which a draw refuses (RenderExecutor.Validation.cs).
        indirect[GeUserVgpr1] = IgnoreEntry;
        indirect[GeUserVgpr2] = IgnoreEntry;
        indirect[GeUserVgpr3] = IgnoreEntry;
        indirect[GeCntl] = static (banks, _, value) => banks.UserConfig.GeometryEngineControl = new GeometryEngineControlRegisters
        {
            PrimitiveGroupSize = (ushort)RegisterField.Get(value, 0, 0x1FF),
            VertexGroupSize = (ushort)RegisterField.Get(value, 9, 0x1FF),
            BreakWaveAtEndOfInstance = RegisterField.Bit(value, 18),
        };
        indirect[ParameterOversubscription] = IgnoreEntry;
        indirect[GeUserVgprEn] = static (banks, _, value) => banks.UserConfig.GeometryEngineUserVectorEnable = new GeometryEngineUserVectorEnableRegisters
        {
            VectorRegister1 = RegisterField.Bit(value, 0),
            VectorRegister2 = RegisterField.Bit(value, 1),
            VectorRegister3 = RegisterField.Bit(value, 2),
        };
        indirect[VgtPrimitiveType] = PrimitiveTypeEntry;
        indirect[VgtIndexType] = IndexTypeEntry;
        indirect[VgtObjectId] = static (banks, _, value) => banks.UserConfig.ObjectId = value;
        indirect[TextureGradientFactors] = IgnoreEntry;
        indirect[TextureGradientControl] = IgnoreEntry;
        indirect[IaMultiVgtParam] = IgnoreEntry;
        indirect[GeMultiPrimIbResetEn] = static (banks, _, value) => banks.UserConfig.PrimitiveResetControl = value;
        indirect[TaCsBcBaseAddr] = IgnoreEntry;
        indirect[TaCsBcBaseAddrHi] = IgnoreEntry;
        indirect[GeIndexOffset] = static (banks, _, value) => banks.UserConfig.IndexOffset = value;
        indirect[GdsOaCntl] = OrderedAppendEntry;
        indirect[GdsOaCounter] = OrderedAppendEntry;
        indirect[GdsOaAddress] = OrderedAppendEntry;
        indirect[GeStereoCntl] = IgnoreEntry;
        indirect[CpCoherStartDelay] = IgnoreEntry;
        indirect[PaSuLineStippleValue] = IgnoreEntry;
        indirect[PaScLineStippleState] = IgnoreEntry;
        indirect[GeMinVtxIndx] = static (banks, offset, value) =>
        {
            if (value != 0)
            {
                throw banks.Fatal($"Index clamping is not emulated: GE_MIN_VTX_INDX offset=0x{offset:X4} value=0x{value:X8}.");
            }
        };
        indirect[GeVrsRate] = static (banks, offset, value) =>
        {
            // As for DB_VRS_OVERRIDE_CNTL: the 1x1 rate shades every pixel the coarse one covers.
            if (value != 0 && Interlocked.Exchange(ref _coarseVertexRateReported, 1) == 0)
            {
                Console.Error.WriteLine(
                    $"[GPU][WARN] A coarse shading rate is drawn at the 1x1 rate: GE_VRS_RATE value=0x{value:X8}.");
            }
        };
        indirect[VgtInstanceBaseId] = static (banks, offset, value) =>
        {
            if (value != 0)
            {
                throw banks.Fatal($"A non-zero instance base is not emulated: VGT_INSTANCE_BASE_ID offset=0x{offset:X4} value=0x{value:X8}.");
            }
        };
        indirect[GeMaxVtxIndx] = static (banks, offset, value) =>
        {
            if (value != uint.MaxValue)
            {
                throw banks.Fatal($"Index clamping is not emulated: GE_MAX_VTX_INDX offset=0x{offset:X4} value=0x{value:X8}.");
            }
        };
    }

    private static int _coarseVertexRateReported;

    private static uint PrimitiveTypePacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        SingleUserConfigValue(banks, in packet, offset, values, PrimitiveTypeEntry);

    private static uint IndexTypePacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        SingleUserConfigValue(banks, in packet, offset, values, IndexTypeEntry);

    private static uint ObjectIdPacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        SingleUserConfigValue(banks, in packet, offset, values, RegisterWriteTable.UserConfigIndirect[VgtObjectId]!);

    private static uint PrimitiveResetControlPacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        SingleUserConfigValue(banks, in packet, offset, values, RegisterWriteTable.UserConfigIndirect[GeMultiPrimIbResetEn]!);

    private static uint IndexOffsetPacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        SingleUserConfigValue(banks, in packet, offset, values, RegisterWriteTable.UserConfigIndirect[GeIndexOffset]!);

    private static uint OrderedAppendPacket(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values) =>
        EachValue(banks, in packet, offset, values, OrderedAppendEntry);

    private static uint SingleUserConfigValue(RegisterBanks banks, in PacketContext packet, uint offset, ReadOnlySpan<uint> values, RegisterWriter entry)
    {
        if (values.Length != 1)
        {
            throw PacketError(banks, "The user-config register packet must carry one value", in packet, offset, values.Length);
        }

        entry(banks, offset, values[0]);
        return 1;
    }

    private static void PrimitiveTypeEntry(RegisterBanks banks, uint offset, uint value) =>
        banks.UserConfig.PrimitiveType = RegisterField.Get(value, 0, 0x3F);

    private static void IndexTypeEntry(RegisterBanks banks, uint offset, uint value) =>
        banks.IndexTypeAndSize = value & 0x3u;

    private static void OrderedAppendEntry(RegisterBanks banks, uint offset, uint value)
    {
        var append = banks.UserConfig.OrderedAppend;
        switch (offset)
        {
            case GdsOaCntl:
                append.Control = value;
                break;
            case GdsOaCounter:
                append.Counters[append.Index].Counter = value;
                break;
            case GdsOaAddress:
                append.Counters[append.Index].Address = value;
                break;
            default:
                throw banks.Fatal($"The ordered-append register is unknown: offset=0x{offset:X4} value=0x{value:X8}.");
        }
    }
}
