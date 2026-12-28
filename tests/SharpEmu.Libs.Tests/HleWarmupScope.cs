// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using SharpEmu.Core.Cpu.Native;
using SharpEmu.HLE;
using SharpEmu.Libs.Kernel;

// What a guest thread of a test runs besides the test's own handlers: the native backend and its share of this machine, the
// HLE and the kernel. The rest of the libraries is warmed for a test that registers their exports; the launcher, the GPU
// backends and the 29,000 methods of the other tests never.
[assembly: HleWarmup(
    typeof(ModuleManager),
    typeof(DirectExecutionBackend),
    typeof(SharpEmu.Logging.MemoryTelemetry),
#if SHARPEMU_CPU_MACOS_X64
    typeof(SharpEmu.Cpu.DirectExecution.MacOS.X64.MacOSExecutionPlatform),
#elif SHARPEMU_CPU_MACOS_ARM64
    typeof(SharpEmu.Cpu.DirectExecution.MacOS.Arm64.MacOSTranslatedExecutionPlatform),
#elif SHARPEMU_CPU_LINUX_X64
    typeof(SharpEmu.Cpu.DirectExecution.Linux.X64.LinuxExecutionPlatform),
#elif SHARPEMU_CPU_WINDOWS_X64
    typeof(SharpEmu.Cpu.DirectExecution.Windows.X64.WindowsExecutionPlatform),
#endif
#if SHARPEMU_HOST_MACOS
    typeof(SharpEmu.Host.MacOS.MacOSHost)
#elif SHARPEMU_HOST_LINUX
    typeof(SharpEmu.Host.Linux.LinuxHost)
#elif SHARPEMU_HOST_WINDOWS
    typeof(SharpEmu.Host.Windows.WindowsHost)
#endif
    , Namespaces = [typeof(KernelMemoryCompatExports)])]
