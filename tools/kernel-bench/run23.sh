#!/bin/sh
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# 23806EB3: tiled light loop, 19030 tiles of 8x8 in the game (indirect), 1920x1080
B=${KBENCH:-$(dirname "$0")/../../artifacts/kernel-bench/kbench}
exec ~/.sharpemu/serial-build.sh lockf ~/.sharpemu/device-test.lock "$B" --groups 19030,1,1 --tg 8,8,1 \
  --set table.112=240 --set table.113=1920 --set table.114=1080 \
  --set buf0=zero --set buf1=tiles:32400:1 --set buf3=seq --set push.3=4 --set push.4=81924 --set push.5=4 --set push.6=81924 \
  --set push.9=4 --set push.10=81924 --set table.156=0 --set push.15=0 --set push.14=0 --set sampler.2.compare=1 --set ufmt.sampled_uint_2d=rgba8u --set umax.sampled_uint_2d=4294967295 --set fmt.sampled_float_2d.0=r32f --set fmt.sampled_float_2d.1=rgba8 --set fmt.sampled_float_2d.2=rgba8 --set fmt.sampled_float_2d.3=rgba8 --set fmt.sampled_float_2d.4=rgba16f --set tex.sampled_float_2d_array=256x256x4 --set fmt.sampled_float_2d_array=rgba8 --set mask.bits=4  --set table.157=2 "$@"
