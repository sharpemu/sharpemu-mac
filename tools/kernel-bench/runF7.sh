#!/bin/sh
# Copyright (C) 2026 SharpEmu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later
# F7082CB8: tiled local-light loop, 21100 tiles of 8x8 in the game (indirect), 1920x1080
B=${KBENCH:-$(dirname "$0")/../../artifacts/kernel-bench/kbench}
exec ~/.sharpemu/serial-build.sh lockf ~/.sharpemu/device-test.lock "$B" --groups 21100,1,1 --tg 8,8,1 \
  --set table.118=240 --set table.119=1920 --set table.120=1080 \
  --set buf0=zero --set buf1=tiles:32400:1 --set buf5=seq \
  --set push.4=4 --set push.5=81924 --set push.6=4 --set push.7=81924 --set push.8=4 --set push.9=81924 \
  --set push.10=4 --set push.11=81924 --set push.12=4 --set push.13=81924 --set push.14=4 --set push.15=81924 \
  --set push.20=0 --set push.21=0 --set sampler.2.compare=1 \
  --set ufmt.sampled_uint_2d=rgba8u --set umax.sampled_uint_2d=4294967295 --set fmt.sampled_float_2d.0=r32f --set fmt.sampled_float_2d.1=rgba8 --set fmt.sampled_float_2d.2=rgba16f \
  --set tex.sampled_float_2d_array=256x256x4 --set fmt.sampled_float_2d_array=rgba8 --set mask.bits=4 "$@"
