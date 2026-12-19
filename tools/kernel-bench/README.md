# tools/kernel-bench: translated compute kernels on the device, one pattern at a time

`kbench` times translated Gen5 compute kernels (MSL from the shader corpus) and edited variants of them, on
synthetic inputs of the size the game uses, and checks that each variant writes the same bytes (output storage
textures and every bound buffer) as the first file. Timing is GPU start/end of a command buffer that holds
`--reps` dispatches, the median of `--passes` interleaved passes (order reversed every pass).

## Build and run

```sh
export PATH="$HOME/.dotnet:$PATH"
mkdir -p artifacts/kernel-bench
swiftc -O tools/kernel-bench/kbench.swift -o artifacts/kernel-bench/kbench
# translated MSL of the heavy kernels (portable buffers, as the Metal host translates by default)
mkdir -p /tmp/kc && cp artifacts/corpus-ds/compute-23806EB3*.corpus /tmp/kc/
SHARPEMU_CORPUS_PORTABLE=1 SHARPEMU_CORPUS_MSL_OUT=/tmp/kmsl \
  dotnet run -c Release --project tools/SharpEmu.Tools.ShaderDump -- corpus /tmp/kc
# variants: base, denorm, fast, execsample, nochk, all  ->  <dir>/<hash8>.<variant>.metal
python3 tools/kernel-bench/variants.py /tmp/kmsl/23806EB3.metal /tmp/kv      # file renamed to its hash8
# guards kept only on the named registers (here the three light accumulators); 'none' drops every guard
python3 tools/kernel-bench/keepexec.py /tmp/kmsl/23806EB3.metal /tmp/kv/23806EB3.keepacc.metal v30,v31,v32
tools/kernel-bench/run23.sh --reps 3 --passes 7 /tmp/kv/23806EB3.base.metal /tmp/kv/23806EB3.keepacc.metal \
  tools/kernel-bench/23806EB3.skeleton.metal
```

`run23.sh` (23806EB3 / B3CB850B: same resource layout, pass `--groups 10700,1,1` for B3CB850B) and `runF7.sh`
(F7082CB8 / 1C3923ED) take the device lock (`~/.sharpemu/device-test.lock`) and hold the input set: grid of the
game's indirect dispatch (19030 / 21100 tiles of 8x8), flattened-table words for tiles per row, width and height,
tile list in buffer 1, buffer strides and formats in the push words, random stencil bytes (about half the pixels
lit), G-buffer formats r32f / rgba8 / rgba16f, light masks with 4 bits per 8x8 tile, two directional lights.
`--set probes=N` with a kernel from `probe.py` / `probe2.py` prints per-site counters (which paths the inputs
reach). `SHARPEMU_CORPUS_OBSERVATION=1` on the corpus command prints the unobserved-write plan size per program.

## Results 2026-12-19 (M4 10-core GPU, main 1b2de6df1 translator)

| kernel (game ms/frame) | bench base | no guards except accumulators | unchecked loads | fast math | denorm wrapper off | exec-guarded samples | memory floor |
|---|---|---|---|---|---|---|---|
| 23806EB3 (2.95) | 1.666 | 1.308 (-21%, match) | -6..8% (match) | -3..4% (not exact in general) | -2.5% | -2..3% | 0.705 (skeleton) |
| F7082CB8 (2.24) | 1.189 | 0.936 (-21%, match, no register kept) | -2% | -4% | -4% | -4% | - |
| B3CB850B (1.52) | 0.565 | 0.459 (-19%, match) | -2% | -1% | - | - | - |

Weakness: inputs are synthetic. The bench reaches the G-buffer decode, the directional-light loop and the output
of 23806EB3 (bench time 56% of the game's), the local-light loop without shadows of F7082CB8 (53%) and 37% of
B3CB850B; shadow sampling (sample_compare PCF) is not reached. FB0BECC9 was not calibrated (its inputs gate the
whole body off). Output equality on these inputs is evidence, not proof: the rule a translator needs is a
liveness proof, see the ledger entry KERNEL CODEGEN BOUND.
