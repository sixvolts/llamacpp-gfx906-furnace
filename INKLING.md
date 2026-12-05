# Inkling-2-Mini on one Instinct MI50

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on a single 32 GB MI50
(gfx906), with Unsloth's UD-Q4_K_XL GGUF and the DSpark speculative drafter: about 58 t/s plain
decode, 62-75 t/s on average with the drafter (up to 104 t/s when the reply quotes its input),
1020 t/s prefill, and up to 128k context, fully on the GPU. The same model on a Radeon PRO V620
with the sibling fork is described in
[llama-navi21-furnace/deploy/INKLING.md](https://github.com/sixvolts/llama-navi21-furnace/blob/main/deploy/INKLING.md).

| | |
|---|---|
| 1. [The model](#1-the-model) | 5. [Speed](#5-speed) |
| 2. [ROCm and build](#2-rocm-and-build) | 6. [Settings](#6-settings) |
| 3. [Download](#3-download) | 7. [Troubleshooting](#7-troubleshooting) |
| 4. [Run the server](#4-run-the-server) | |

## 1. The model

Inkling-2-Mini is a 26B mixture-of-experts model (128 experts, 8 per token) with a looped
middle: of its 24 layers, layers 6 to 17 run three times, so every token goes through 48 layer
passes. It mixes sliding-window attention (1024 tokens) with full attention and a recurrent
state, and has a vision encoder (`mmproj`). Apache 2.0.

Unsloth's **UD-Q4_K_XL** is the file to use (17.6 GB, 16.4 GiB). Despite the name it holds no
K-quants: the experts of 20 layers are NVFP4 with per-expert scales, everything else is Q8_0. Its
KL divergence against Unsloth's UD-Q8_K_XL is 0.0107 (98.0% same top token, from Unsloth's model
card).

**DSpark** is the model's speculative drafter: a small block model (0.5 GB at Q8_0) that reads
the target's hidden states and proposes the next few tokens, which the target then checks in
one batch. It changes speed, not output (see [Settings](#6-settings) for temperature 0).

What this fork adds for Inkling on gfx906, on top of upstream's `inkling2_loop` support and
DSpark ([#32218](https://github.com/ggml-org/llama.cpp/pull/32218)):

- **No rocBLAS.** ROCm 7.x's rocBLAS has no gfx906 kernels and aborts the process when called.
  Upstream's HIP backend uses it for F32/F16 matmuls, convolutions and outer products; here they
  run on the fork's own GCN kernels, so every op works on ROCm 7.1 (the full test-backend-ops
  suite passes on the MI50), with flash attention on or off.
- **wave64 kernels for the NVFP4 experts:** a short-K matrix-vector kernel with the UE4M3 block
  scales decoded from an LDS table, and a 512-thread, 128-row MMQ tile for prefill.
- **Expert tiles sized for the routing:** at a 512-token micro-batch an expert sees about 32 tokens,
  so the expert matmul tiles are 1.5x that (48 columns) and the columns past an expert's tokens are
  skipped instead of computed as padding (+31% prefill).
- **wave64 versions of the model's fused kernels** (loop controller, `mix()` attention, short
  convolutions, relative-position bias), the speculative rollback of the recurrent state fused into
  the convolution step, and batched F32 GEMMs for the small per-pass matmuls.
- **Faster DSpark:** greedy drafts skip the sampling chain, the Markov head's BF16 matvec runs one
  row per wave (half the time), and the draft length adapts to the measured cost of each step.

Plain decode went from 30.5 to 58 t/s and prefill from 363 to 1020 t/s over the first working
build after the upstream merge. Every kernel change was gated on the model's logits (micro-batch
1, 3, 8 and 512, flash attention on and off): nearly all are byte-identical to the path they
replace, and the few early wave64 kernels that round differently moved the KL divergence against
upstream slightly down (0.0042 to 0.0040 at micro-batch 1). Against stock
upstream on a V620 (flash attention off), KL divergence is 0.0030 with 98.1% the same top token:
the difference is gfx906 arithmetic and flash attention, not the quantization.

## 2. ROCm and build

Tested on Ubuntu 26.04 with its own ROCm 7.1 packages (`hipcc` 7.1.1), which install under
`/usr`:

```
sudo apt install rocm rocm-smi rocm-device-libs-21 cmake git build-essential
sudo usermod -aG render,video "$USER"      # then log out and back in
```

Build (CMake's HIP support needs the explicit compiler and paths on Ubuntu's multiarch layout):

```
git clone https://github.com/sixvolts/llamacpp-gfx906-furnace ~/llama-gfx906-furnace
cd ~/llama-gfx906-furnace
export ROCM_PATH=/usr HIP_PATH=/usr
LLVM=/usr/lib/llvm-21
CC=$LLVM/bin/clang CXX=$LLVM/bin/clang++ cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 \
  -DCMAKE_HIP_COMPILER=$LLVM/bin/clang++ \
  -DCMAKE_HIP_FLAGS="--rocm-path=/usr --rocm-device-lib-path=$(ls -d $LLVM/lib/clang/*/amdgcn/bitcode | head -1)" \
  -DCMAKE_HIP_COMPILER_ROCM_LIB=/usr/lib/x86_64-linux-gnu \
  -DCMAKE_HIP_LIBRARY_ARCHITECTURE=x86_64-linux-gnu \
  -DCMAKE_PREFIX_PATH=/usr/lib/x86_64-linux-gnu/cmake \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build -j --target llama-server llama-cli llama-bench
```

Check it sees the card: `build/bin/llama-cli --list-devices` should list `ROCm0` with about
32 GB. With several GPUs in the box, pick the MI50 with `HIP_VISIBLE_DEVICES`.

## 3. Download

Two files, about 18 GB:

| file | size | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | 17.6 GB | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 0.50 GB | `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0` |

```
mkdir -p ~/models/inkling-2-mini && cd ~/models/inkling-2-mini
for f in Inkling-2-Mini-UD-Q4_K_XL.gguf dspark-Inkling-2-Mini-Q8_0.gguf; do
  curl -fL -C - -o "$f" "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/$f"
done
sha256sum Inkling-2-Mini-UD-Q4_K_XL.gguf dspark-Inkling-2-Mini-Q8_0.gguf
```

Both come from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
The two files above, at the repository's root, are the ones mainline llama.cpp and this fork
read; they are byte-identical to the copies in its `Mainline_Support/` folder (which carry a
`.gguf_file` extension). **Do not use** `Old_Support/` or `dspark-Inkling-2-Mini-Q8_0_Old.gguf`:
those are Unsloth's own layout and older drafter format, for Unsloth Studio and Unsloth's
prebuilt llama.cpp (this fork rejects the old drafter with `tensor 'markov_w1.weight' has wrong
shape`).

`dspark/dspark-Inkling-2-Mini-BF16-mainline.gguf_file` is the same drafter with its projections in
BF16. It works, with the same acceptance, but is about 4% slower on the MI50 (its projections are
twice the bytes), so use the Q8_0 one.

For images, also download `mmproj-F16.gguf` and add `--mmproj` to the server. The vision path
is upstream's and has not been tuned or tested on this fork.

## 4. Run the server

```
~/llama-gfx906-furnace/build/bin/llama-server \
  -m ~/models/inkling-2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf -ngl 99 -fa on -c 65536 -np 1 --jinja \
  -md ~/models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf -ngld 99 \
  --spec-type draft-dspark --spec-draft-n-max 2 \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 \
  --host 127.0.0.1 --port 8080
```

and open `http://127.0.0.1:8080`. The first request after start is slow while GPU kernels are
prepared; later ones run at full speed.

- **Context.** Memory with the drafter loaded (`rocm-smi`):

  | `-c` | `-ub` | VRAM |
  |---|---|---|
  | 32768 | 512 (default) | 22.2 GiB |
  | 65536 | 512 (default) | 26.4 GiB |
  | 98304 | 512 (default) | 30.7 GiB |
  | 131072 | 256 | 28.2 GiB |
  | 131072 | 128 | 24.9 GiB |

  The compute buffers grow with context times the micro-batch: 128k at the default `-ub 512`
  needs another 12.9 GB and does not fit, so use `-ub 256` (slower prefill). 256k does not fit.
- **Draft length.** `--spec-draft-n-max 2` drafts 2 tokens per step, the best fixed length on the
  MI50. `--spec-draft-n-max 7` lets the length adapt per request (1 to 7 tokens): within 1-2% of
  that on average, ahead when the reply quotes its input (see [Speed](#5-speed) and
  [Settings](#6-settings)). Without a drafter, drop the `-md ... --spec-draft-n-max` lines.

## 5. Speed

Prefill and plain decode (`llama-bench -fa 1`, depth = tokens already in the context):

| depth | pp512 t/s | tg128 t/s |
|---|---|---|
| 0 | 1021 | 58.0 |
| 8k | 844 | 55.2 |
| 32k | 633 | 49.9 |

With the drafter (`llama-server`, 256-token replies, 6 prompts, 2 runs each; `rag` quotes from a
document in the prompt, the others write new text):

| drafter | temp | math | code | list | prose | code_edit | rag | mean |
|---|---|---|---|---|---|---|---|---|
| none | 0 | 57.4 | 57.4 | 57.4 | 57.4 | 55.7 | 55.4 | 56.8 |
| DSpark, 2 | 0 | 75.8 | 72.1 | 70.6 | 58.4 | 75.6 | 89.2 | 73.6 |
| DSpark, 3 | 0 | 73.2 | 69.3 | 61.9 | 51.2 | 78.4 | 96.4 | 71.8 |
| DSpark, adaptive up to 7 | 0 | 76.0 | 69.3 | 68.0 | 59.3 | 72.3 | 103.6 | 74.8 |
| none | 1.0 | 54.0 | 53.9 | 54.0 | 54.0 | 52.4 | 52.1 | 53.4 |
| DSpark, 2 | 1.0 | 66.0 | 60.9 | 62.2 | 52.3 | 60.9 | 72.1 | 62.4 |
| DSpark, 3 | 1.0 | 60.7 | 52.7 | 55.7 | 43.6 | 60.7 | 73.5 | 57.8 |
| DSpark, adaptive up to 7 | 1.0 | 64.0 | 59.1 | 62.1 | 50.7 | 61.4 | 73.3 | 61.8 |

DSpark helps most where the reply repeats text the model has already seen (quoting, editing
code it was given), and least on free-form prose, where at temperature 1.0 it is a little slower
than no drafter. By default drafts are argmax and verified by sample-and-match against the target's
sampled token (pass `--spec-draft-sampling probabilistic` to sample drafts and accept with the p/q
rule); either way, the output distribution is exactly the model's own.

Compared with a V620 on the sibling fork, the MI50 decodes at about the same speed (58 against
61 t/s) and prefills at 60% of its rate (1020 against 1708 t/s). Each extra drafted token costs it
more (a step is 25, 32, 37 and 45 ms at draft lengths 1 to 4, against 31 ms at 2 and 36 ms at 4 on
the V620; measured at 9b224e971, before the expert tile change, which does not touch these small
batches), which is why its best fixed length is 2 rather than 3.

## 6. Settings

**Sampling.** Use temperature 1.0 with no truncation: top-p 1.0, top-k off (0), min-p 0. This is
the model card's recommendation, and the GGUF carries the same values as metadata
(`general.sampling.*`), so a request that sets none gets them.

**Reasoning effort.** The chat template reads `reasoning_effort` from the request's
`chat_template_kwargs`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max` (or a number
from 0 to 0.99). Without one it uses 0.9, the same as `high`. The model still thinks at `none`,
just less. Set a server default with `--chat-template-kwargs '{"reasoning_effort": "medium"}'`.

**Draft length.** With `--spec-draft-n-max` 4 or more, the fork chooses the length per request
from what each length actually costs on the card and how often drafts are accepted: it starts at
2, measures, and moves only when the change pays for itself. A length change rebuilds the GPU
graphs, about 18 ms on the MI50, so it moves rarely: in practice to 6 or 7 on copy-heavy replies,
1 on hard prose, and 2 or 3 elsewhere. `LLAMA_SPEC_ADAPTIVE_EMA=1` uses the older rule (from
accepted tokens only; 65 t/s on the temperature-0 set above, against 75 for the cost-aware one,
measured at fb81dc969) and
`LLAMA_SPEC_NO_ADAPTIVE=1` fixes the length at the cap.

**Exactness at temperature 0.** The drafter never changes which tokens the model would pick,
but the target checks several tokens in one batch, and batched arithmetic rounds a little
differently from one token at a time. Where two tokens are nearly tied, a greedy reply can
therefore differ between draft lengths, or from a run without a drafter. This is true of any
llama.cpp speculative decoding. With the adaptive length, the length schedule follows the
measured step times, so two greedy runs of the same prompt can differ slightly. For repeatable
greedy output, use a fixed `--spec-draft-n-max` of 3 or less, or give the adaptive length a fixed
cost table, in milliseconds per step for lengths 1, 2, 3, ...:
`LLAMA_SPEC_COST_MS=25.1,32.3,37.4,44.9,50.5,56.3,61.7`. Lengths 1 to 4, 6 and 7 were measured on
the test card at 9b224e971; 5 is estimated. The server log at `-lv 4` prints the measured table (`cost ms/n:`)
at the start of each request, to fill in your own.

## 7. Troubleshooting

| symptom | cause |
|---|---|
| process aborts, printing a list of `TensileLibrary` files | rocBLAS was called on gfx906: an upstream build, or another program on ROCm 7.x |
| `tensor 'markov_w1.weight' has wrong shape; expected 256, 200058, got 256, 201024` | the old-format drafter: use the root `dspark-Inkling-2-Mini-Q8_0.gguf` (section 3) |
| model fails to load, or loads and produces nonsense | a file from `Old_Support/` (Unsloth's layout, for Unsloth's builds only); use the root files |
| out of memory at `-c 131072` | the default 512-token micro-batch does not fit at 128k: add `-ub 256` (section 4) |
| out of memory at start with plenty free | an environment variable named `TEMP` is set: ROCm reads it as its temporary directory. Unset it |
| `rocminfo` fails, no ROCm device | not in the `render`/`video` groups, or not logged out since |
| drafter slower than none | expected on free-form prose at temperature 1.0; it pays off on code, lists and quoting |
