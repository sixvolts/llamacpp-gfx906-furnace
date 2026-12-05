# Qwen4-35B-A3B on one Instinct MI50

[Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) on a single 32 GB MI50
(gfx906), with Unsloth's UD-Q4_K_XL GGUF and the model's built-in MTP head as the speculative
drafter: about 77 t/s plain decode, about 100 t/s on average with MTP, 1120 t/s prefill, and
128k context on the card (256k with one setting changed). The n-gram embedding table ("engram",
11.5 GB) stays in system RAM. The same model on a Radeon PRO V620 with the sibling fork is
described in
[llama-navi21-furnace/deploy/QWEN4.md](https://github.com/sixvolts/llama-navi21-furnace/blob/main/deploy/QWEN4.md).

| | |
|---|---|
| 1. [The model](#1-the-model) | 5. [Speed](#5-speed) |
| 2. [ROCm and build](#2-rocm-and-build) | 6. [Settings](#6-settings) |
| 3. [Download](#3-download) | 7. [Troubleshooting](#7-troubleshooting) |
| 4. [Run the server](#4-run-the-server) | |

## 1. The model

Qwen4-35B-A3B is a 35B mixture-of-experts model with 3B parameters active per token (256 experts,
8 routed plus 1 shared). Its 40 layers repeat a block of three Gated DeltaNet (linear attention)
layers and one Qwen Sparse Attention layer, which attends to at most 2048 selected tokens chosen
by a small indexer. The residual stream is split into 4 branches (hyper-connections). On top of
that it has a 20B-parameter n-gram embedding table ("engram") read at layer 2, a 1-layer MTP head
for speculative decoding, a vision encoder, and a native 1M-token context. Apache 2.0.

Because the n-gram table is only looked up (a few rows per token), it does not need to be on the
GPU. Unsloth's quants come as two files: the model with its MTP head, and the table. With
`-ot per_layer_token_embd=CPU` the table stays in system RAM and the rest fits on one 32 GB card.

Unsloth's **UD-Q4_K_XL** is the file to use (24.7 GB plus the 11.5 GB table, stored as IQ4_NL).

This fork runs Qwen4 with upstream's model code (the `qwen4exp` architecture from the November
merge, plus the final upstream Qwen4 commit,
[#33626](https://github.com/ggml-org/llama.cpp/pull/33626)) on its existing gfx906 kernels:
rocBLAS-free GEMMs (ROCm 7.x's rocBLAS has no gfx906 kernels and aborts), the repacked K-quant
matvecs and GEMMs, and the GCN DPP reductions. Nothing has been tuned for Qwen4 specifically yet.

Correctness: on wikitext-2 (2 chunks of 4096 tokens), the fork's perplexity is 7.27 against 7.27
for stock upstream on a V620 (flash attention off), with a mean KL divergence of 0.017. That is the
noise floor of this model, not a fork difference: upstream against itself with only the
micro-batch size changed (512 to 256) gives the same 0.016. The sparse attention's top-2048
selection is a hard cut, so tiny rounding differences move which tokens are attended.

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

The machine needs about 12 GB of free RAM beyond what else it runs, for the n-gram table (see
[Troubleshooting](#7-troubleshooting)).

## 3. Download

Two files, about 36 GB, from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), folder
`UD-Q4_K_XL/`:

| file | size | sha256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24.7 GB | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11.5 GB | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

```
mkdir -p ~/models/qwen4-35b-a3b && cd ~/models/qwen4-35b-a3b
for f in Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf; do
  curl -fL -C - -o "$f" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/$f"
done
sha256sum Qwen4-35B-A3B-UD-*.gguf
```

The first file holds the model and the MTP head; the second holds only the n-gram table. Pass
the first file to `-m`; llama.cpp finds the second next to it. The separate
`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` in the repository is not needed: the head is in every quant.

The repository's `engram/` folder has the same table at other precisions (Q5_1 15.4 GB, Q8_0
21.8 GB, BF16 41.0 GB). A larger table costs RAM, not VRAM, and is loaded with `--ple <file>`;
Unsloth's `engram/README.md` explains the swap. This page uses the bundled IQ4_NL table.

For images, also download `mmproj-F16.gguf` and add `--mmproj`. The vision path is upstream's
and has not been tested on this fork.

## 4. Run the server

```
~/llama-gfx906-furnace/build/bin/llama-server \
  -m ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ngl 99 -fa on -c 131072 -np 1 --jinja -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8080
```

and open `http://127.0.0.1:8080`. The first request after start is slower while GPU kernels are
prepared.

The n-gram table is read row by row, a few rows per token, so prefill is fast only while the table
is in RAM (the page cache): a row that is not costs one disk read. The fork's loader takes care of
that (when at most 2 GiB of non-lazy weights stay on the CPU and the table fits within 90% of
available RAM / cgroup limit): it reads the other weights from the file instead of memory-mapping
them and drops them from the page cache once they are on the card, then reads the table into the
page cache in the background. That takes 10-30 s after the server is up, depending on the disk;
requests in that window prefill more slowly. `LLAMA_LAZY_PREFETCH=0` turns this off. Stock upstream
maps the 24.7 GB model file; unless the machine's RAM holds both files (36 GB) besides everything
else, that pushes the table out of the page cache, and prefill then reads rows from disk until a
prompt's rows have been read once.

- **Context.** VRAM with the MTP head loaded (`rocm-smi`):

  | `-c` | VRAM |
  |---|---|
  | 32768 | 25.3 GiB |
  | 65536 | 26.3 GiB |
  | 131072 | 28.2 GiB |
  | 262144 | does not fit by default; 31.8 GiB with `GGML_CUDA_REPACK_Q4_K=0` |

  The KV cache is small for the context (only the 10 sparse-attention layers keep one: about
  3.5 GiB at 128k), so most of the card is the weights. The fork stores K-quant weights in a
  repacked layout that streams faster on gfx906 but is about 1.1 GiB larger here (every matrix
  row in this model has a power-of-two length, and those rows get a padding block so they do not
  all map to the same memory channel). To run 256k, start the server with
  `GGML_CUDA_REPACK_Q4_K=0` in its environment: the Q4_K weights then stay in their original
  layout, which costs about 1% decode (76.4 against 77.4 t/s) and 4% prefill. `GGML_CUDA_REPACK=0`
  (all types) also fits, at 31.1 GiB, but costs 6% decode. 512k does not fit.
- **MTP.** `--spec-draft-n-max 2` drafts 2 tokens per step, the best on the MI50 at both
  temperatures (see [Speed](#5-speed)). Without it, drop the `--spec-type` line.

## 5. Speed

Prefill and plain decode (`llama-bench -fa 1 -ot per_layer_token_embd=CPU`, depth = tokens
already in the context):

| depth | pp512 t/s | tg128 t/s |
|---|---|---|
| 0 | 1119 | 77.8 |
| 8k | 964 | 73.6 |
| 32k | 921 | 70.4 |
| 250k | 684 | 50.0 |

The 250k row ran with `GGML_CUDA_REPACK_Q4_K=0` (needed to fit that context, section 4). All rows
are with the n-gram table in the page cache (section 4); with it read from disk instead, the same
card measured 490-860 t/s at depth 0.

With MTP (`llama-server`, 256-token replies, thinking off, 6 prompts, 2 runs each; `rag` quotes
from a document in the prompt, `code_edit` rewrites code it was given):

| MTP draft | temp | math | code | list | prose | code_edit | rag | mean | accepted |
|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 75.5 | 75.6 | 75.8 | 75.9 | 75.2 | 74.3 | 75.4 | |
| 1 | 0 | 95.9 | 96.0 | 99.8 | 85.6 | 99.0 | 97.6 | 95.6 | 92% |
| 2 | 0 | 103.8 | 103.5 | 102.1 | 79.0 | 112.2 | 111.7 | 102.1 | 70% |
| 3 | 0 | 91.5 | 90.5 | 85.8 | 69.2 | 105.5 | 105.8 | 91.4 | 52% |
| adaptive up to 4 | 0 | 92.3 | 92.0 | 91.2 | 70.3 | 98.9 | 98.9 | 90.6 | 65% |
| none | 1.0 | 76.7 | 76.7 | 76.8 | 76.4 | 76.1 | 75.2 | 76.3 | |
| 1 | 1.0 | 97.8 | 92.8 | 101.3 | 82.6 | 99.6 | 99.5 | 95.6 | 88% |
| 2 | 1.0 | 102.9 | 95.9 | 103.7 | 77.5 | 112.2 | 115.9 | 101.4 | 67% |
| 3 | 1.0 | 94.3 | 83.8 | 86.8 | 65.8 | 103.3 | 110.6 | 90.8 | 49% |
| adaptive up to 4 | 1.0 | 90.9 | 86.4 | 93.3 | 68.2 | 100.4 | 101.9 | 90.2 | 63% |

Temperature 1.0 used the model card's sampling (top-p 0.95, top-k 20). The MTP head accepts most
of its first token (about 90%), so even a 1-token draft gains about 25%. Free-form prose gains
least.

Compared with a V620 on the sibling fork, the MI50 decodes faster (78 against 64 t/s; decode of
a 3B-active model is mostly memory bandwidth, and the MI50 has 1 TB/s against 512 GB/s) and
prefills at roughly half its rate (1120 against 2015 t/s).

## 6. Settings

**Sampling.** The model card recommends, with thinking on: temperature 1.0, top-p 0.95, top-k 20,
min-p 0. The GGUF carries these as metadata (`general.sampling.*`), so a request that sets none
gets them. With thinking off: temperature 0.7, top-p 0.80, top-k 20, presence penalty 1.5.

**Thinking.** The model thinks by default (`reasoning_effort` high). Set the effort per request in
`chat_template_kwargs`: `{"reasoning_effort": "low"}`, `"high"` or `"xhigh"`. To turn thinking
off, pass top-level `"reasoning_effort": "off"` in the request body, or pass
`{"enable_thinking": false}` in `chat_template_kwargs` (when no default `reasoning_effort` is set
in `--chat-template-kwargs`, since setting both `reasoning_effort` and `enable_thinking: false`
makes the chat template raise `Conflicting thinking settings`). A server default:
`--chat-template-kwargs '{"reasoning_effort": "low"}'`.

**MTP and exactness.** MTP changes speed, not which tokens the model would pick: by default drafts
are argmax and verified by sample-and-match against the target's sampled token (pass
`--spec-draft-sampling probabilistic` for p/q probabilistic acceptance), so the output distribution
is the model's own. But the model checks several tokens in one batch, and batched
arithmetic rounds a little differently from one token at a time, so a greedy reply can differ
between draft lengths or from a run without MTP where two tokens are nearly tied. This model is
more sensitive to that than most (see the KL note in [section 1](#1-the-model)). With
`--spec-draft-n-max` 4 or more, the draft length adapts per request; on this model a fixed 2 was
faster.

## 7. Troubleshooting

| symptom | cause |
|---|---|
| process aborts, printing a list of `TensileLibrary` files | rocBLAS was called on gfx906: an upstream build, or another program on ROCm 7.x |
| out of memory at `-c 262144` | the repacked weights are 1.1 GiB larger: set `GGML_CUDA_REPACK_Q4_K=0` (section 4) |
| prefill much slower than above | the n-gram table is not in the page cache and rows come from disk: within 10-30 s of start (section 4), the machine is short of free RAM (the table needs 11.5 GB), the server runs under a memory limit (for example `systemd-run -p MemoryMax=...`) of less than about 16 GB, since the table's page cache counts against it, or `LLAMA_LAZY_PREFETCH=0` is set |
| request fails with `Conflicting thinking settings` | `reasoning_effort: "off"`: use `enable_thinking: false` instead (section 6) |
| out of memory at start with plenty free | an environment variable named `TEMP` is set: ROCm reads it as its temporary directory. Unset it |
| two servers on one machine get killed by the OOM killer | each llama-server keeps a prompt cache of up to 8 GiB in RAM by default: add `--cache-ram 0` (or a smaller value) |
| `rocminfo` fails, no ROCm device | not in the `render`/`video` groups, or not logged out since |
