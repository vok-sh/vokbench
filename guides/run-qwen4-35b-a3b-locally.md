---
title: "Run Qwen4-35B-A3B locally: every setup from 8 GB to 96 GB, and the engines compared"
description: "A practical guide to Qwen4-35B-A3B on your own computer: which setup fits your memory, exact commands for Vok, Basalt, llama.cpp, vLLM, SGLang, Strata, Ollama and Mac engines, measured speeds, settings, known faults and fixes."
date: 2026-12-31
updated: 2027-01-01
author: Kyungtae Kim
authorUrl: https://github.com/vok-sh
tags: ai qwen4 inference gpu guide
models: qwen4-35b-a3b
gpus: nvidia-geforce-rtx-5090 nvidia-geforce-rtx-4090
---
# Run Qwen4-35B-A3B locally: every setup from 8 GB to 96 GB, and the engines compared

Qwen4-35B-A3B is an open model (Apache-2.0) that reads text, pictures and video, calls tools, and takes up to 1,048,576 tokens of context. It activates only about 3 billion of its 35 billion main weights for each token, so one consumer GPU can write hundreds of tokens per second with it.

This guide helps you choose a setup, start it, and fix it when it goes wrong.

**Who wrote this:** the makers of [Vok](https://github.com/vok-sh/vok), one of the engines below. We also run [VokBench](https://bench.vok.sh), where our speed numbers come from. So we link every number to its run, name the engine that wins each row, and say where Vok loses or is untested. Speeds that other makers measured are marked as theirs. Everything was checked on **January 1, 2027**. These projects release every few days, so check the date before you trust a number.

## Which setup for your computer

Find your computer. The second column is where we would start, whichever engine that is.

| Your computer | Start with | Also possible |
| --- | --- | --- |
| 8 GB GPU, 32 GB RAM | Strata, or Unsloth with its expert cache | Vok, slowly; or a smaller model, Qwen3.5 9B |
| 12 GB GPU, 32 GB RAM | Strata Compact, or Unsloth with its expert cache | Vok with the 8 GB command |
| 12 to 16 GB GPU, less RAM | Strata Compact | Vok's 3-bit `:cb3` package (lower quality) |
| 16 GB GPU, 32 GB RAM | Vok or Unsloth | Basalt (RTX 50 only), NInfer-all |
| 24 GB GPU, one user | seppia (NVIDIA RTX 30 or 40) | Vok, llama.cpp, Strata Balanced |
| 24 GB GPU, a team | Vok or seppia; test both | llama.cpp |
| 32 GB GPU, one user | Basalt (RTX 50) | seppia, Vok |
| 32 GB GPU, 8 or more users | Vok or Basalt (RTX 50) | seppia |
| 48 to 96 GB GPU | vLLM or SGLang with the FP8 weights | Vok's 8-bit `:fp8` package |
| Mac, 24 to 36 GB | Splash or oMLX | LM Studio, Strata |
| Mac, 48 GB or more | Splash or oMLX | Vok |
| AMD Radeon | llama.cpp (ROCm or Vulkan) | Strata; Vok on [some cards](#hardware-that-vok-runs-on) |
| AMD Strix Halo | llama.cpp | Vok, Strata |
| Intel Arc | llama.cpp | Strata, vLLM. Vok: not yet |

The commands are in [Install and run](#install-and-run).

**If you want one short answer:** for a desktop app, take LM Studio or Unsloth. For 1 to 4 users on an RTX 5090, Basalt 0.12.0 is faster. At 32 users on an RTX 5090, Vok and Basalt 0.12.0 are level (under 2% apart), with Vok ahead on first-token latency and power; both are well ahead of seppia and Strata. On a Mac, start with Splash or oMLX. On data-center GPUs, use vLLM or SGLang.

## What is inside the model

The name says 35B, but the file holds about 57 billion weights. They have three jobs:

| Part | Weights | Where it works |
| --- | ---: | --- |
| Main model: 40 layers, 256 experts in each | 35 billion, about 3 billion used per token | GPU, or partly RAM |
| N-gram table | about 20 billion | RAM or SSD |
| MTP drafter: guesses the next tokens | about 2 billion | GPU |

Three design choices decide how it runs on your computer.

**Few experts per token.** Each layer has 256 experts. A token uses 8 of them and one shared expert. This is why the model is fast for its size, and why a small GPU can keep the busiest experts and leave the others in RAM.

**Short chat memory.** Of the 40 layers, 30 are Gated DeltaNet layers: they keep a state of fixed size, however long the chat is. Only 10 layers, with Qwen Sparse Attention, keep keys and values (the KV cache) for every token. A long chat therefore costs much less memory than with a normal model of this size.

**A table that needs no GPU.** The n-gram table is a very large list of small rows. It has 160 million rows of 128 numbers, and the last two and last three tokens decide which rows are read. Each token reads just **16 rows**: 8 for the last two tokens and 8 for the last three.

```text
the last 2 and 3 tokens of your text
        |
        v
n-gram table, 6 to 41 GB
in RAM (steady) or on SSD (saves RAM)
        |
        v
16 small rows
        |
        v
layer 2 of the model, on the GPU
```

Sixteen rows of 128 numbers are about 4 KB at 16 bits, and about 1 KB at 4 bits. That is why the table can stay out of GPU memory at almost no cost. There is one catch: the reads are small and random. An NVMe SSD handles them; a hard disk does not. The authors of NInfer-all measured 322 tokens per second with a table not yet read from a slow drive, and 655 once its rows were in memory ([their test](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html)).

**Our advice:** keep the table in RAM if you have the RAM. Vok always does. Leave it on the SSD if RAM is short; Basalt and llama.cpp can do that.

## How much memory you need

### Weights

Sizes on disk of common packages. The n-gram table is included unless we say otherwise.

| Package | Format | Size |
| --- | --- | ---: |
| [Qwen original](https://huggingface.co/Qwen/Qwen4-35B-A3B) | BF16 (16-bit) | 113.6 GB |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 8-bit | 60.2 GB |
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 4-bit experts, 8-bit table | 46.9 GB |
| [Vok `fp8`](https://huggingface.co/vok-sh/Qwen4-35B-A3B-Vok-NV4/tree/fp8) | 8-bit | 49.8 GB |
| [Vok `fp4`](https://huggingface.co/vok-sh/Qwen4-35B-A3B-Vok-NV4) | 4-bit experts, 4-bit table | 35.3 GB |
| [Basalt NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 4-bit experts, 4-bit table | 34.4 GB |
| [Vok `cb3`](https://huggingface.co/vok-sh/Qwen4-35B-A3B-Vok-NV4/tree/cb3) | 3-bit experts, 2-bit table | 23.3 GB |
| [Strata Ultra / Balanced / Compact](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | mixed, **without** the table | 28.1 / 22.6 / 11.5 GB |

For GGUF files, Unsloth gives this need for RAM and GPU memory **together**, with the table on the SSD:

| Bits | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Memory (GB) | 10–11 | 12–16 | 17–19 | 21–25 | 26–28 | 29–31 | 41 |

### What you lose with fewer bits

Unsloth tested its own files against the 16-bit model ([source](https://unsloth.ai/docs/models/qwen4), December 28). "Same first choice" is how often the small model prefers the same next token.

| File | Accuracy in their test | Same first choice |
| --- | ---: | ---: |
| BF16 | 95.3% | 100% |
| UD-Q8_K_XL | 94.8% | 95.5% |
| UD-Q6_K_XL | 94.9% | 94.5% |
| UD-Q4_K_XL | 95.0% | 93.2% |
| UD-IQ4_XS | 95.2% | 91.8% |
| UD-Q3_K_XL | 94.0% | 91.4% |
| UD-IQ2_XS | 93.8% | 85.4% |
| UD-IQ1_S | 89.6% | 80.1% |

In that test, accuracy is flat from 8 bits down to 4, and 1 bit clearly hurts.

Other makers publish only the second kind of number, the agreement with the original model. That is not a share of right answers, and each maker uses other texts, so do not rank them by it: Basalt reports 93.67% for its NVFP4 package (about 205,000 tokens), and Strata 89.3%, 96.8% and 97.6% for Compact, Balanced and Ultra (36 prompts).

**What Vok has not published:** an independent quality test of its 4-bit package against the 16-bit model. What we can show is smaller: since December 23 the package passes 57 to 59 of a user's 59 coding tests, against 31 to 35 before.

### Chat memory (KV cache)

Basalt's documentation gives 11.8 KB per token for this model at 8 bits, and 7.0 KB for NVFP4. From that:

| Context of one chat | 8-bit KV | NVFP4 KV |
| --- | ---: | ---: |
| 32,768 tokens | about 0.4 GB | about 0.2 GB |
| 131,072 tokens | about 1.5 GB | about 0.9 GB |
| 262,144 tokens | about 3.1 GB | about 1.8 GB |
| 1,048,576 tokens | about 12.4 GB | about 7.3 GB |

Multiply by the number of chats that are full at the same time. Other engines differ a little, because they store the search index of the attention layers in different formats.

## The engines compared

Versions are the newest on January 1, 2027.

| Engine | Runs on | Best at | Weak point |
| --- | --- | --- | --- |
| **[Vok](https://github.com/vok-sh/vok)** 0.6.7 | NVIDIA, AMD, Apple | Several users or agents on one GPU; low first-token latency; one program without Python | Own weight format; no Intel GPUs; few public AMD and Mac runs |
| **[Basalt](https://github.com/jesdga95/basalt)** 0.12.0 | NVIDIA RTX 50 and other Blackwell | 1 to 4 users on an RTX 50 card (above all JSON); level with Vok at 32 users; very long contexts | Needs an NVIDIA Blackwell main GPU; needs a Python environment (`uv`) or Docker |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** b13849 | Almost everything, also CPU only | Widest choice of hardware and files | Slower than the specialised engines on NVIDIA |
| **[Unsloth](https://unsloth.ai/docs/models/qwen4)** | Windows, Linux, macOS | Easy app on top of llama.cpp; expert cache for small GPUs | Its build differs from plain llama.cpp |
| **[Strata](https://github.com/Niko1221/Strata)** 0.2.47 | NVIDIA, AMD, Intel, Apple | Small GPUs from 6 GB; desktop app | Slower with many users in our test |
| **[seppia](https://github.com/sfumato-ai/seppia)** 0.8.7 | NVIDIA RTX 30, 40, 50 | One user on 24 GB cards; code; quick first token | BUSL licence: paid from $1M of revenue or funding, and for hosted APIs |
| **[NInfer](https://github.com/Neroued/ninfer)** and **[NInfer-all](https://github.com/iamwavecut/ninfer-all)** | RTX 5090 and DGX Spark; NInfer-all: NVIDIA from Pascal on | NInfer-all: old NVIDIA cards, very low-bit files | NInfer must be built and the model converted by hand |
| **[vLLM](https://github.com/vllm-project/vllm)** 0.36.0 | NVIDIA, AMD, Intel, Ascend | Data-center GPUs, many users, many servers | Heavy to install; its FP8 recipe needs a 48 GB GPU |
| **[SGLang](https://github.com/sgl-project/sglang)** 1.0.1 | NVIDIA, AMD, others | The same, plus a tested RTX 5090 recipe | Same; many flags |
| **[oMLX](https://github.com/jundot/omlx)** 0.8.9 | Apple Silicon | Mac menu-bar app, long chats, several models | Mac only |
| **[Splash](https://github.com/incoai/splash)** 1.9.3 | Apple Silicon | Coding agents on one Mac | Mac only; the app needs an M3 or newer and macOS 26.4 |
| **[LM Studio](https://lmstudio.ai/models/qwen/qwen4-35b-a3b)**, **[Ollama](https://ollama.com/library/qwen4)** | Windows, Linux, macOS | The easiest start | Fewer controls for speed |

Some of these share an engine: Unsloth and LM Studio build on llama.cpp, and LM Studio can also use Splash.

### What Vok does well

- **Many chats at once.** In our RTX 5090 tests, Vok 0.6.8 pre-release is level with Basalt 0.12.0 at 8 and 32 users (under 2% apart) and 5% ahead at 16 users. Its first token came after 103 ms with 32 users: quicker than seppia (114 ms) and Basalt 0.12.0 (325 ms), at 487 W against Basalt's 550 W.
- **One program.** No Python, no PyTorch, no container. It serves the OpenAI and Anthropic APIs, MCP, a chat page and a live monitor page.
- **Three GPU families.** The same command works on NVIDIA, AMD and Apple.
- **It adapts to the memory you have.** What does not fit on the GPU goes to RAM, instead of a failed start.
- **Open.** Engine, GPU kernels and weights are Apache-2.0. It needs no account and sends no usage data. Apart from downloads, its only online call is a version check, which you can switch off.

### Hardware that Vok runs on

Full compatibility list is in the [Vok README](https://github.com/vok-sh/vok#readme) and public runs are on [VokBench](/llm):

- **RTX 40 (NVIDIA):** RTX 4090 is measured on [VokBench](/gpus/nvidia-geforce-rtx-4090); RTX 4060 Laptop is measured internally (no current public run); RTX 4070 Ti SUPER and RTX 4080 are in our daily use (no public run); RTX 4060 and RTX 4070 are untested.
- **Other NVIDIA:** RTX 5090, RTX PRO 6000 and H100 are measured on [VokBench](/llm); RTX 3090 is measured in the table below (no public run yet); RTX 5080 and GTX 1080 Ti are user-reported on VokBench; RTX 5060 Ti, RTX 3080 Ti, RTX 3060, A10 and DGX Spark are user-reported elsewhere; RTX 5070, RTX 3070, RTX 20, A100 and H200 are untested.
- **AMD:** Strix Halo is measured on [VokBench](/llm); RX 9070 XT and RX 6800 are user-reported on [VokBench](/llm); **RX 7000 (including RX 7900 XTX), RX 9070 and MI300X are untested.** AMD requires ROCm on Linux or the HIP SDK on Windows.
- **Mac (Apple silicon):** M5 Pro is measured internally (no current public run) and M4 Pro is user-reported elsewhere. **No public Mac run exists on VokBench yet**, and **M1–M3 and all other M4/M5 chips are untested.** Intel Macs use the CPU only.
- **Not yet:** Intel Arc ([follow the issue](https://github.com/vok-sh/vok/issues/14)) and Windows on ARM. Alpine Linux uses the CPU only.

This list is about the engine. The model also needs enough memory.

### Vok or Basalt?

On an RTX 5090, Vok and Basalt are the two fastest engines in our suite. They make different trade-offs:

- **Hardware:** Basalt needs an NVIDIA Blackwell main GPU — RTX 50, DGX Spark or RTX Spark ([Basalt README](https://github.com/jesdga95/basalt#readme)). Vok also runs on NVIDIA RTX 40 and RTX 30, AMD Radeon and Strix Halo, and Apple silicon ([Vok README](https://github.com/vok-sh/vok#readme)).
- **Speed on RTX 5090:** With 1 to 4 users, Basalt 0.12.0 is faster in chat, prose, code and JSON, and faster at reading a 22K-token prompt. At 32 users the two are level (under 2% apart), while Vok 0.6.8 pre-release returns the first token sooner (103 ms vs 325 ms), reads a 2.8K prompt faster, and draws less power (487 W vs 550 W).
- **Install:** Basalt installs from a release archive into a Python environment with `uv` (plus CUDA 13 cuBLAS on native installs), or with Docker ([Basalt README](https://github.com/jesdga95/basalt#readme), [install guide](https://github.com/jesdga95/basalt/blob/main/docs/install.md)). Vok is one download with no Python, PyTorch or container ([Vok README](https://github.com/vok-sh/vok#readme)).
- **Other strengths:** Basalt can leave the n-gram table on the SSD to save RAM, supports 1-million-token contexts with 4-bit NVFP4 KV cache (7.0 KB/token) and long video inputs, and runs on Arm64 Blackwell machines such as DGX Spark and RTX Spark ([Basalt README](https://github.com/jesdga95/basalt#readme), [Qwen4 guide](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md)). Vok also makes images, video and speech in the same program (`vok ai image`, `vok ai video`, `vok ai speak`) ([Vok README](https://github.com/vok-sh/vok#readme)).
- **Licence and APIs:** Both are open source — Basalt under [MIT](https://github.com/jesdga95/basalt/blob/main/LICENSE) and Vok under [Apache-2.0](https://github.com/vok-sh/vok/blob/main/LICENSE) — and both speak the OpenAI and Anthropic APIs ([Basalt README](https://github.com/jesdga95/basalt#readme), [Vok README](https://github.com/vok-sh/vok#readme)).

## Measured speed

### RTX 5090

All rows are verified runs of the standard VokBench suite, measured by us. Every number links to its run. Values are tokens per second; for several users it is the total of all of them. **Bold** is the best in the row, and values within 2% of the best are bold as a tie.

| Test | Vok 0.6.8 pre-release (Jan 1) | Vok 0.6.6 (Dec 29) | Basalt 0.12.0 (Dec 31) | seppia 0.8.6 (Dec 29) | Strata 0.2.39 (Dec 23) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One user, chat | [601](/runs/run-01a2cf1c5a2ac6ace97e) | [541](/runs/lab-q4-5090-20261229-vok-solo-conv) | [**613**](/runs/run-01a2cf1606772a7abb1b) | [535](/runs/lab-q4-5090-20261229-seppia-solo-conv) | [440](/runs/lab-q4-5090-20261223-strata-solo-conv) |
| One user, prose | [580](/runs/run-01a2cf1c5a2c8e838d76) | [558](/runs/lab-q4-5090-20261229-vok-solo-prose) | [**693**](/runs/run-01a2cf16067bda6ab14e) | [558](/runs/lab-q4-5090-20261229-seppia-solo-prose) | [451](/runs/lab-q4-5090-20261223-strata-solo-prose) |
| One user, code | [846](/runs/run-01a2cf1c5a2dccf210b8) | [895](/runs/lab-q4-5090-20261229-vok-solo-code) | [**965**](/runs/run-01a2cf16067c684133e6) | [**958**](/runs/lab-q4-5090-20261229-seppia-solo-code) | [548](/runs/lab-q4-5090-20261223-strata-solo-code) |
| One user, JSON | [795](/runs/run-01a2cf1c5a2f40f8bab8) | [829](/runs/lab-q4-5090-20261229-vok-solo-json) | [**1,157**](/runs/run-01a2cf16067eb4249778) | [831](/runs/lab-q4-5090-20261229-seppia-solo-json) | [693](/runs/lab-q4-5090-20261223-strata-solo-json) |
| 4 users | [1,122](/runs/run-01a2cf1c5a335658603a) | [1,078](/runs/lab-q4-5090-20261229-vok-parallel-4x) | [**1,178**](/runs/run-01a2cf160681241611bd) | [1,009](/runs/lab-q4-5090-20261229-seppia-parallel-4x) | [570](/runs/lab-q4-5090-20261223-strata-parallel-4x) |
| 8 users | [**1,645**](/runs/run-01a2cf1c5a35b93ad5c1) | [1,610](/runs/lab-q4-5090-20261229-vok-parallel-8x) | [**1,677**](/runs/run-01a2cf160682b4a23145) | [1,455](/runs/lab-q4-5090-20261229-seppia-parallel-8x) | [676](/runs/lab-q4-5090-20261223-strata-parallel-8x) |
| 16 users | [**2,463**](/runs/run-01a2cf1c5a3663d78fd3) | [2,359](/runs/lab-q4-5090-20261229-vok-parallel-16x) | [2,354](/runs/run-01a2cf1606835e88552d) | [1,836](/runs/lab-q4-5090-20261229-seppia-parallel-16x) | [999](/runs/lab-q4-5090-20261223-strata-parallel-16x) |
| 32 users | [**3,479**](/runs/run-01a2cf1c5a37ba0dab04) | [**3,508**](/runs/lab-q4-5090-20261229-vok-parallel-32x) | [**3,418**](/runs/run-01a2cf160684ce235f24) | [2,324](/runs/lab-q4-5090-20261229-seppia-parallel-32x) | [1,047](/runs/lab-q4-5090-20261223-strata-parallel-32x) |
| Reading 2.8K tokens | [**29,742**](/runs/run-01a2cf1c5a303447957e) | [**29,742**](/runs/lab-q4-5090-20261229-vok-prefill-2k) | [24,052](/runs/run-01a2cf16067fc1ccc6e1) | [25,146](/runs/lab-q4-5090-20261229-seppia-prefill-2k) | [12,026](/runs/lab-q4-5090-20261223-strata-prefill-2k) |
| Reading 22K tokens | [32,580](/runs/run-01a2cf1c5a313cd29c4b) | [32,419](/runs/lab-q4-5090-20261229-vok-prefill-16k) | [**36,841**](/runs/run-01a2cf1606804059934f) | [26,352](/runs/lab-q4-5090-20261229-seppia-prefill-16k) | [18,108](/runs/lab-q4-5090-20261223-strata-prefill-16k) |

What this shows:

- **1 to 4 users: Basalt 0.12.0 is faster.** It leads chat (613 vs 601), prose (693 vs 580), JSON (1,157 vs 795) and 4 users (1,178 vs 1,122), and ties with seppia 0.8.6 in code (965 vs 958).
- **8 and 16 users:** at 8 users Basalt 0.12.0 and Vok 0.6.8 pre-release are level (1,677 vs 1,645, under 2%). At 16 users Vok 0.6.8 pre-release is 5% ahead (2,463 vs 2,354).
- **32 users: Vok and Basalt 0.12.0 are level** (under 2% apart: 3,479 vs 3,418, with Vok 0.6.6 at 3,508). Both are well ahead of seppia (2,324) and Strata (1,047). Vok returns the first token sooner (103 ms vs 325 ms) and draws less power (487 W vs 550 W).
- **Reading a prompt:** Vok leads at 2.8K tokens (29,742 vs 24,052); Basalt 0.12.0 leads at 22K tokens (36,841 vs 32,580).

```text
32 users, RTX 5090, tokens/s in total

Vok 0.6.8 pre-release
██████████████████████████ 3,479
Basalt 0.12.0
█████████████████████████▌ 3,418
seppia 0.8.6
█████████████████▍ 2,324
Strata 0.2.39
███████▊ 1,047
```

**Read these conditions before you quote a number:**

- **Prompts:** about 60 tokens each, all different, temperature 0. One user gets 384 output tokens; with several users, each gets 256. The "Reading" rows time one prompt of 2,766 or 22,399 tokens. In the long one, Vok already had 2,688 tokens in its cache and the others had none; the speed counts only the tokens that were read.
- **Drafter:** DFlash 2 in every engine; seppia adds its suffix lookup. **KV cache:** 8-bit in every engine.
- **Weights:** not the same files. Vok and Basalt use NVFP4, seppia `UD-IQ4_XS`, Strata a `Q4_K_S` file. For an RTX 5090, seppia's makers recommend NVFP4 or FP8 instead, so our seppia column may not show its best.
- **Power:** Vok 0.6.8 pre-release and Basalt 0.12.0 were measured on the same rented RTX 5090 without a 400 W cap. At 32 users Vok drew 487 W (7.1 tokens per second per watt) and Basalt drew 550 W (6.2 tokens per second per watt). Strata 0.2.39 is from an earlier day when the card was limited to 400 W.
- **Dates:** Vok 0.6.8 pre-release (`0b74fe8fd5`) was measured on January 1, 2027, Basalt 0.12.0 on December 31, 2026, Vok 0.6.6 and seppia 0.8.6 on December 29, and Strata 0.2.39 on December 23. seppia and Strata have newer versions that we have not measured.
- **Installable release vs pre-release:** What you can install today is **Vok 0.6.7** (released December 31, 2026; [release notes](https://github.com/vok-sh/vok/releases/tag/v0.6.7)). Vok 0.6.7 has no full verified RTX 5090 row of its own on VokBench yet (only 1-slot MTP pre-release runs exist), so the table shows **Vok 0.6.6** (the prior release) alongside **Vok 0.6.8 pre-release** (a build of `main`, commit `0b74fe8fd5`).
- **Repeats:** Vok 0.6.8 pre-release is the lower-sum run of two complete runs (both gave 3,479 tok/s at 32 users). Basalt 0.12.0 is the middle-sum run of three complete runs (3,418, 3,345 and 3,408 tok/s at 32 users). The other columns are the middle value of three or five runs for each test. Runs differ by several percent, so do not read much into small gaps.
- **Corrected on December 31:** an earlier version of this page left out the 32-user run of Vok 0.6.6 and said that it used only code prompts. That was wrong. It used the same mixed prompts as the rest.

**Why llama.cpp is not in the 32-user table yet:** VokBench has verified 1-user `llama.cpp b13850` runs with the MTP drafter on RTX 5090 ([chat 299](/runs/run-01a2cafb25e55fc18b7b), [prose 310](/runs/run-01a2cafb25e94cc66ce8), [code 349](/runs/run-01a2cafb25ee92a66855), [JSON 390](/runs/run-01a2cafb25f266dc9e26), [2.8K reading 8,026](/runs/run-01a2cafb25f6b5868c61), [22K reading 9,324](/runs/run-01a2cafb25f9976451b6)), but no verified 32-user run yet. The only 32-user `parallel-32x` `llama.cpp` run on VokBench is an unverified `b13807` run **without a drafter** ([1,151 tok/s](/runs/run-01a2c3e333292714c067); plus an earlier `b13047` `parallel-32x-h2h` run at [1,290 tok/s](/runs/seed-lc-q4-5090-h2h-c32), also without a drafter). Comparing an undrafted `llama.cpp` run against Vok with DFlash 2 is not apples-to-apples, so we leave `llama.cpp` out of the main 32-user table until a drafted, verified run is published. We also have no verified RTX 5090 suite run for vLLM, SGLang or NInfer yet; that is a gap in our data, not a verdict on them.

### RTX 4090

Vok only: VokBench has no verified run of the same suite for another engine on this card yet. Measured on a rented machine with a 450 W limit.

| Test | 0.6.7 pre-release, 4 slots, 8-bit KV | 0.6.7 pre-release, 32 slots, 4-bit KV | 0.6.6, 32 slots, 4-bit KV, no drafter |
| --- | ---: | ---: | ---: |
| One user, chat | [325](/runs/run-01a2ca8be05081bbe4f0) | [342](/runs/run-01a2ca611b6854314bde) | [210](/runs/run-01a2ca72b29ed859b1b1) |
| One user, prose | [367](/runs/run-01a2ca8be05499210918) | [370](/runs/run-01a2ca611b6a9ae3e96e) | [211](/runs/run-01a2ca72b2a0c07d6f47) |
| One user, code | [548](/runs/run-01a2ca8be056709b7d35) | [518](/runs/run-01a2ca611b6ced5ef1d9) | [211](/runs/run-01a2ca72b2a316f6d78c) |
| One user, JSON | [628](/runs/run-01a2ca8be059919259f1) | [528](/runs/run-01a2ca611b6e2f5b132c) | [211](/runs/run-01a2ca72b2a532993014) |
| 4 users | [611](/runs/run-01a2ca8be06060c8148e) | [601](/runs/run-01a2ca611b73753bc88e) | [561](/runs/run-01a2ca72b2aaf2f1f441) |
| 8 users | – | [862](/runs/run-01a2ca611b74bd39b089) | [831](/runs/run-01a2ca72b2acbaec766e) |
| 16 users | – | [1,109](/runs/run-01a2ca611b764360d46f) | [1,074](/runs/run-01a2ca72b2af0c38467c) |
| 32 users | – | [1,819](/runs/run-01a2ca611b7801afc155) | [1,497](/runs/run-01a2ca72b2b132492c2c) |

The first column is the normal command for a 24 GB card. The other two are the setup for many users, without pictures. The last two differ in version **and** drafter, so the gap is not the gain of the new version.

**seppia is probably faster here for a few users.** Its [README](https://github.com/sfumato-ai/seppia) reports, on an RTX 4090 with `UD-IQ4_XS`, 708 tokens per second for one user, 873 for 4 and 1,196 for 8. The makers of NInfer-all report [363 to 421](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html) for one user with the same file. All used other prompts than we did, so test with your own.

### RTX 3090, 4090 and 5090

Same model (`Qwen4-35B-A3B`), same suite, measured across three consumer GPUs at 1, 4, 8, 16 and 32 concurrent users.

**Where Vok loses:** seppia is faster for 1, 8 and 16 users on the RTX 4090, and for 1 to 16 users on the RTX 3090. Basalt is faster for 1 to 4 users on the RTX 5090. Vok is ahead at 32 users on the RTX 4090 (14%) and RTX 3090 (7%), and at 4 users on the RTX 4090 (6%).

**RTX 5090, a second comparison on the evening of January 1:** on another rented card, with long sampled answers (temperature 0.6, up to 1,024 tokens) and the engines run in turn, a newer Vok development build and Basalt 0.12.0 were level at 32 users (3,416 and 3,423). Basalt was ahead at every other count: 827 to 768 for 1 user, 1,484 to 988 for 4, 2,030 to 1,452 for 8, 2,946 to 2,400 for 16, 3,361 to 3,210 for 64 and 3,317 to 3,220 for 128. So the small Vok leads for 16 users in the table below depend on the prompts.

One user is the chat test. Each RTX 3090 and RTX 4090 number is the median of three rounds on a rented card on January 1, 2027; these rounds are not on VokBench yet, so they have no run link. Basalt does not start on these two cards, and vLLM ran out of memory.

| Card | Users | Vok | Fastest other engine | Other engines measured |
| --- | ---: | ---: | ---: | --- |
| RTX 3090 | 1 | 250 | seppia 0.8.7: **310** | llama.cpp: 132 |
| RTX 3090 | 4 | 432 | seppia 0.8.7: **475** | llama.cpp: 247 |
| RTX 3090 | 8 | 584 | seppia 0.8.7: **726** | llama.cpp: 340 |
| RTX 3090 | 16 | 756 | seppia 0.8.7: **993** | llama.cpp: 443 |
| RTX 3090 | 32 | **1,347** | seppia 0.8.7: 1,260 | llama.cpp: 514 |
| RTX 4090 | 1 | 307 | seppia 0.8.7: **411** | llama.cpp: 156 |
| RTX 4090 | 4 | **602** | seppia 0.8.7: 567 | llama.cpp: 293 |
| RTX 4090 | 8 | 791 | seppia 0.8.7: **928** | llama.cpp: 420 |
| RTX 4090 | 16 | 1,230 | seppia 0.8.7: **1,270** | llama.cpp: 520 |
| RTX 4090 | 32 | **1,849** | seppia 0.8.7: 1,620 | llama.cpp: 609 |
| RTX 5090 | 1 | [601](/runs/run-01a2cf1c5a2ac6ace97e) | Basalt 0.12.0: [**613**](/runs/run-01a2cf1606772a7abb1b) | seppia 0.8.6: [535](/runs/lab-q4-5090-20261229-seppia-solo-conv) · Strata 0.2.39: [440](/runs/lab-q4-5090-20261223-strata-solo-conv) |
| RTX 5090 | 4 | [1,122](/runs/run-01a2cf1c5a335658603a) | Basalt 0.12.0: [**1,178**](/runs/run-01a2cf160681241611bd) | seppia 0.8.6: [1,009](/runs/lab-q4-5090-20261229-seppia-parallel-4x) · Strata 0.2.39: [570](/runs/lab-q4-5090-20261223-strata-parallel-4x) |
| RTX 5090 | 8 | [**1,645**](/runs/run-01a2cf1c5a35b93ad5c1) | Basalt 0.12.0: [**1,677**](/runs/run-01a2cf160682b4a23145) | seppia 0.8.6: [1,455](/runs/lab-q4-5090-20261229-seppia-parallel-8x) · Strata 0.2.39: [676](/runs/lab-q4-5090-20261223-strata-parallel-8x) |
| RTX 5090 | 16 | [**2,463**](/runs/run-01a2cf1c5a3663d78fd3) | Basalt 0.12.0: [2,354](/runs/run-01a2cf1606835e88552d) | seppia 0.8.6: [1,836](/runs/lab-q4-5090-20261229-seppia-parallel-16x) · Strata 0.2.39: [999](/runs/lab-q4-5090-20261223-strata-parallel-16x) |
| RTX 5090 | 32 | [**3,479**](/runs/run-01a2cf1c5a37ba0dab04) | Basalt 0.12.0: [**3,418**](/runs/run-01a2cf160684ce235f24) | seppia 0.8.6: [2,324](/runs/lab-q4-5090-20261229-seppia-parallel-32x) · Strata 0.2.39: [1,047](/runs/lab-q4-5090-20261223-strata-parallel-32x) |

**Engine versions, quantizations, drafters and full commands:**

| Engine | Version | Quantization | Drafter | Full command |
| --- | --- | --- | --- | --- |
| Vok | 0.6.8 pre-release (RTX 4090 and RTX 3090 with 1 to 16 users: `e254958de2`; RTX 3090 with 32 users: `2411436d39`) | NVFP4 (`Qwen4-35B-A3B-Vok-NV4`) | DFlash 2 (RTX 3090 with 32 users: off) | `vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 32 --context 32768 --kv 4 --no-vision --rows 1024` (RTX 3090 with 32 users: `--rows 512 --drafts 0`) |
| Basalt | 0.12.0 | NVFP4 (`Qwen4-35B-A3B-NVFP4.basalt`) | DFlash 2 (on) | `bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 32768 --max-running 32 --ple-io ram` |
| seppia | 0.8.7 | `UD-IQ4_XS` | the faster of two settings in each row: DFlash 2, or none | `seppia serve Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --quant kv=seal4 --drafter none --ctx 32768 --no-vision --max-batch 32`, or `--quant kv=int8 --drafter hybrid --drafter-path DFLASH2 --max-batch 16` |
| llama.cpp | b13879 | `UD-IQ4_XS` | none | `llama-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --no-mmproj --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --reasoning off -ngl 99 -fa on -kvu -np 32 -c 65536 -ctk q8_0 -ctv q8_0 -ub 1024` |

### What other makers report

Their hardware, their prompts, their numbers:

| Engine | Setup | Tokens per second |
| --- | --- | --- |
| Basalt | RTX 5090 at 400 W, JSON-like output of 4,096 tokens | 1,032 for one request, 2,388 for 4, 3,458 for 8, 5,585 for 32 ([model card](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)) |
| Basalt | The same GPU, one user | 469 in conversation, 346 in prose (same page) |
| seppia | RTX 5090, NVFP4 | 848 for one user, 1,056 for 4, 1,566 for 8 ([README](https://github.com/sfumato-ai/seppia)) |
| NInfer-all | RTX 5090, one user | 545 to 598 with `UD-IQ4_XS`, up to 711 with a 2-bit file ([comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html)) |
| vLLM | One H200, BF16, MTP | about 330 for one request, about 2,660 for 64 ([Hugging Face](https://huggingface.co/blog/qwen4), Dec 4) |
| SGLang | One H200, BF16, MTP | about 260 for one request, about 2,180 for 64 (same post) |
| SGLang | RTX PRO 6000, NVFP4 | 320 for 1 request, 1,757 for 32 ([cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)) |
| llama.cpp | RTX 5090, with MTP | 205 to 224, against 169 to 175 without ([Unsloth](https://unsloth.ai/docs/models/qwen4), Dec 28). The same page says 400+ for its desktop app, without details |
| llama.cpp, Unsloth build | Expert cache on 24 / 16 / 8 GB | 131–138 / 127 / 95 (same page) |
| Splash | M5 Max / M5 Pro, code | 328 / 222 ([Splash](https://github.com/incoai/splash/blob/main/docs/performance.md)); prose is slower, 106 on the M5 Pro |
| Splash | M5 Max / M5 Pro, 4 requests | 606 / 401 in total (same page) |
| Splash | M6 with 24 GB, short chats | 57 to 72 (same page) |
| oMLX | M5 Max, code, 4 requests | 349 in total ([0.8.9 notes](https://github.com/jundot/omlx/releases/tag/v0.8.9)) |

## Install and run

### Vok

Install it on Linux or macOS:

```sh
curl -fsSL https://vok.sh/install | sh -s -- --profile ai
```

On Windows x64, in PowerShell:

```powershell
$env:VOK_INSTALL_PROFILE='ai'; irm https://vok.sh/install.ps1 | iex
```

Then start the model. The first start downloads 35.3 GB.

```sh
# One user: no flags. Vok fits itself to the free memory (4 chats)
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4

# 16 GB GPU, 32 GB RAM
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 32 --kv 4

# 24 GB GPU
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 4 --kv 8

# 24 GB GPU, a team of more than 4, no pictures
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 32 --context 32768 --kv 4 --no-vision --rows 512

# 32 GB GPU, many users
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 32 --context 32768 --kv 8

# Two 16 GB GPUs
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --device gpu:0,1 --slots 16 --reserve 1G

# Mac with 48 GB or more
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 4 --context 32768

# AMD Strix Halo
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 8 --context 8192 --kv 8

# 8 or 12 GB GPU, 32 GB RAM (about 28 GB free): slower
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 2 --context 8192 --kv 4 --rows 512

# 12 to 16 GB GPU with only 16 to 24 GB RAM: 3-bit, lower quality
vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4:cb3

# 8 to 12 GB GPU: a smaller model that fits
vok serve vok-sh/Qwen3.5-9B-Vok-Q4 --slots 4 --context 65536 --kv 4 --rows 512
```

When it says `ready`, open `http://127.0.0.1:8000/` to chat, or `/monitor` to see speed and memory. Or send a request (in PowerShell, use the chat page, because this syntax is for Linux and macOS):

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"vok-sh/Qwen4-35B-A3B-Vok-NV4","messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

To use it from Claude Code: `vok connect claude --url http://127.0.0.1:8000 --write --verify`. This changes Claude Code's settings file.

Vok's package works only in Vok. The other engines below need their own files.

### Basalt

You need an RTX 50 card or another Blackwell GPU, driver R580 or newer, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Download the [release archive](https://github.com/jesdga95/basalt/releases/latest), extract it, and run this in its folder:

```sh
uv sync
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt \
  Qwen4-35B-A3B-NVFP4.basalt --local-dir models
bin/basalt serve models/Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 262144
```

Set `--max-context` yourself, because the default is only 8,192 tokens. One request runs at a time unless you add `--max-running N` (up to 64). Add `--ple-io ram` to hold the n-gram table in RAM, and `--vision dynamic` for pictures. The server answers at `http://127.0.0.1:8080`. If a library is missing, see its [install guide](https://github.com/jesdga95/basalt/blob/main/docs/install.md).

### llama.cpp

Use a build from December 8 or later. Support began on December 3, and more Qwen4 changes came in the days after. In Windows PowerShell, write the command on one line, without the `\` signs.

```sh
llama-server -hf unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

- The second line leaves the n-gram table on the SSD.
- The third line turns on the MTP drafter. Unsloth recommends 2 draft tokens and measured about 1.3 times the speed.
- On a 24 GB card, use `UD-IQ4_XS` in place of `UD-Q4_K_XL`. On 16 GB, Unsloth suggests `UD-IQ2_S`.

### Unsloth, LM Studio and Ollama

**Unsloth** has a desktop app and a command. It sets the sampling values for you:

```sh
curl -fsSL https://unsloth.ai/install.sh | sh
unsloth run --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL
```

On Windows, install it with `irm https://unsloth.ai/install.ps1 | iex`.

**LM Studio:** search for `qwen4-35b-a3b` in the app. Its [model page](https://lmstudio.ai/models/qwen/qwen4-35b-a3b) asks for at least 22 GB of system memory. Thinking has a switch in the app.

**Ollama:** the download is 37 GB.

```sh
ollama run qwen4:35b-a3b
```

### Strata

Download the desktop app from its [releases](https://github.com/Niko1221/Strata/releases/latest), or on Windows run `winget install Niko1221.Strata`. In the terminal on Linux and macOS:

```sh
curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
strata launch
```

`strata launch` asks which model you want. Choose Compact for 12 GB, Balanced for 24 GB and Ultra for 32 GB of GPU memory. Every pack starts on a 6 GB GPU or a 16 GB Mac, more slowly.

### NInfer and NInfer-all

[NInfer](https://github.com/Neroued/ninfer) has no ready package. You build it for the RTX 5090 or the DGX Spark, convert the model, and start it from a configuration file; its README has the steps.

[NInfer-all](https://github.com/iamwavecut/ninfer-all) is a separate project that also supports old NVIDIA cards, with Docker images and packages for Linux and Windows. Its [chooser](https://iamwavecut.github.io/ninfer-all/docs/choose.html) picks a file for your card.

### Mac: Splash and oMLX

```sh
brew install incoai/tap/splash
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

On a 24 GB Mac, keep 22 GB of the disk free for long chats, and expect far less speed than on an M5 Max.

oMLX is a menu-bar app. Download the model in its window, then use `http://localhost:8000/v1`:

```sh
brew install --cask omlx
```

It needs macOS 15 or newer.

### vLLM and SGLang

This is the vLLM command from the [Hugging Face launch post](https://huggingface.co/blog/qwen4). It serves the 16-bit model on one H200:

```sh
docker run --gpus all --shm-size 16g -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_TOKEN \
  vllm/vllm-openai:qwen4 \
  --model Qwen/Qwen4-35B-A3B \
  --trust-remote-code \
  --max-model-len auto \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2, "index_share_for_mtp_iteration": true}'
```

For a smaller GPU, use `Qwen/Qwen4-35B-A3B-FP8`. The [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) counts 39.7 GB of GPU memory for its weights and 20.5 GB of RAM for the table, before the KV cache. It lists 48 GB as the minimum.

For SGLang, the [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) builds the command for your GPU. On an RTX 5090 it uses `RadixArk/Qwen4-35B-A3B-NVFP4` with `--ple-offload-embedding`, and about 25 GB of free RAM. Its 16 GB recipe is experimental: it was tested on a larger card only.

## Settings that matter

### Sampling

These are Qwen's own values:

| | Thinking | Not thinking |
| --- | ---: | ---: |
| Temperature | 1.0 | 0.7 |
| Top-p | 0.95 | 0.80 |
| Top-k | 20 | 20 |
| Min-p | 0 | 0 |
| Presence penalty | 0 | 1.5 |

In Vok, a presence penalty switches the drafter off for that request, so it is slower. If speed matters more in non-thinking mode, leave the penalty at 0 and check that answers do not repeat.

### Thinking

`reasoning_effort` takes `xhigh`, `high` (the default), `low` and `off`. Send it with the request:

```json
{ "chat_template_kwargs": { "reasoning_effort": "low" } }
```

- vLLM's own `reasoning_effort` field expects `none` in place of `off`. Basalt also accepts `none`.
- Low effort is not always faster. Qwen warns that in long agent tasks it can cause more mistakes and retries, and so more tokens in total.
- Keep `preserve_thinking` on (the default) for agents, so the model still sees its earlier reasoning.
- Leave room. With thinking on, a small `max_tokens` can end before the answer starts.

### Context and slots

`--context` is the longest single chat. `--slots` is how many chats run at the same time. Both cost memory. An agent that reads code needs a long context and few slots; a chat service needs the reverse. Start with 32,768 tokens and raise it when you hit the limit.

### KV precision

8 bits is a good default. Go to 4 bits to fit more chats, and stay at 8 or 16 for long documents where details matter. In Vok, `--kv` takes 16, 8, 4 or 2, and `nv4` on RTX 50 cards. On an RTX 4090 with our earlier weights, 2-bit KV gave a perplexity of 5.942, against 5.733 at 16 bits (lower is better), so 2 bits has a real cost.

### Drafters

A drafter guesses several tokens and the model checks them in one step. Wrong guesses are thrown away, so quality does not drop. Text with a fixed form, such as code and JSON, gains the most.

| Drafter | From | In Vok |
| --- | --- | --- |
| DFlash 2 | [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Default, 409 MB |
| MTP | Qwen, inside the model | `--draft mtp`, 872 MB |
| None | | `--drafts 0` |

Turn it off to save memory, or to find out if it causes a fault. In Vok, `response_format`, penalties, `logit_bias` and `logprobs` also turn it off for that request.

### Pictures, video and tools

- **Pictures** work in most engines, but often need a flag or a file: `--vision dynamic` in Basalt, an `mmproj` file in llama.cpp. In Vok they are on; `--no-vision` saves the memory.
- **Video** in Vok needs `ffmpeg`, is sent as a base64 `data:` URL, and is read at 2 frames per second, 32 frames at most. For long videos Basalt is the better choice.
- **Tools** use the normal OpenAI `tools` field. vLLM and SGLang need the `qwen4` tool parser, as in the command above.

## Known faults and fixes

| What you see | Cause | What to do |
| --- | --- | --- |
| Only `/////` with Unsloth's expert cache | A bug in builds from `b13029-mix` | Update to `b13042-mix-589382b` or later ([issue](https://github.com/unslothai/unsloth/issues/22062)) |
| Nonsense from the first word, in every build | In one long report, damaged files of the right size | Compare the SHA-256 of your files with Hugging Face ([issue](https://github.com/unslothai/unsloth/issues/23140)) |
| Wrong text with llama.cpp on an RX 7600 XT (gfx1102) | A compiler fault in ROCm 7.2.1 | Use a build made with a newer ROCm compiler ([issue](https://github.com/ggml-org/llama.cpp/issues/34186)) |
| `/2026/08/20/` in a link becomes `/2026-08-20/` | The model itself, when it thinks. Open since December 26 | Turn thinking off for that step, or repair the link in your tool ([issue](https://github.com/QwenLM/Qwen4/issues/42)) |
| Reasoning in the answer with thinking off | The model itself, says Basalt's author | Use `low`, which has a separate reasoning field ([issue](https://github.com/jesdga95/basalt/issues/1394)) |
| Loops with 1-bit and small 2-bit files | Too few bits | Min-p 0.01 and presence penalty 1.5, or a larger file |
| MTP brings little speed | Files from before Qwen's MTP update of December 7 | Download the model again |
| Stray Chinese characters in other languages | The model | Vok removes them by default (`--script-guard`). In our 11 test prompts they appeared in 6 without it and in none with it |
| Vok: wrong first answers to short prompts | A bug in Vok 0.6.1 to 0.6.5 on NVIDIA | `vok upgrade` to 0.6.7 |
| Vok: wrong or repeating text when the model does not fit in GPU memory | A bug in Vok 0.6.2 on x86-64 PCs | `vok upgrade`; fixed in 0.6.3 |
| Vok: weak coding answers | The `fp4` package from before December 23 | Download it again |
| Out of memory | Too many slots, too much context | Close other GPU programs. Lower `--slots`, `--context` or `--kv`. Then try `--drafts 0 --no-vision` |
| First answers slow, later ones fast | The n-gram table is still being read from the SSD | Wait, or keep the table in RAM |

If Vok fails in another way, run `vok doctor` and `vok llm devices`, and [open an issue](https://github.com/vok-sh/vok/issues/new?template=bug.yml) with the output.

## One user or many

One user and many users are different problems, and the best engine can differ too.

**One user** feels the speed of one answer. The drafter matters most, and the KV cache can be 8 or 16 bits. On an RTX 5090, Vok, Basalt and seppia are all far faster than you can read. Choose by features, not by the last 10%.

**Many users** share the GPU. The total goes up, but each user gets less. This is the RTX 5090 with the Vok 0.6.8 pre-release build:

| Users | Total tokens/s | For each user |
| ---: | ---: | ---: |
| 1 | [601](/runs/run-01a2cf1c5a2ac6ace97e) | 601 |
| 4 | [1,122](/runs/run-01a2cf1c5a335658603a) | 280 |
| 8 | [1,645](/runs/run-01a2cf1c5a35b93ad5c1) | 206 |
| 16 | [2,463](/runs/run-01a2cf1c5a3663d78fd3) | 154 |
| 32 | [3,479](/runs/run-01a2cf1c5a37ba0dab04) | 109 |

**An agent counts as many users** when it starts helpers in parallel. Give it one slot for each helper. If there are fewer slots than requests, the others wait.

These tests use short prompts. Real agents send long ones, so also look at reading speed and at how well the engine reuses what it has already read.

## Serving in production

1. **Close the door.** Most engines listen without a password. In Vok, set `--api-key KEY` (or `VOK_AI_API_KEY`) before you use `--host 0.0.0.0`. For a team on a 24 GB card: `vok serve vok-sh/Qwen4-35B-A3B-Vok-NV4 --slots 32 --context 32768 --kv 4 --no-vision --rows 512 --host 0.0.0.0 --api-key KEY`.
2. **Put a proxy in front.** Use nginx or Caddy for HTTPS and rate limits. Vok has had no outside security audit, so do not put it directly on the internet.
3. **Fix the versions.** Write down the engine version and the revision of the weights. This month, updates changed both speed and answers.
4. **Watch it.** Vok has `/health` for checks and `/metrics` for Prometheus. vLLM and SGLang have similar pages.
5. **Test with your own prompts** before each update. Keep 50 real requests with known good answers.
6. **Plan for full slots.** Decide what happens to request number 33.
7. **Know when to move up.** For several servers, automatic failover, or 16-bit weights, vLLM and SGLang have more tools and more users in production than Vok.

## Measure it yourself

Do not trust our numbers, or anyone's. The VokBench client works with any server that speaks the OpenAI API, not only Vok:

```sh
# Start your engine first, then:
vok bench run ai/endpoint -- --url http://127.0.0.1:8000

# All tests, with 4, 8 and 32 users, without thinking
vok bench run ai/endpoint -- --url http://127.0.0.1:8000 \
  --suite full --concs 4,8,32 --no-thinking
```

To publish your result, run `vok bench login` once and add `--submit`.

For a fair comparison:

- Use the same prompts, output length, context and number of users.
- Note the weights, KV precision, drafter and power limit.
- Run it at least three times, each on a fresh server, and report the middle value.
- Do not compare a code test with a prose test. In the table above, the same engine on the same card differs by 22% to 72% between them.
- Check that the answers are right. A broken engine can be very fast.

All results are at [bench.vok.sh](/models/qwen4-35b-a3b). If a run looks wrong, each run page has a report form.

## FAQ

**Can I run it with 8 GB of GPU memory?**
Yes, if you have 32 GB of RAM. Most of the model then stays in RAM and it is slower. Strata and Unsloth's build are made for this case.

**Can I run it without a GPU?**
llama.cpp can. We have not measured it, so we give no speed.

**Do I need 57 billion weights in GPU memory?**
No. The n-gram table, about 20 billion of them, stays in RAM or on the SSD, and the experts can be split between GPU and RAM.

**Which quantization should I take?**
4 bits, in most cases: NVFP4 on RTX 50 cards, `UD-Q4_K_XL` or `UD-IQ4_XS` as GGUF. Go to 8 bits if you have 48 GB or more, and below 3 bits only if nothing else fits.

**Is Vok the fastest engine?**
For 1 to 4 users on an RTX 5090, no: Basalt 0.12.0 is faster in chat, prose, code and JSON (tying with seppia 0.8.6 in code). At 8 and 32 users, Vok and Basalt 0.12.0 are level (under 2% apart), with Vok 5% ahead at 16 users and quicker to first token at 32 users (103 ms vs 325 ms). On the RTX 4090 and RTX 3090, Vok is ahead at 32 users, and seppia for one user. On Macs and AMD cards we do not have enough public runs to say.

**Can I load the Vok package in llama.cpp or vLLM?**
No. Use GGUF files for llama.cpp, and the Qwen, NVIDIA or RadixArk weights for vLLM and SGLang.

**Is the 1-million-token context usable at home?**
It fits: about 7 to 12 GB for one chat. But reading a prompt of that size takes about one minute on an RTX 5090 with Basalt, and longer on slower cards, and a long context does not guarantee that the model finds every detail. Use what the task needs.

**Can I use it in a product?**
The model is Apache-2.0, so yes. Check the licence of the engine too; seppia's is not open source.

**Does my data leave the computer?**
Not when you run the model locally. Vok sends no prompts and no usage data. `VOK_NO_UPDATE_CHECK=1` also stops its daily version check.

## Sources

All read on December 31, 2026; VokBench runs and Vok/Basalt comparisons updated on January 1, 2027.

- **Model:** [Qwen4-35B-A3B model card and configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Hugging Face launch post](https://huggingface.co/blog/qwen4) (December 4)
- **Weights:** [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [RadixArk DFlash 2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- **Vok:** [README](https://github.com/vok-sh/vok#readme) · [0.6.7 notes](https://github.com/vok-sh/vok/releases/tag/v0.6.7) · [LICENSE](https://github.com/vok-sh/vok/blob/main/LICENSE) · [model card](https://huggingface.co/vok-sh/Qwen4-35B-A3B-Vok-NV4) · [inference guide](https://vok.sh/inference) · [changelog](https://vok.sh/changelog) · [VokBench](/models/qwen4-35b-a3b)
- **Basalt:** [README](https://github.com/jesdga95/basalt#readme) · [install guide](https://github.com/jesdga95/basalt/blob/main/docs/install.md) · [LICENSE](https://github.com/jesdga95/basalt/blob/main/LICENSE) · [Qwen4 guide](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md) · [0.12.0 notes](https://github.com/jesdga95/basalt/releases/tag/v0.12.0) (December 28) · [model card](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
- **llama.cpp and Unsloth:** [Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626) (December 3) · [Unsloth guide](https://unsloth.ai/docs/models/qwen4) (December 28)
- **Strata:** [README](https://github.com/Niko1221/Strata) · [model card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)
- **seppia:** [README](https://github.com/sfumato-ai/seppia)
- **NInfer:** [README](https://github.com/Neroued/ninfer) · [NInfer-all GPU comparison](https://iamwavecut.github.io/ninfer-all/docs/gpu-comparison.html)
- **vLLM:** [recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [0.36.0 notes](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) (December 25)
- **SGLang:** [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) · [1.0.1 notes](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) (December 22)
- **Mac:** [Splash performance](https://github.com/incoai/splash/blob/main/docs/performance.md) · [oMLX 0.8.9 notes](https://github.com/jundot/omlx/releases/tag/v0.8.9)
- **Apps:** [LM Studio](https://lmstudio.ai/models/qwen/qwen4-35b-a3b) · [Ollama](https://ollama.com/library/qwen4)

Did we get your engine wrong? [Tell us](https://github.com/vok-sh/vok/issues/new) with a link, and we will correct it.
