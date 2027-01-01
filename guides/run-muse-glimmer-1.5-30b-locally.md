---
title: "Run Muse-Glimmer-1.5-30B locally: every setup, and the engines compared"
description: "A practical guide to Muse-Glimmer-1.5-30B on your own computer: which setup fits your memory, licence terms, exact commands for Vok, Basalt, llama.cpp, vLLM, SGLang, seppia, Ollama, LM Studio and Mac MLX engines, measured speeds, answer quality, settings, known faults and fixes."
date: 2027-01-01
updated: 2027-01-01
author: Kyungtae Kim
authorUrl: https://github.com/vok-sh
tags: ai muse-glimmer inference gpu guide
models: muse-glimmer-1.5-30b
gpus: nvidia-geforce-rtx-5090
---
# Run Muse-Glimmer-1.5-30B locally: every setup, and the engines compared

Muse-Glimmer-1.5-30B is Meta's 30-billion-parameter dense model for local coding, tool use, and multimodal work, released in December 2026 under Apache 2.0 alongside a Usage Policy. It reads text, images, and video, supports up to 1,048,576 tokens of context, and ships with quantization-aware 4-bit weights and a DFlash-2 speculative drafter so a single 24 GB or 32 GB GPU or 32 GB Mac can run it fast.

This guide helps you pick a setup for your hardware, check the licence terms, start an engine, and fix common faults.

**Who wrote this:** the makers of [Vok](https://github.com/vok-sh/vok), one of the engines below. We also run [VokBench](https://bench.vok.sh), where most of our speed numbers come from. We link every VokBench number to its run, label runs that are not on VokBench, name the engine that wins each row, and say where Vok loses, scores lower, or is untested. Everything was checked on **January 1, 2027**. These engines release every few days, so check the date before you trust a number.

## Which setup for your computer

Find your computer below. **Only the two RTX 5090 rows were measured head-to-head by us.** Every other row is based on each project's own docs and is **untested by us**. Quick terms used in the table: **DFlash-2** is Meta's small companion drafter that guesses tokens ahead for faster generation; **STQ** (`2.00bpw` / `3.00bpw` bits per weight) is Basalt's compressed pack format for 12–16 GB Blackwell cards.

| Your computer | Start with | Also possible |
| --- | --- | --- |
| 8 GB GPU, 32 GB RAM | llama.cpp with Unsloth `UD-IQ2_XXS` (10.74 GB) + CPU spill (untested) | Smaller model, or Ollama with CPU offload |
| 12 GB GPU, one user | Basalt STQ `2.00bpw` (RTX 50) or llama.cpp `UD-IQ2_XS` / `UD-IQ3_XXS` (untested) | seppia with `kv=seal2` (RTX 30/40/50) |
| 16 GB GPU, one user | Basalt STQ `3.00bpw` (RTX 50) or llama.cpp `UD-Q3_K_XL` (untested) | llama.cpp `UD-IQ4_XS` (text-only, tight); seppia with `kv=seal2` (RTX 30/40/50) |
| 24 GB GPU, one user | seppia (`NVFP4` / `Q4_K`) or llama.cpp (`Q4_K` + DFlash-2) (untested) | Ollama, LM Studio, Vok (Blackwell; untested on 24 GB) |
| 24 GB GPU, many agents | seppia or vLLM (untested head-to-head on 24 GB) | llama.cpp (`-np`) |
| 32 GB GPU (RTX 5090), 1 to 4 users | Basalt 0.12.0 (`NVFP4` + DFlash-2) (measured) | Vok 0.6.7, seppia, llama.cpp |
| 32 GB GPU (RTX 5090), 8 to 64 agents | Vok 0.6.7 (`vok-sh/Muse-Glimmer-1.5-30B-Vok`) (measured) | Basalt 0.12.0, vLLM, SGLang |
| 48 to 96 GB GPU | vLLM or SGLang (`BF16` or `NVFP4` + DFlash-2) (untested) | Basalt 8-bit `MXFP8`, seppia, Vok |
| Mac, 24 GB | llama.cpp `UD-Q3_K_XL` or `UD-IQ4_XS` (untested) | LM Studio (tight at 24 GB) |
| Mac, 32 to 48 GB | oMLX (`Muse-Glimmer-1.5-30B-oQ4e` + DFlash-2) (untested) | mlx-lm, LM Studio, llama.cpp, Ollama |
| Mac, 64 GB or more | oMLX (`oQ4e` or 8-bit + DFlash-2) (untested) | mlx-lm, LM Studio, llama.cpp |
| AMD Radeon (24 GB+ VRAM) | llama.cpp (ROCm or Vulkan) with Meta `Q4_K` + DFlash-2 (untested) | Meta `muse-inference` (ROCm 10.0), Ollama |
| AMD Strix Halo (unified RAM) | llama.cpp (ROCm/Vulkan) or LM Studio + Unsloth DFlash-2 (untested) | Ollama (untested head-to-head) |
| Intel Arc (16 GB+ VRAM) | llama.cpp (SYCL or Vulkan; untested) | Ollama (untested) |

The commands for each engine are in [Install and run](#install-and-run). For a short step-by-step Vok walkthrough on one RTX 5090, see the [Vok Muse-Glimmer guide](https://vok.sh/docs/guides/muse-glimmer). For hardware choices, PCIe lanes, RAM, and SSD sizing around a 32 GB workstation, see [Local AI on 32 GB of VRAM, 64 GB of RAM and a PCIe 5.0 SSD](https://vok.sh/docs/guides/local-ai-32gb).

**Short answer:** for a desktop app, use LM Studio or Ollama. On an RTX 5090, **Basalt 0.12.0** is faster for 1 to 4 users (and includes vision), while **Vok 0.6.7** is faster from 8 to 64 concurrent agents (text-only; see exact numbers in [Measured speed](#measured-speed)). On Apple Silicon Macs (32 GB+), start with oMLX or `mlx-lm`; on 48–96 GB server GPUs, start with vLLM or SGLang (both untested by us).

## What is inside the model

Unlike sparse Mixture-of-Experts models such as [Qwen4-35B-A3B](/guides/run-qwen4-35b-a3b-locally), Muse-Glimmer-1.5-30B is a **dense** Transformer with about 29.6 billion parameters total (including its vision encoder). Every generated token reads all language weights, so GPU memory bandwidth and speculative drafting matter a lot. On the upside, there is no giant host-RAM expert table to juggle: the whole 4-bit model sits in VRAM.

From Meta's [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and `config.json`:

| Part | Details |
| --- | --- |
| Total parameters | ~29.6B (dense language model + ~1.8B vision encoder) |
| Language layers | 52 layers, hidden size 6,656, SwiGLU intermediate 19,968 |
| Attention pattern | 3:1 repeating `[Local, Local, Local, Global]` (39 local + 13 global) |
| Sliding window | 2,048 tokens on the 39 local layers (RoPE theta = 500,000); no RoPE on the 13 global layers |
| Attention heads | 32 query heads, 2 KV heads, head dim 128 (16:1 GQA), gated attention |
| Vision encoder | ~1.8B ViT-G/14 (50 layers, width 1,536, patch 14, up to 4,096 visual tokens per image) |
| Vocabulary | 202,048 tokens (200,000 BPE + 2,048 special) |
| Context window | 1,048,576 tokens (1M+) |
| Modalities | Text, image, and video in; text out (no audio) |
| DFlash-2 drafter | Optional ~2.8B 5-layer companion (`Muse-Glimmer-1.5-30B-assistant`), drafts blocks of up to 16 tokens |
| Knowledge cutoff | February 28, 2026 |

```text
  Prompt (text + optional image/video)
    |
    v
  [ViT-G/14 Perception Encoder, ~1.8B] ---> visual tokens (up to 4,096/image)
    |
    v
  [52 Dense Layers: 39 Local SWA-2048 + 13 Global Full-Attention, GQA 32:2]
    |                          ^
    | taps 5 layers            | verifies up to 16 draft tokens in one pass
    v                          |
  [DFlash-2 Drafter, ~2.8B, 5 layers] ---> candidate token block
```

Two design details make this model practical at long context:

1. **Tiny KV cache per token.** Because 39 of the 52 layers use a fixed 2,048-token sliding window and only 13 global layers grow with context — with just 2 KV heads per layer — long contexts use far less VRAM than a standard 30B model. Per Basalt's [Muse Glimmer docs](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md), the 13 global layers take **13 KiB** per token in `fp16`, **6.5 KiB** in `fp8`, **6.9 KiB** in `int8` (with per-64-channel scales), and **3.7 KiB** in `nvfp4` (with per-16-channel scales), plus fixed sliding-window rings for the 39 local layers (`234 MiB` per slot in `fp16`).
2. **Quantization-aware 4-bit weights + DFlash-2.** Meta trained two official 4-bit schemes using quantization-aware distillation (QAD): **NVFP4** (native on NVIDIA Blackwell Tensor Cores, ~1.3% average accuracy loss vs BF16 per Meta) and **INT4** (`INT4w / INT8a`, group size 256, for Apple Silicon, pre-Blackwell NVIDIA, AMD, Intel, and CPUs, ~2.0% loss per Meta). Each ships with a matching DFlash-2 drafter.

**Tools, vision, and reasoning:** Muse-Glimmer-1.5-30B supports native tool calling and four reasoning-effort levels: `low`, `medium`, `high`, and `xhigh` (the default). Image and video input are supported in the full checkpoints (`BF16`, `NVFP4`, `GGUF` + `mmproj`, Basalt, Ollama, LM Studio, vLLM, SGLang, llama.cpp). **Note:** Vok's `vok-sh/Muse-Glimmer-1.5-30B-Vok` package is **text-only** (vision tower omitted to save VRAM and load time), and SGLang's GGUF path is also text-only.

## Licence and region terms

Before deploying Muse-Glimmer-1.5-30B in a product, check **both** files in Meta's repository:

1. **[LICENSE](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/LICENSE):** Standard **Apache License 2.0**. Unlike earlier Llama community licences, the Apache 2.0 text contains **no EU or regional carve-out** and no monthly-active-user cap.
2. **[USAGE_POLICY.md](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md):** Meta ships a **Muse Glimmer Usage Policy** alongside the weights. It states that the model is **not intended for individuals under 18**, prohibits illegal activity, military/warfare/nuclear/espionage or ITAR-controlled uses, weapons, critical infrastructure operation, unlicensed professional practice (legal, medical, financial), deception or fake engagement, and removing safety measures, and requires disclosing known dangers to end users.

Read both files yourself — and check your own country's export or sector rules — before putting the weights into a commercial or regulated service.

## How much memory you need

Package sizes checked directly from Hugging Face on January 1, 2027:

| Package | Format | Disk size | Vision | Drafter | Typical GPU / unified RAM |
| --- | --- | ---: | --- | --- | --- |
| `meta-models/Muse-Glimmer-1.5-30B` (+ `-assistant`) | BF16 safetensors | 59.6 GB (+ 5.5 GB) | Yes | Separate | 80–96 GB GPU |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (+ `-NVFP4-assistant`) | ModelOpt NVFP4 | 17.4 GB (+ 1.9 GB) | Yes | Separate | 24–32 GB Blackwell GPU |
| `vok-sh/Muse-Glimmer-1.5-30B-Vok` | Vok NVFP4 + DFlash-2 | 19.99 GB (18.62 GiB) | No | Bundled | 24–32 GB Blackwell (18.3–19.1 GiB 1 user; 28.3 GiB 32 slots) |
| `jesdga/Muse-Glimmer-1.5-Basalt` | Basalt NVFP4 single file | 19.31 GB (17.98 GiB) | Yes | Bundled | 24–32 GB Blackwell (vision can stage in RAM) |
| `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt` (`2.00`–`3.50bpw`) | Basalt STQ trellis | 10.93–15.32 GiB | Yes | Bundled | 12–16 GB Blackwell GPU |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF` | Official Q4_K GGUF | 15.69 GB (+ 1.88 GB draft, + 1.66 GB mmproj) | Optional | Optional | 24 GB GPU or 32 GB Mac |
| `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`UD-Q4_K_XL` / `UD-IQ2_XXS`) | Dynamic GGUF | 15.69 GB / 10.74 GB | Optional | Separate | 12–24 GB GPU or 24–32 GB Mac |
| `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` / `-oQ4e` | MLX 4-bit / mixed | 19.54 GB / 20.59 GB | Yes | Separate | 32 GB+ Apple Silicon Mac |

**KV cache budget:** On a 32 GB RTX 5090 with Vok (`--slots 32 --context 32768 --rows 1024 --kv 8 --draft block --drafts 127`), peak VRAM is **28.3 GiB**, leaving room for a **455,200-token** shared 8-bit KV pool across 32 concurrent agents. In Basalt, NVFP4 weights take **14.6 GiB** on the GPU (+ **1.74 GiB** for the DFlash-2 drafter; `--vision dynamic` keeps the 1.61 GiB vision tower in host RAM), and 1,048,576 positions of global KV cache add **3.7 GiB** with `--kv nvfp4` (or **6.5 GiB** with `--kv fp8`, **6.9 GiB** with `--kv int8`) plus **234 MiB** for the 39 sliding-window rings in `fp16` — so a single 1M-token context fits on a 32 GB RTX 5090, though cold prefill of a dense 30B model at 1M tokens is still slow.

## The engines compared

Only engines that actually support Muse-Glimmer-1.5-30B on January 1, 2027 are listed here.

| Engine | Version checked | Hardware | Formats | DFlash-2 | Vision | Licence | Best for |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Vok** | 0.6.7 | NVIDIA Blackwell (NVFP4 pack) | Vok NVFP4 | Yes | No (text pack) | Apache 2.0 | 8 to 64 agents on one RTX 5090 (measured) |
| **Basalt** | v0.12.0 | NVIDIA Blackwell (`sm_120`, `sm_121`) | NVFP4, MXFP8, STQ | Yes | Yes | MIT | 1 to 4 users on RTX 5090 (measured); 12–16 GB STQ (untested) |
| **llama.cpp** | v1.3.0 | NVIDIA, AMD, Intel, Mac, CPU | GGUF (`Q4_K`, `UD-*`, `Q8_0`) | Yes | Yes (`mmproj`) | MIT | Broadest hardware; AMD/Intel/mixed RAM (untested outside RTX 5090) |
| **vLLM** | v0.36.0 | NVIDIA, AMD, NPU | BF16, NVFP4 | Yes | Yes | Apache 2.0 | Multi-GPU and data-center serving (untested outside RTX 5090) |
| **SGLang** | v1.0.1 | NVIDIA (B200/H200/5090/Spark) | BF16, NVFP4, GGUF | Yes (BF16/NVFP4) | Yes (not GGUF) | Apache 2.0 | High-scale serving, prefix caching (untested) |
| **seppia** | v0.8.7 | NVIDIA RTX 30/40/50, PRO 6000, Spark | NVFP4, FP8, GGUF | Yes (hybrid) | Yes | BUSL-1.1 (<$1M free) | RTX 3090/4090/5090 single-binary C++ (untested) |
| **Ollama** | v0.40.26 | NVIDIA, AMD, Mac, CPU | GGUF | Yes | Yes | MIT | One-command desktop/CLI start (untested) |
| **LM Studio** | Current (Dec 2026) | NVIDIA, AMD, Mac, CPU | GGUF, MLX | Yes | Yes | Proprietary app | Graphical desktop app (untested) |
| **oMLX / mlx-lm** | oMLX v0.8.9 / mlx-lm v0.32.2 | Apple Silicon Mac | MLX 4-bit, `oQ4e`, 8-bit | Yes (oMLX) | Yes | Apache 2.0 / MIT | Apple Silicon 32 GB+ Macs (untested) |

Meta also publishes [`muse-inference`](https://github.com/meta-models/muse-inference) (PyTorch + ExecuTorch + Helion) for macOS 26.2+, Linux CUDA 13.2, and Linux ROCm 10.0 as a reference local server.

## Measured speed

All numbers below are **medians** on **one NVIDIA RTX 5090 (32 GB)** at 32K context, DFlash-2 enabled, 8-bit KV cache (`FP8` or `Q8`), thinking off, 50–200 prompt tokens (384 output tokens for 1 user; 256 output tokens for multi-user). Every VokBench number links directly to its run on [VokBench](/llm?model=muse-glimmer-1.5-30b&gpu=nvidia-geforce-rtx-5090).

### One user (tokens per second, higher is better)

| Engine & version | Date | Weights | Source | Chat | Prose | Code | JSON |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Basalt 0.12.0** | 2026-12-31 | NVFP4 | our own run, not on VokBench | **271** | **304** | **515** | **664** |
| **Vok 0.6.7** *(pre-release `e76763f1a3`; 0.6.7 release within 1%)* | 2026-12-31 | NVFP4 | VokBench | [218](/runs/run-01a2ca669e51cf844d97) | [238](/runs/run-01a2ca669e53591756ef) | [507](/runs/run-01a2ca669e55aaa383b4) | [598](/runs/run-01a2ca669e57aa724615) |
| **Basalt 0.10.0** | 2026-12-21 | NVFP4 | VokBench | [262](/runs/run-01a299593793e550fb97) | [228](/runs/run-01a2995937957247cf03) | [403](/runs/run-01a29959379686883c77) | [514](/runs/run-01a29959379716a0aa24) |
| **vLLM 0.35.0+pr75696** | 2026-12-19 | NVFP4 | VokBench | [129](/runs/run-01a28f83e1bed6731cc1) | [142](/runs/run-01a28f83e1c008cf3336) | [484](/runs/run-01a28f83e1c1fcabd236) | [538](/runs/run-01a28f83e1c2af69ef70) |
| **llama.cpp b13522** | 2026-12-19 | Q4_K | VokBench | [201](/runs/run-01a28f6cb2f7698cab89) | [125](/runs/run-01a28f6cb2f9703f796c) | [374](/runs/run-01a28f6cb2faa88e1829) | [479](/runs/run-01a28f6cb2fc9ea91fe2) |

For a single user, **Basalt 0.12.0 is faster than Vok 0.6.7 on every workload** — by 24% on chat, 28% on prose, 2% on code, and 11% on JSON (and even Basalt 0.10.0 on VokBench beats Vok 0.6.7 on chat by 20%, 262 vs 218).

### Many users at once (total tokens per second across all users, higher is better)

Basalt 0.12.0 rows below are medians of 3 runs measured on the same RTX 5090 on December 31, 2026 across all answers (**our own run, not on VokBench**).

| Engine & version | Date | Source | 4 users | 8 users | 16 users | 32 users | 64 users |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Vok 0.6.7** *(pre-release `e76763f1a3`)* | 2026-12-31 | VokBench | [631](/runs/run-01a2ca7e8e1a15f101c3) | [**1,064**](/runs/run-01a2ca7e8e1da2c184fd) | [**1,511**](/runs/run-01a2ca7e8e2073e59f39) | [**1,927**](/runs/run-01a2ca7e8e22fb7d7c5f) | [**2,264**](/runs/run-01a2ca7e8e24e4622cad) |
| **Basalt 0.12.0** *(64 slots, spec)* | 2026-12-31 | our own run, not on VokBench | **746** | 925 | 1,149 | 1,789 | 2,010 |
| **Basalt 0.12.0** *(32 slots, spec)* | 2026-12-31 | our own run, not on VokBench | 717 | 981 | 1,159 | 1,803 | not measured |
| **Basalt 0.12.0** *(64 slots, no spec)* | 2026-12-31 | our own run, not on VokBench | 375 | 689 | 1,209 | 1,816 | 2,043 |
| **Basalt 0.10.0** | 2026-12-21 | VokBench | [504](/runs/run-01a29959379baa21797a) | [603](/runs/run-01a29959379c961aaf09) | [894](/runs/run-01a29959379d3424277d) | [1,166](/runs/run-01a29959379e19bbfb38) | not measured |
| **vLLM 0.35.0+pr75696** | 2026-12-19 | VokBench | [546](/runs/run-01a28f83e1c56274d596) | [735](/runs/run-01a28f83e1c719f2cea8) | [939](/runs/run-01a28f83e1c8d3706b1d) | [1,065](/runs/run-01a28f83e1c80ae8c9af) | not measured |
| **llama.cpp b13522** | 2026-12-19 | VokBench | [299](/runs/run-01a28f6cb2fef594226c) | [372](/runs/run-01a28f6cb2ffea8d6ead) | [406](/runs/run-01a28f6cb30000b6361d) | [425](/runs/run-01a28f6cb301119a9dc4) | not measured |

```text
  32 users at once on one RTX 5090 (total tok/s, all answers)

  Vok 0.6.7                |████████████████████████████████████████| 1,927
  Basalt 0.12.0 (no spec)  |██████████████████████████████████████  | 1,816  (our run)
  Basalt 0.12.0 (spec)     |█████████████████████████████████████   | 1,803  (our run)
  Basalt 0.10.0            |████████████████████████                | 1,166
  vLLM 0.35.0+pr75696      |██████████████████████                  | 1,065
  llama.cpp b13522         |█████████                               |   425
```

The crossover is clear:

- **1 to 4 users:** **Basalt 0.12.0 leads** — faster on every 1-user task (24% chat, 28% prose, 2% code, 11% JSON) and **14–18% faster at 4 users** (717–746 vs 631 tok/s).
- **8 to 64 users:** **Vok 0.6.7 leads**, here against the best Basalt setting we measured at each size: by 8% at 8 users (1,064 vs 981), 25% at 16 users (1,511 vs 1,209), **6% at 32 users** (1,927 vs 1,816) and 11% at 64 users (2,264 vs 2,043). From 16 users up, Basalt is fastest with speculation off (`--spec 0`).
- **Per-user speed on Vok 0.6.7:** 158 tok/s (47 ms first token) at 4 users, 133 tok/s (93 ms) at 8 users, 94.4 tok/s (286 ms) at 16 users, and 60.2 tok/s (639 ms) at 32 users.
- **Not measured on VokBench:** seppia, SGLang, Ollama, LM Studio, and MLX engines were not measured in this RTX 5090 sweep. On its own README (RTX PRO 6000, `truetok`, December 2026), seppia reports 317.4 tok/s solo, 344.3 at 4 users, and 475.3 at 8 users (`NVFP4`, `kv=fp8`) — treat maker-reported numbers on a different GPU and harness as their own numbers, not directly comparable to the table above.

**What changed from Vok 0.6.6 to 0.6.7:** in **Vok 0.6.6**, concurrent Muse-Glimmer-1.5-30B requests with DFlash-2 that shared a short prefix (up to 384 tokens, such as a system prompt) could wait behind one another for up to 60 seconds each. **Vok 0.6.7** fixes that wait, lifting 32-user throughput from 221 to 1,927 tok/s (pre-release `e76763f1a3`; 1,945 in the 0.6.7 release). That change lowered 1-user JSON from 628 to 598 tok/s, and a 7,200-token prompt arriving under full 32-user load now waits 6–7 seconds (up from 3–4 seconds in 0.6.6), while short requests under the same load dropped from about 3 seconds to about 1 second.

## Answer quality

Fast tokens do not help if the engine drops accuracy under load. We tested Vok 0.6.7 against Basalt 0.12.0 on the same RTX 5090 (8-bit KV cache, 32K context, `temperature=0`, `seed=1`, `reasoning_effort=low`, `max_tokens=4096`) across **9 frozen suites totaling 6,481 questions** at 32 concurrent users:

| Engine / mode (32 users) | Correct / total | Accuracy | 95% Wilson CI |
| --- | ---: | ---: | --- |
| **Vok 0.6.7 default** *(with DFlash-2)* | 5,741 / 6,481 | **88.6%** | 87.8% – 89.3% |
| **Vok 0.6.7 `--exact --drafts 0`** | 5,776 / 6,481 | **89.1%** | 88.3% – 89.9% |
| **Basalt 0.12.0** | 5,777 / 6,481 | **89.1%** | 88.4% – 89.9% |

Paired exact McNemar tests:

- **Vok default vs Basalt 0.12.0:** `-0.56` percentage points (`p = 0.0410`) — a real, small gap (~1 extra miss per 180 questions).
- **Vok default vs Vok `--exact --drafts 0`:** `-0.54` percentage points (`p = 0.0283`).
- **Vok `--exact --drafts 0` vs Basalt 0.12.0:** `+0.02` percentage points (`p = 1.0000`) — tied.

Per-suite breakdown at 32 users:

| Suite | Questions | Vok default | Vok exact | Basalt 0.12.0 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 1,319 | 96.8% | 96.8% | 97.0% |
| GSM8K-KO | 1,319 | 94.2% | 94.3% | 94.0% |
| HumanEval+ | 164 | 93.9% | 93.3% | 93.9% |
| IFEval | 541 | 89.8% | 90.6% | 91.3% |
| KMMLU | 900 | 78.1% | 79.6% | 79.0% |
| MBPP+ | 378 | 78.0% | 77.8% | 80.4% |
| MMLU-Pro | 1,400 | 81.7% | 83.3% | 82.4% |
| Needle-30K | 60 | 100.0% | 100.0% | 100.0% |
| Tool calling | 400 | 94.8% | 94.0% | 95.0% |

At **1 user** on a 1,609-question subset, the gap vanishes within noise: Vok default scored **90.3%** (1,453 / 1,609; 95% CI 88.8–91.7%) vs Basalt 0.12.0 at **90.5%** (1,456 / 1,609; 95% CI 89.0–91.8%; exact McNemar `p = 0.8221`).

**Trade-off of `--exact --drafts 0`:** turning off drafting and approximate batching closes the 0.56-point gap at 32 users, but costs **8–10×** speed on short prompts and **29×** on 30K-token prompts (Needle-30K took 4,295 s vs 148 s). Keep default mode for daily agent work; use `--exact --drafts 0` only for strict grading runs.

## Install and run

Every command below was checked against that project's own docs or `--help` on January 1, 2027.

### Vok (RTX 5090 / Blackwell; measured leader for 8+ agents)

Install, reload your shell (`source ~/.bashrc` or `source ~/.zshrc`), and start (see the [short Vok Muse-Glimmer guide](https://vok.sh/docs/guides/muse-glimmer) for Windows PowerShell and full agent setup). On first run, `vok serve` downloads the 19.99 GB model and opens browser chat at `http://127.0.0.1:8000`:

```sh
curl -fsSL https://vok.sh/install | sh -s -- --profile ai
vok doctor
vok serve vok-sh/Muse-Glimmer-1.5-30B-Vok
```

For up to 32 concurrent agents on one RTX 5090 (28.3 GiB peak VRAM, 455,200-token shared KV pool):

```sh
vok serve vok-sh/Muse-Glimmer-1.5-30B-Vok \
  --slots 32 --context 32768 --rows 1024 --kv 8 --draft block --drafts 127
```

Connect Claude Code (or `codex`, `opencode`, `cursor`, `cline`, `aider`) and watch live load:

```sh
vok llm connect claude --url http://127.0.0.1:8000 --write --verify
vok monitor --url http://127.0.0.1:8000
```

### Basalt (RTX 50 / Blackwell; measured leader for 1 to 4 users, STQ untested by us)

Download and extract a release archive from [Basalt Releases](https://github.com/jesdga95/basalt/releases) (Linux x64, Windows x64, or DGX/RTX Spark Arm64; requires NVIDIA R580+ driver and CUDA 13 cuBLAS). Then download the single-file pack from [`jesdga/Muse-Glimmer-1.5-Basalt`](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) (for 24–32 GB cards) or [`florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt`](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) (for 12–16 GB cards) into the extracted folder and run:

```sh
# RTX 5090 (32 GB), NVFP4 + DFlash-2 + dynamic vision
bin/basalt serve Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --kv int8 --max-context 131072 --spec 16 --vision dynamic

# 16 GB Blackwell GPU (e.g. RTX 5080 / 5070 Ti), STQ 3.00bpw pack
bin/basalt serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt \
  --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300
```

For multiple users, add `--max-running 32` (up to 64). Note that Basalt automatically switches off drafting at 16+ running slots.

### llama.cpp (NVIDIA, AMD, Intel, Mac, CPU)

Install `v1.3.0` or newer (macOS/Linux `curl -LsSf https://llama.app/install.sh | sh`, `brew install llama.cpp`, or `winget install llama.cpp` on Windows). Download Meta's official GGUF pack (`meta-models/Muse-Glimmer-1.5-30B-GGUF`) or Unsloth's dynamic quants (`unsloth/Muse-Glimmer-1.5-30B-GGUF`):

```sh
# Quick start on a 24 GB+ GPU or 32 GB Mac (downloads Meta's official GGUF)
llama-server -hf meta-models/Muse-Glimmer-1.5-30B-GGUF --port 8001

# Quick start on a 16 GB GPU (Unsloth UD-Q3_K_XL, 14.12 GB, text-only)
llama-server -hf unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q3_K_XL --no-mmproj --port 8001

# Local files with vision projector and DFlash-2 drafter
llama-server \
  -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096 \
  --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 -ngl 999 -fa on \
  --temp 1.0 --top-p 0.95 --top-k 64 --port 8001
```

For text-only (saves ~1.6 GiB VRAM), omit `--mmproj` or pass `--no-mmproj` with `-hf`.

### vLLM (NVIDIA Blackwell / multi-GPU / data center)

Native Muse-Glimmer-1.5 support merged on December 21, 2026 and ships in `vllm >= 0.36.0`:

```sh
uv pip install -U vllm
vllm serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --kv-cache-dtype auto \
  --reasoning-parser muse_glimmer \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer \
  --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", "num_speculative_tokens": 15}'
```

On Blackwell with `flashinfer-cubin`, you can swap `--kv-cache-dtype auto` for `--kv-cache-dtype nvfp4_swa_fp8` to shrink the global KV cache to 4 bits.

### SGLang (NVIDIA Blackwell / data center)

Native support merged on December 19, 2026 and ships in `sglang >= 1.0.1` (see the [SGLang Muse Glimmer 1.5 cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Meta/MuseGlimmer1.5)):

```sh
uv pip install -U "sglang[all]"
python -m sglang.launch_server \
  --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --kv-cache-dtype bf16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16
```

Add `--language-model-only` if you do not need vision and want more KV cache memory.

### seppia (NVIDIA RTX 30 / 40 / 50, PRO 6000, DGX Spark)

Single-binary C++20/CUDA server (`v0.8.7`, BUSL-1.1 — free under $1M revenue/funding):

```sh
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/seppia/main/install.sh | sh
seppia serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter hybrid --drafter-path ./Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --quant kv=fp8 --ctx 140000
```

On 12–16 GB cards, seppia supports GGUF with `--quant kv=seal2 --ctx auto`.

### Ollama (simplest CLI across OSes)

Requires Ollama **`v0.40.25` or newer**:

```sh
curl -fsSL https://ollama.com/install.sh | sh
ollama run muse-glimmer-1.5:30b
```

The official Ollama tag (`muse-glimmer-1.5:30b`) bundles the `Q4_K_S` weights (16 GB), vision projector (1.7 GB), and DFlash-2 drafter (1.9 GB) with Meta's default sampling (`temperature=1`, `top_p=0.95`, `top_k=64`).

### LM Studio (graphical desktop app)

Download from [lmstudio.ai](https://lmstudio.ai/models/muse-glimmer-1.5), search for `meta/muse-glimmer-1.5`, and pick the GGUF (PC/GPU) or MLX 4-bit (Apple Silicon) build. LM Studio also lists `meta-models/Muse-Glimmer-1.5-30B-assistant` under Drafters.

### Apple Silicon Mac: oMLX and mlx-lm

**oMLX** (`v0.8.9+`, menu-bar app + server, supports DFlash-2):

```sh
brew install --cask omlx
```

In the oMLX menu-bar app, launch oMLX first, then open its web admin (`http://127.0.0.1:8000/admin`), download `mlx-community/Muse-Glimmer-1.5-30B-oQ4e` (20.59 GB) and `meta-models/Muse-Glimmer-1.5-30B-assistant` (5.54 GB), enable DFlash in Model Settings, and set `temperature=1.0`, `top_k=64`, `top_p=0.95`. Together those weights take ~26.1 GB, which is tight on a 32 GB Mac; if you hit memory pressure, use `mlx-lm` below without the drafter (19.54 GB) or `llama.cpp`.

**mlx-lm** (lightweight Python CLI server):

```sh
uv tool install mlx-lm
mlx_lm.server --model mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit
```

## Settings that matter

1. **Sampling:** Meta recommends `temperature = 1.0`, `top_p = 0.95`, `top_k = 64`. Lowering temperature to `0` is useful for repeatable benchmarks, not daily coding.
2. **Reasoning effort (`reasoning_effort`):** Default is **`xhigh`**, which thinks deeply before answering. For fast interactive chat or simple edits, set `reasoning_effort` to `low` or `medium` (or `none` in Vok) to cut thinking tokens and shorten replies. Keep `high` or `xhigh` for multi-file debugging and hard planning.
3. **KV cache quantization:** Because only 13 of 52 layers grow with context, 8-bit KV (`--kv 8` in Vok, `--kv int8` in Basalt, `-ctk q8_0 -ctv q8_0` in llama.cpp) is the safest default. Drop to 4-bit global KV (`--kv nvfp4` in Basalt / SGLang, `nvfp4_swa_fp8` in vLLM) only when you need 500K–1M context on a 24–32 GB card.
4. **DFlash-2 drafting:** Turn it on for 1 to 15 concurrent users — in Basalt's [RTX 5090 benchmarks](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md) (`--kv int8`), `--spec 16` lifts single-user decode from 90–91 tok/s (`--spec 0`) to 199–999 tok/s depending on workload. Above 16 concurrent users, pure batched decode can overtake drafting depending on the engine (Basalt disables drafting at 16+ slots; Vok keeps block drafting tuned for up to 32+ slots).
5. **Text-only vs vision:** If your coding agent never sends screenshots, skipping the 1.6–1.8 GB vision tower (Vok's text pack, `--no-mmproj` in llama.cpp, `--language-model-only` in SGLang, or `--vision dynamic` in Basalt) frees VRAM for extra KV cache.

## Known faults and fixes

- **Ollama refuses to load the model (`requires ollama version v0.40.25 or newer`):** Update Ollama to `0.40.25+`. Older releases lack the `muse-glimmer` architecture.
- **Ollama `0.40.26` spills layers to CPU with DFlash-2 and large context:** Tracked in [ollama#21108](https://github.com/ollama/ollama/issues/21108) (open on January 1, 2027), where ~46/53 layers drop to CPU while the vision projector stays on GPU (~5× slower). **Fix:** lower the context length (`num_ctx`) or roll back to `0.40.25` until patched.
- **llama.cpp hybrid SWA KV flags (`--cache-type-k-swa` / `--cache-type-v-swa`) not recognized:** Meta's Getting Started guide cites [llama.cpp PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154), which is still open on January 1, 2027. **Fix:** use uniform `-ctk f16 -ctv f16` or `-ctk q8_0 -ctv q8_0` on stock `llama.cpp v1.3.0`.
- **llama.cpp still emits thinking tokens with `-rea off`:** [llama.cpp#35211](https://github.com/ggml-org/llama.cpp/issues/35211) was closed as not planned on December 20, 2026 because the model itself does not support disabling reasoning via `-rea off`. **Fix:** pass `reasoning_effort=low` in the request JSON or chat template kwargs, or check [PR #35283](https://github.com/ggml-org/llama.cpp/pull/35283) for reasoning-budget control.
- **SGLang rejects `--kv-cache-dtype nvfp4` on H200, or fails on GGUF tokenizer:** SGLang's 4-bit KV cache requires Blackwell + `flashinfer-cubin` (keep `bf16` on H200), and GGUF requires `--tokenizer-path meta-models/Muse-Glimmer-1.5-30B-NVFP4` (plus no DFlash-2 on GGUF).
- **oMLX Mac app hides the DFlash-2 drafter in the dropdown:** In oMLX `0.8.9`, select `meta-models/Muse-Glimmer-1.5-30B-assistant` through the web admin page (`http://127.0.0.1:8000/admin`) rather than the menu-bar window.
- **Vok `0.6.6` 60-second stalls on shared short prefixes:** Affected **Vok 0.6.6** on Muse-Glimmer-1.5-30B when DFlash-2 was enabled and concurrent requests shared a prefix up to 384 tokens; fixed in **Vok 0.6.7**. Upgrade to `0.6.7` or newer if you run parallel agents that share a system prompt.
- **Slow first token on 200K–1M prompts:** Because Muse-Glimmer-1.5-30B is dense, cold prefill of hundreds of thousands of tokens is slow on one consumer GPU. **Fix:** keep a stable system prompt and repository prefix so prompt/KV caching reuses prior work on follow-up turns.

## Serving in production

1. **Bind locally or put auth in front:** `vok serve` binds to `127.0.0.1:8000` by default. If you expose a server on a LAN, place it behind a reverse proxy with TLS and bearer tokens (or use an engine's built-in API key flag).
2. **Pin versions and checksums:** Every engine above ships weekly. Pin the exact engine release and verify model SHA-256 checksums (`SHA256SUMS.txt` is included in `vok-sh/Muse-Glimmer-1.5-30B-Vok`).
3. **Budget for long-prompt tail latency:** Under 32 concurrent agents on Vok 0.6.7, short prompts wait ~1 s, while a fresh 7,200-token prompt waits 6–7 s. Set client timeouts above 60 s and enable prompt caching so agents reuse the repo prefix.
4. **Watch VRAM and temperature:** Unlike MoEs that offload layers to RAM, a 30B dense model keeps the GPU under heavy sustained draw — **504 to 579 W** across Vok 0.6.7's RTX 5090 runs on [VokBench](/llm?model=muse-glimmer-1.5-30b&gpu=nvidia-geforce-rtx-5090) (and 406 W on Basalt 0.10.0's 1-user chat run). Check cooling and power limits before running 24/7.
5. **Run offline when needed:** With Vok, set `VOK_OFFLINE=1` after `vok pull` so no network calls leave the host.

## Measure it yourself

Every VokBench number in this post comes from the open `ai/endpoint` harness inside `vok bench`. You can run the exact same test against any OpenAI-compatible server (Vok, Basalt, llama.cpp, vLLM, SGLang, seppia, Ollama, oMLX):

```sh
# One user across chat, prose, code, and JSON
vok bench run ai/endpoint -- \
  --url http://127.0.0.1:8000 --suite full --concs 1 --no-thinking

# Multi-user sweep (4, 8, 16, 32 concurrent users)
vok bench run ai/endpoint -- \
  --url http://127.0.0.1:8000 --suite full --concs 4,8,16,32 --no-thinking
```

To publish your run to VokBench, run `vok bench login` first. Always report **all-answer medians** (not cherry-picked code-only runs), engine version, quantization, KV cache type, context size, and date.

## FAQ

**Does Muse-Glimmer-1.5-30B run on a 16 GB GPU?**
Yes, with trade-offs (untested by us). On a 16 GB Blackwell card (RTX 5080 / 5070 Ti), Basalt's `STQ-3.00bpw-Attn3.50` pack (13.86 GiB) fits model, DFlash-2, vision, and 128K `int8` KV in VRAM per Basalt's docs. On other 16 GB GPUs, use llama.cpp with Unsloth `UD-Q3_K_XL` (14.12 GB, text-only) or `UD-IQ4_XS` (15.68 GB, text-only, tight).

**Does it beat Qwen4-35B-A3B?**
They have different strengths. Meta's model card reports higher agentic coding scores for Muse-Glimmer-1.5-30B (DeepSWE v1.1 74.1% vs 63.0%, using 66.2K vs 205.1K output tokens — ~68% fewer). Because Qwen4-35B-A3B is a 3B-active sparse MoE rather than a 30B dense model, it prefills very long prompts much faster.

**Why is Vok's package text-only?**
`vok-sh/Muse-Glimmer-1.5-30B-Vok` omits the 1.8B vision tower to leave more VRAM for multi-agent KV cache. If you need screenshot, chart, or video input, use Basalt, llama.cpp (`--mmproj`), vLLM, SGLang, Ollama, LM Studio, or oMLX.

**Can I use Muse-Glimmer-1.5-30B commercially in the EU?**
The weights are under standard Apache 2.0 with no regional exclusion in `LICENSE`, paired with Meta's `USAGE_POLICY.md` (18+ intended, prohibited uses listed above). Have your team review both files and local regulations before shipping.

## Sources

- Meta model card, `config.json`, `LICENSE`, `USAGE_POLICY.md`, and `GETTING_STARTED.md`: [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (checked 2027-01-01)
- Meta announcement: [Muse Glimmer 1.5: Pushing the Frontier of Local Agentic Models](https://research.meta.ai/blog/muse-glimmer-1-5) (2026-12-18)
- Official quantized packs: [NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), [muse-inference](https://github.com/meta-models/muse-inference)
- VokBench RTX 5090 runs: [bench.vok.sh — Muse-Glimmer-1.5-30B on RTX 5090](/llm?model=muse-glimmer-1.5-30b&gpu=nvidia-geforce-rtx-5090) (checked 2027-01-01)
- Vok docs & release: [Run Muse-Glimmer-1.5-30B on one RTX 5090](https://vok.sh/docs/guides/muse-glimmer), [Local AI on 32 GB of VRAM, 64 GB of RAM and a PCIe 5.0 SSD](https://vok.sh/docs/guides/local-ai-32gb), [vok-sh/Muse-Glimmer-1.5-30B-Vok](https://huggingface.co/vok-sh/Muse-Glimmer-1.5-30B-Vok), [Vok v0.6.7 release](https://github.com/vok-sh/vok/releases/tag/v0.6.7)
- Basalt docs & packs: [jesdga95/basalt `docs/models/museglimmer.md`](https://github.com/jesdga95/basalt/blob/main/docs/models/museglimmer.md), [Basalt v0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0), [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt), [STQ packs](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt)
- llama.cpp & Unsloth: [llama.cpp v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0), [PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153), [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154), [Unsloth Muse Glimmer 1.5 guide](https://unsloth.ai/docs/models/muse-glimmer)
- vLLM & SGLang: [vLLM v0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0), [vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696), [SGLang v1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1), [SGLang Muse Glimmer 1.5 cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/Meta/MuseGlimmer1.5)
- seppia: [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) (`v0.8.7`)
- Ollama, LM Studio, and MLX: [Ollama `muse-glimmer-1.5:30b`](https://ollama.com/library/muse-glimmer-1.5:30b), [ollama#21108](https://github.com/ollama/ollama/issues/21108), [LM Studio Muse Glimmer 1.5](https://lmstudio.ai/models/muse-glimmer-1.5), [oMLX](https://github.com/jundot/omlx), [mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit)
