# Local models for llama.cpp and Whisper

Open **Recipes** and press **A** or **/**. Try a family name such as `gemma`, a term such as `coder` or an exact recipe ID. **Enter** opens the selected card. Review the files, disk and device before confirming an installation.

```sh
shoo recipe search gemma
shoo run gemma4-12b --device cpu --dry-run
shoo run qwen4-35b --device 0 --dry-run
shoo run whisper-large-v3-turbo --device cpu --dry-run
```

The **ID** opens the recipe file. **Model** links to the exact upstream revision. The size includes the chosen weights, all shards and any projector or speech metadata. It excludes shared engines, the download cache and temporary storage. Disk size and peak RAM or VRAM can differ significantly.

The GGUF recipes use the shared [CPU](../registry/engines/llama-cpu/package.toml) or [CUDA](../registry/engines/llama-cuda/package.toml) build of [llama.cpp b13708](https://github.com/ggml-org/llama.cpp/releases/tag/b13708). Image input uses a [separate projector](https://github.com/ggml-org/llama.cpp/blob/b13708/tools/mtmd/README.md) from the same revision. The vision recipes also accept text. For image generation, see the [image recipes](image-runtime.md).

Recipes with **8k** and **16k** profiles start at a 4,096-token context. Their automatic CUDA thresholds use the file size rounded up to whole GiB plus 3 or 6 GiB respectively. The [recommendation](recipe-sources.md#write-a-recipe) also takes current free VRAM into account and highlights at most one recipe per workload. Check current free memory before starting. Use **P** on the recipe card to choose a profile manually. These settings are starting points without hardware benchmark results.

## Chat, code and reasoning

| ID | Model | Precision | Files | License |
| --- | --- | --- | ---: | --- |
| [`qwen-chat`](../registry/recipes/qwen-chat.toml) | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Q4_K_M | 469 MiB | Apache 2.0 |
| [`lfm3-1-7b`](../registry/recipes/lfm3-1-7b.toml) | [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) | Q4_K_M | 1.02 GiB | LFM 1.0 |
| [`smollm3-3b`](../registry/recipes/smollm3-3b.toml) | [SmolLM3 3B](https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/tree/4965cb60b150737b68a0408c36aeefb65078f894) | Q4_K_M | 1.78 GiB | Apache 2.0 |
| [`phi4-mini`](../registry/recipes/phi4-mini.toml) | [Phi 4 Mini Instruct](https://huggingface.co/unsloth/Phi-4-mini-instruct-GGUF/tree/78eb92a46fc37e6b524df991ed9aca9bc6aa7b80) | Q4_K_M | 2.32 GiB | MIT |
| [`qwen3-4b`](../registry/recipes/qwen3-4b.toml) | [Qwen3 4B Instruct 2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) | Q4_K_M | 2.33 GiB | Apache 2.0 |
| [`nemotron3-nano-4b`](../registry/recipes/nemotron3-nano-4b.toml) | [Nemotron 3 Nano 4B](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF/tree/8e81be55c5aa3d63bb82b6ceec62d50805d9e1bb) | Q4_K_M | 2.70 GiB | NVIDIA Nemotron |
| [`llama32-3b`](../registry/recipes/llama32-3b.toml) | [Llama 3.2 3B Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/tree/e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31) | Q8_0 | 3.19 GiB | Llama 3.2 |
| [`llama31-8b`](../registry/recipes/llama31-8b.toml) | [Llama 3.1 8B Instruct](https://huggingface.co/unsloth/Llama-3.1-8B-Instruct-GGUF/tree/600b0020115fd6b17f0752848fe7b5a1be686bcd) | Q4_K_M | 4.58 GiB | Llama 3.1 |
| [`deepseek-r1-8b`](../registry/recipes/deepseek-r1-8b.toml) | [DeepSeek R1 0528 Qwen3 8B](https://huggingface.co/unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF/tree/eb48357c179d34dbf515983f798dfb8752a0f261) | Q4_K_M | 4.68 GiB | MIT |
| [`gpt-oss`](../registry/recipes/gpt-oss.toml) | [GPT OSS 20B](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) | MXFP4 | 11.28 GiB | Apache 2.0 |
| [`gpt-oss-heretic`](../registry/recipes/gpt-oss-heretic.toml) | [GPT OSS 20B Uncensored](https://huggingface.co/bartowski/p-e-w_gpt-oss-20b-heretic-GGUF/tree/7d1cdd0b512682dae86ea5e6064dad760ca76815) | MXFP4 | 11.28 GiB | Apache 2.0 |
| [`lfm25-24b`](../registry/recipes/lfm25-24b.toml) | [LFM2.5 24B A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/tree/d790f111166905bfb36a81e12a403701ac23a1ca) | Q4_K_M | 13.53 GiB | LFM 1.0 |
| [`qwen3-coder-30b`](../registry/recipes/qwen3-coder-30b.toml) | [Qwen3 Coder 30B A3B Instruct](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/ef85c7f175f00be8af4e1de0c14e59ce7e5d0db3) | Q4_K_M | 16.75 GiB | Apache 2.0 |
| [`glm47-flash`](../registry/recipes/glm47-flash.toml) | [GLM 4.7 Flash](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/tree/0d32489ecb9db6d2a4fc93bd27ef01519f95474d) | Q4_K_M | 17.05 GiB | MIT |
| [`nemotron35-lightning-30b`](../registry/recipes/nemotron35-lightning-30b.toml) | [Nemotron 3.5 Lightning 30B A3B](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/tree/75d8aba6a80eb9481ae3802f39ed8abb06d6e2e0) | Q4_0 | 17.60 GiB | [OpenMDW 1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) |
| [`gpt-oss-120b`](../registry/recipes/gpt-oss-120b.toml) | [GPT OSS 120B](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/tree/f59990363fbbb67f01bce03e5e7bf0929e3e320b) | MXFP4 | 59.03 GiB | Apache 2.0 |

## Text and images

| ID | Model | Precision | Files | License |
| --- | --- | --- | ---: | --- |
| [`vision`](../registry/recipes/vision.toml) | [SmolVLM 500M Instruct](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376) | Q8_0 | 520 MiB | Apache 2.0 |
| [`qwen35-0-8b`](../registry/recipes/qwen35-0-8b.toml) | [Qwen3.5 0.8B](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/1c0b5292de5ccd62235595d1557c0d70d46c3d9d) | Q8_0 | 906 MiB | Apache 2.0 |
| [`lfm3-vl-2b`](../registry/recipes/lfm3-vl-2b.toml) | [LFM3 VL 2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849) | Q4_K_M | 1.21 GiB | LFM 1.0 |
| [`qwen35-2b`](../registry/recipes/qwen35-2b.toml) | [Qwen3.5 2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae) | Q8_0 | 2.50 GiB | Apache 2.0 |
| [`qwen35-4b`](../registry/recipes/qwen35-4b.toml) | [Qwen3.5 4B](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c) | Q4_K_M | 3.17 GiB | Apache 2.0 |
| [`gemma4-e2b`](../registry/recipes/gemma4-e2b.toml) | [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/tree/675cff42a74c774d6cb76f76d8eacb49b48c9b93) | Q4_0 | 4.04 GiB | Apache 2.0 |
| [`ministral3-3b`](../registry/recipes/ministral3-3b.toml) | [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/tree/eb599d408350ea2bb60452cb86be7c7b2fc28227) | Q8_0 | 4.19 GiB | Apache 2.0 |
| [`qwen3-vl-8b`](../registry/recipes/qwen3-vl-8b.toml) | [Qwen3 VL 8B Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/f982a07559d4a2f6c8744d840bf6fccab30eea96) | Q4_K_M | 5.38 GiB | Apache 2.0 |
| [`ministral3-8b`](../registry/recipes/ministral3-8b.toml) | [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/tree/0102285ad796bd99af90f58de616092e5630e970) | Q4_K_M | 5.64 GiB | Apache 2.0 |
| [`gemma4-e4b`](../registry/recipes/gemma4-e4b.toml) | [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/tree/4b4a2c1d584be7264f87aac328a1bc739ce81b6c) | Q4_0 | 5.72 GiB | Apache 2.0 |
| [`qwen35-9b`](../registry/recipes/qwen35-9b.toml) | [Qwen3.5 9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) | Q4_K_M | 6.15 GiB | Apache 2.0 |
| [`gemma4-12b`](../registry/recipes/gemma4-12b.toml) | [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/29d097773436b69ff9feafd636ab4cf873786537) | Q4_0 | 6.66 GiB | Apache 2.0 |
| [`nemotron35-bolt-e4b`](../registry/recipes/nemotron35-bolt-e4b.toml) | [Nemotron 3.5 Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB/tree/f42033d1f1cbbb6c01610ee05d33644e7a611f49) | Q4_K_M | 6.68 GiB | OpenMDW 1.1 |
| [`ministral3-14b`](../registry/recipes/ministral3-14b.toml) | [Ministral 3 14B Instruct](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/tree/74fac473c43357d7fb2671713608183cc72496d0) | Q4_K_M | 8.49 GiB | Apache 2.0 |
| [`gemma4-26b`](../registry/recipes/gemma4-26b.toml) | [Gemma 4 26B A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/tree/d1c082be9cf3c8a514acf63b8761f4b41935842e) | Q4_0 | 14.56 GiB | Apache 2.0 |
| [`inkling2-mini`](../registry/recipes/inkling2-mini.toml) | [Inkling 2 Mini](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/tree/0bdc580634ceac4c4d921f452777bf44228de9af) | IQ4_NL | 16.74 GiB | [Apache 2.0](https://huggingface.co/thinkingmachines/Inkling-2-Mini) |
| [`gemma4-31b`](../registry/recipes/gemma4-31b.toml) | [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/tree/59dde24573e7e61570dba08b18a2e1fe246955ed) | Q4_0 | 17.56 GiB | Apache 2.0 |
| [`qwen38-27b`](../registry/recipes/qwen38-27b.toml) | [Qwen3.8 27B](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/04022f64f79dd60cc01a1916a0021683f6bf5a06) | Q4_K_M | 18.66 GiB | Apache 2.0 |
| [`qwen36-35b`](../registry/recipes/qwen36-35b.toml) | [Qwen3.6 35B A3B](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/tree/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a) | Q4_K_M | 19.70 GiB | Apache 2.0 |
| [`qwen4-35b`](../registry/recipes/qwen4-35b.toml) | [Qwen4 35B A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) | Q4_K_M | 31.21 GiB | Apache 2.0 |

## Speech recognition

These multilingual recipes share the [faster-whisper worker](speech-runtime.md). The precision column describes the stored CTranslate2 weights. Runtime precision depends on the selected device.

| ID | Model | Precision | Files | License |
| --- | --- | --- | ---: | --- |
| [`whisper-tiny`](../registry/recipes/whisper-tiny.toml) | [Whisper Tiny](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) | FP16 | 75 MiB | MIT |
| [`whisper-base`](../registry/recipes/whisper-base.toml) | [Whisper Base](https://huggingface.co/Systran/faster-whisper-base/tree/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66) | FP16 | 141 MiB | MIT |
| [`whisper-small`](../registry/recipes/whisper-small.toml) | [Whisper Small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) | FP16 | 464 MiB | MIT |
| [`whisper-medium`](../registry/recipes/whisper-medium.toml) | [Whisper Medium](https://huggingface.co/Systran/faster-whisper-medium/tree/08e178d48790749d25932bbc082711ddcfdfbc4f) | FP16 | 1.43 GiB | MIT |
| [`whisper-large-v3-turbo`](../registry/recipes/whisper-large-v3-turbo.toml) | [Whisper Large V3 Turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo/tree/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf) | FP16 | 1.51 GiB | MIT |
| [`whisper`](../registry/recipes/whisper.toml) | [Whisper Large V3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/edaa852ec7e145841d8ffdb056a99866b5f0a478) | FP16 | 2.88 GiB | MIT |

## File selection

- The [Qwen4 GGUF manifest](../registry/models/qwen4-35b/package.toml) keeps three consecutive shards and the image projector together. The smaller first shard alone cannot run the model. The [Basalt recipe](../registry/recipes/qwen4-basalt.toml) uses a separate build and weight format.
- The [Gemma 4 family](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) uses Google's QAT exports. Other families include conversions by ggml-org, Unsloth and the model authors. Check the upstream model terms before use.
- Each [model package](../registry/models/) pins the upstream revision, file sizes and SHA-256 digests. The [offline checks](../tests/test_bundled_gguf.py) exercise plan resolution and file selection. They do not measure throughput, accuracy or memory use.
