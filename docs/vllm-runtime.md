# Portable vLLM

On a clean Linux x86-64 installation with glibc 2.34 or newer, an NVIDIA GPU and a CUDA 13 capable driver, preview the public Qwen recipe before installing it.

```sh
bin/shoo run hyperqwen-original --device 0 --dry-run
bin/shoo run hyperqwen-original --device 0 --wait
```

The [original](../registry/recipes/hyperqwen-original.toml), [prepared](../registry/recipes/qwen-fast.toml) and [uncensored](../registry/recipes/hyperqwen-uncensored.toml) recipes share one environment. A configured HyperQwen launcher keeps its existing behavior. Without that launcher Shoo selects [vLLM 0.31.0](https://pypi.org/project/vllm/0.31.0/) and a matching [Python 3.12 provider](dependencies.md). The portable server uses the standard [vLLM CLI](https://docs.vllm.ai/en/v0.31.0/cli/serve/), eager execution, Safetensors and loopback only. Vision defaults to off. GPU vision and CPU offload of model weights are separate settings. Custom HyperQwen scripts, speculative decoding and CPU vision placement are outside this adapter.

## What gets installed

The [wheel manifest](../registry/runtimes/vllm-cp312.toml) pins 199 Linux wheels by direct PyPI URL, byte length and SHA-256. They total about 3.65 GiB before cache reuse, excluding model files, a possible Python download and extracted files. Allow space for both the archives and the installed libraries. The host still needs working bubblewrap with user namespaces, the NVIDIA driver and the system compiler and headers for kernels compiled at runtime.

The plan covers the selected GPU, the exact runtime and the weights. Shoo probes isolation before downloading code and stages a private environment under the package store. It checks each wheel and the imported files against its RECORD table before activating a generation and again at launch. Wheel startup hooks run only in the isolated interpreter. There is no host pip installation. The service receives read-only weights, the selected GPU, temporary workspaces and a private network namespace. The sandbox disables usage reporting and Hugging Face network access.

## Verification scope

The wheel selection was checked against [PyPI distribution metadata](https://docs.pypi.org/api/json/) for CPython 3.12 on Linux x86-64, including transitive requirements, version constraints and requested extras. To refresh it, select a non-yanked compatible wheel for each dependency, evaluate that wheel's `.metadata` requirements for the target interpreter, and pin the resulting complete graph. Recheck the CUDA and Torch versions together.

The three pinned model configurations declare `Qwen3_5ForConditionalGeneration`, listed in the [vLLM architecture table](https://docs.vllm.ai/en/v0.31.0/models/supported_models/), with compressed-tensors quantization. The [fixture tests](../tests/test_vllm_store.py) check planning, integrity failure, shared runtime reuse and the final sandbox command using generated files. The published wheel set still needs a clean installation and inference tests on the target GPUs. The architecture match alone cannot establish memory fit, kernel support or output quality.
