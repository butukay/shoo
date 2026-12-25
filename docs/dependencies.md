# Local packages and shared dependencies

A recipe chooses an engine. A package declares the runtime it needs. Each launch chooses a device. GPU UUIDs and installation directories stay out of package references.

## Inspect this installation

```sh
shoo package list --local
shoo package list --local --json
shoo install shoo/python3.12 --dry-run
shoo install shoo/vllm@0.31.0 --dry-run
shoo install registry/recipes/hyperqwen.toml --device 0 --dry-run
```

In **Dependencies**, select an installed component and press **Enter**, **I** or **F2** to inspect its provider, dependencies and shared files. To install the [HyperQwen recipe](../registry/recipes/hyperqwen.toml) in the TUI, press **A** in **Recipes** and enter the file path. For the CLI example above, omit `--dry-run` to review and save it without starting a service.

A [local manifest](../registry/local/hyperqwen.toml) binds an ID to an existing engine or model. Paths, command lines, environment variables, credentials and GPU UUIDs stay in the local configuration. Local manifests cannot introduce commands. The installer checks the binding again at confirmation. It leaves local ownership, startup policy and disk placement intact. When a binding is absent, a direct `shoo/ID` install can offer its [public distribution](packages.md#public-downloads). A `local/ID` always requires an existing installation. A recipe that needs a local launcher still checks that launcher.

| Engine reference | Bound weights |
| --- | --- |
| `shoo/prismml-local` | `shoo/bonsai-2-5-27b` with MTP and projector |
| `shoo/glimmer` | `shoo/muse-glimmer-1-5-30b` with DFlash and projector |
| `shoo/vllm` | `shoo/hyperqwen`, `shoo/hyperqwen-original`, `shoo/hyperqwen-uncensored` |
| `shoo/ollama` | `shoo/gpt-oss-20b`, `shoo/gpt-oss-20b-uncensored` |
| `shoo/imagegen` | `shoo/klein-4b`, `shoo/krea-2-turbo`, `shoo/moss-orbitquant`, `shoo/moss-bf16` |
| `shoo/whisper` | `shoo/whisper-large-v3` |
| `shoo/llama-linux` | Existing llama.cpp binary. GGUF roots and additional bindings come from the local configuration. |

The same local IDs accept a `local/` prefix. Personal MCP commands belong in [service recipes](services.md). Multiple services can use one Python environment. The interpreter's **Used by** list includes the corresponding `service/NAME` IDs. ImageGen is the engine behind the image recipes. Its custom pipelines keep their separate launch-time consent checks.

For an upstream installation, [Bonsai](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf) and the [PrismML CUDA 13.3 build](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476) have separate managed IDs `shoo/bonsai-27b` and `shoo/prismml`. The [llama.cpp b11429 CUDA release](https://github.com/ggml-org/llama.cpp/releases/tag/b11429) is available as `shoo/llama-cpp@b11429`. A package version alone cannot prove that a private binary or patched model matches a published build. Choosing a managed release can create a second copy, so use the local ID to keep the current files. For the [Glimmer snapshot](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), `shoo package verify shoo/muse-glimmer-1-5-30b` compares the three weight files against upstream digests. This explicit command reads the full files. With no upstream hash, local verification reports a presence check only.

## One Python requirement, several providers

An engine or stdio MCP author can put this line at the top level of `package.toml`, before any fetch tables. A native engine can also include [pinned library archives](packages.md#package-a-native-engine).

```toml
dependencies = ["shoo/python3.12"]
```

The suffix specifies CPython major and minor. Shoo supports 3.11 through 3.14. A package can request one Python ABI. Python 3.14 cannot satisfy 3.12.

| Reference | Resolution |
| --- | --- |
| `shoo/python3.12` | Prefer an existing interpreter, then a shared private build. Offer a pinned upstream archive if both are missing. |
| `local/python3.12` | Require an installed interpreter, regardless of package manager. |
| `pacman/python3.12`, `apt/python3.12`, `dnf/python3.12` | Require an installed interpreter with matching ownership metadata. |

Existing applications keep the interpreter referenced by their environment. Independent requests check standard binary directories, uv installations, the Shoo interpreter and known launcher environments. Discovery inspects Linux ELF64 metadata on x86-64 or AArch64. It never executes a candidate, evaluates shell configuration, follows arbitrary PATH entries or invokes a system package manager. Available pacman, dpkg and RPM SQLite file indexes help identify the provider. Uncertain ownership is reported as local. A usable binary and matching ABI still need runtime testing.

The fallback uses [Astral's pinned standalone release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215) for Linux x86-64 with glibc. Each [runtime manifest](../registry/runtimes/python3.12.toml) specifies version, URL, size and SHA-256. A plan includes the provider and download size. Installation requires approval of the concrete plan. Changing providers invalidates the plan. To review a private build, use `shoo install shoo/python3.12` or include it in the parent package plan.

Within the managed sandbox, the application receives the selected executable in `PYTHON`. The installer never modifies system Python, the user’s PATH, existing virtual environments or site-packages. A private build lives in the content-addressed package store and remains available after removal of a dependent. Shoo keeps its archive for verification. Shared runtime storage currently stays on the default disk. No system package installation, pip bootstrap or automatic environment repair is performed. Installing the interpreter alone cannot recreate a patched vLLM build or a model-specific Python environment.
