# Strata and Basalt

Shoo ships two text generation recipes for Linux x86-64 and NVIDIA. Search for **Strata** or **Basalt** in Recipes. The CLI uses the same documents.

```sh
bin/shoo recipe search Strata
bin/shoo recipe search Basalt
bin/shoo run muse-strata --dry-run
bin/shoo run registry/recipes/qwen4-basalt.toml --dry-run
```

Omit `--dry-run` in a terminal to review the plan, approve the exact code versions and start the model. Add `--device 0` to choose a specific GPU. A recipe never authorizes eviction of a running model. When the instance is ready, use its package ID as `model` in requests to the Shoo gateway at `http://127.0.0.1:8410/v1/chat/completions`.

| Recipe | Weights | Pinned server | Device checks |
| --- | --- | --- | --- |
| [muse-strata](../registry/recipes/muse-strata.toml) | [Muse Glimmer 1.5 30B INT4 Q4_K](../registry/models/muse-strata/install.toml) | [Niko1221/Strata v0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42), control and Glimmer components 0.1.94 | CUDA 13, driver 580+, AVX2, FMA, F16C and a [supported CUDA architecture](https://github.com/Niko1221/Strata/blob/v0.2.42/tools/packaging/glimmer/build.py) |
| [qwen4-basalt](../registry/recipes/qwen4-basalt.toml) | [Qwen4 35B A3B NVFP4](../registry/models/qwen4-basalt/install.toml) | [jesdga95/basalt v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) | [Blackwell CC 12.0, CUDA 13, driver 580.95.05+, AVX2, glibc 2.38+, GLIBCXX_3.4.32](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/platforms.md) and system CPython 3.12–3.14 |

Both servers use one selected GPU. Strata exposes a CPU feed-forward layer setting and KV precision. Basalt can place [Qwen4 experts in RAM](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/models/qwen4-35b-a3b.md) and read the n-gram table from storage. Use a fast SSD. Neither recipe promises a memory fit or a measured speed. Only synthetic packages have been exercised through these adapters.

## Use another release of a model

A [recipe](references.md) can select a standalone Basalt pack in a public Hugging Face repository.

```toml
name = "Qwen4 NVFP4"
weights = "hf/jesdga/Qwen4-35B-A3B-Basalt"
engine = "shoo/basalt@v0.11.0"
quant = "NVFP4"

[settings]
context = 8192
```

For a repository containing only Basalt packs, Shoo recognizes `.basalt` automatically. With several quantizations, use `quant` or `artifact` to select one. Use the Strata adapter explicitly for [a supported Muse Glimmer GGUF](https://github.com/Niko1221/Strata/blob/v0.2.42/terminal/strata_control/glimmer_family.py). This selects the main GGUF and omits the optional draft and image projector. Other Strata families use different native components and file layouts.

```toml
name = "Glimmer text"
weights = "hf/meta-models/Muse-Glimmer-1.5-30B-GGUF"
engine = "shoo/strata@v0.2.42"
quant = "INT4-Q4_K"

[settings]
context = 8192
cpu_ffn = -1
```

Explicit remote lookup reads public metadata and pins file digests. Compatibility inferred from filenames needs a hardware check. A direct reference follows the latest revision unless it ends in `@<full-commit>`. Use the bundled documents above for a reproducible installation.

## Runtime lifecycle

- Shoo downloads the [Strata](../registry/accelerators/strata.toml) or [Basalt](../registry/accelerators/basalt.toml) files from the original release. The Basalt server uses compatible wheels selected from its [upstream lock](https://github.com/jesdga95/basalt/blob/v0.11.0/uv.lock) plus [cuBLAS 13](https://pypi.org/project/nvidia-cublas/13.0.2.14/) if compatible system libraries are absent. Review the upstream licenses and code before approval. Hashes establish file integrity only.
- The private Shoo cache stores compressed files by SHA-256 and remembers approval for that exact set. Different recipes can reuse them. Removing a model leaves the runtime cache available. A changed file set or a missing approval needs a new review. Reinstalling can repair corrupt downloads.
- At launch, the sandbox rechecks the mounted weights and archive hashes before unpacking them in a private temporary filesystem capped at 3 GiB. Extracted programs and Python modules disappear when the instance exits. This costs startup time and some system RAM. Setup uses pinned archives and never invokes an upstream installer.
- A private loopback bridge carries the HTTP API. The sandbox has no external network, home directory or credential mounts. The gateway waits for `loaded` in `/health`. The [Strata server](https://github.com/Niko1221/Strata/blob/v0.2.42/terminal/serve/server.py) receives the internal model ID in a generated JSON file. The [Basalt server](https://github.com/jesdga95/basalt/blob/v0.11.0/serve/server.py) receives it through `--alias`.
