# Package references and recipe files

A package reference names a source and optionally pins a version. A model recipe combines weights, an engine and launch settings. A [service recipe](services.md) supplies a command from personal configuration. Installation and launch are separate actions.

Use [portable recipes](recipe-sources.md) to start directly from a file, URL, GitHub repository or supported model reference. The `run` command expects a recipe when given a GitHub repository. The `install` command preserves the package-manifest behavior for a bare GitHub repository.

## Add from Recipes

Press **A** or **/** in **Recipes**. Select a model or MCP server in [search](screens/find-recipe.png) and press **Enter** or **F2** to view its [recipe card](screens/recipe-preview.png). On a model card, **M** chooses the weights disk and **P** selects a profile. **Enter** on the card opens the installation plan. **R** includes launch in the plan.

You can also enter a local path such as `./recipe.toml`, a public HTTPS recipe URL, `github/OWNER/REPO@TAG` or `hf/OWNER/MODEL` directly. Press **Enter** to read metadata and review the plan. Resolving a remote source can contact its providers.

Check the resolved version, device, sources and permissions. **I** shows file URLs and SHA-256 values. On long plans, scroll to the end. **Esc** cancels. **Y** approves the displayed plan, including any code trust it requests. Model-supplied Python needs separate approval. To inspect an installed recipe later, press **I** in **Recipes**.

## Choose a source

These package references work with `shoo install`. For a standalone package or [package manifest import](sources.md), use the CLI.

| Reference | Resolution |
| --- | --- |
| `shoo/llama-cpp@b13708` | Bundled engine family, exact release, compatible build for the selected device |
| `shoo/llama-cpu@b13708` | A specific bundled CPU build |
| `shoo/python3.12` | [Reuse a Python provider](dependencies.md#one-python-requirement-several-providers) or review a private runtime download |
| `shoo/vllm@0.31.0` | Reuse this version in the configured environment. On a clean machine, review the pinned PyPI wheel |
| `shoo/flux-klein-sdnq` | [Pinned files](packages.md#public-downloads) from the upstream Hugging Face model |
| `shoo/glimmer-source` | Source files and patch at a public Git commit |
| `local/hyperqwen` | Existing local weights and their configured engine |
| `shoo/qwen-05b` | A model package in the bundled registry |
| `qwen-05b` | Current package in the merged local catalog, including approved imports |
| `hf/OWNER/MODEL[@revision]` | Public, ungated Hugging Face model, resolved to a commit |
| `github/OWNER/REPO[@ref]` | One public Shoo package manifest at HEAD, a tag or a full commit SHA |

Brackets denote optional text. Omit them when entering a reference. A registry version must match exactly. A standalone engine without a version prefers the current builds, then tries compatible alternatives from the catalog. A model uses the engine versions pinned by its selected artifact. Existing installations stay pinned until an explicit change.

**Hugging Face.** Shoo can reuse a matching bundled manifest for a pinned revision. For new repositories it checks file metadata, groups complete GGUF shards and attaches an unambiguous projector. Automatic GGUF imports use llama.cpp. Detected files still need compatibility testing. Choose a quantization with `--quant` or a variant ID with `--artifact`. Ambiguous projectors, duplicate basenames and missing weight digests require a reviewed manifest or a different source. Some Whisper CTranslate2 snapshots are supported with an [existing local transcriber](packages.md#speech). Shoo can read small pinned text files to verify their hashes. Automatic import does not run model code or load arbitrary Safetensors pipelines.

**GitHub.** Shoo looks for a root `package.toml` or one package in the repository’s registry. If several are available, use `--package ID` in the CLI. Model dependencies must resolve in the local catalog or through an explicit engine reference. To import several manifests together, [sync the catalog](sources.md#sync-a-github-catalog). A source repository without a Shoo manifest cannot be installed by this provider.

## Preview and approve

These commands preview plans without downloading weights or executables.

```sh
shoo install shoo/llama-cpp@b13708 --device cpu --dry-run
shoo install hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF --quant Q4_K_M --engine shoo/llama-cpp@b13708 --device cpu --dry-run
shoo install github/OWNER/REPO@TAG --package ID --device cpu --dry-run
```

Replace the uppercase placeholders with a public manifest repository, tag and package ID. Use a GPU index or UUID instead of `cpu` for a specific card. Without `--device`, the CLI checks NVIDIA cards in descending order of reported free VRAM, then tries the CPU. Check the selected build and target in the plan. This checks declared requirements and cannot predict peak memory. Use `--storage` with an existing directory to choose a [weights disk](storage.md).

In an interactive terminal, omit `--dry-run` to review and confirm in one session. In a script, repeat the same reference and options with `--confirm FINGERPRINT` using the reviewed plan’s `fingerprint`. Without explicit confirmation, noninteractive input produces a preview. Changed plans require another review.

## Share a model recipe

Save this [bundled example](../registry/recipes/qwen-chat.toml) as `./recipe.toml`.

```toml
name = "Qwen Chat"
engine = "shoo/llama-cpp@b13708"
weights = "hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67"
quant = "Q4_K_M"

[settings]
context = 4096
```

Only `name` and `weights` are required. Shoo checks for conflicts with saved recipes. It can reuse a matching installation. The optional `engine` selects a catalog ID, a bundled engine family or an unambiguous `github/OWNER/REPO@ref` engine manifest. Put `quant` or `artifact` and any engine choice in the file. The optional `[settings]` table overrides the model profile for the chosen device.

```sh
shoo install ./recipe.toml --device cpu --dry-run
```

After reviewing and confirming the plan, use `shoo recipe run "Qwen Chat" --dry-run` to inspect the launch. A [device preset](presets.md) can later capture this recipe running alongside other models.

## Trust boundaries

Registry approval stores metadata only. An install confirmation approves the listed executable builds for sandboxed use. Check the issuer and full release details before granting trust. Hashes protect integrity and cannot establish that code is safe. Remote metadata may remain in the local catalog if the subsequent installation fails. The installer does not execute setup scripts or request root privileges. Managed programs require [isolation](packages.md#execution-and-isolation). The `run` command combines installation and launch in a single review.

For engine packaging, see [native manifests](packages.md#package-a-native-engine) and [local packages and Python providers](dependencies.md). The [local vLLM package](../registry/local/vllm.toml) uses the configured launcher and its existing Python environment. Its detected distribution version cannot identify every local patch.
