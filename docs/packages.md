# Models, tools and shared dependencies

## Install from Recipes

In **Recipes**, press **A** or **/** to [find a model or MCP server](screens/find-recipe.png). Select a result with **↑ ↓**. The summary updates offline. Press **Enter** or **F2** to [inspect the recipe](screens/recipe-preview.png). On a model card, use **P** to choose a profile or **M** to choose a disk for new weights.

Press **Enter** on the card to review installation only, or **R** to include startup. Check the [plan](screens/review-recipe.png), including the requested permissions. **I** shows file URLs and SHA-256 digests. **Esc** cancels the review. After installation, select the recipe in **Recipes** and use **I** for [details](screens/recipe-info.png) or **Enter** to start it.

For custom settings or another weight variant, press **Ctrl-N** in recipe search to [build a model recipe](presets.md#build-a-model-recipe). To download a standalone package or [import catalog metadata](sources.md), use the CLI.

## Interrupt and resume a download

The terminal shows the current file, progress, transfer rate and estimated time remaining when available. Press **Ctrl-X** during a transfer in the TUI or **Ctrl-C** on the command line. The CLI writes progress to an interactive stderr so scripts can read stdout.

Run the same installation again to continue. Shoo keeps a private partial file in the cache on the destination disk. It rechecks the prefix, asks the upstream server for the remaining range and verifies the complete size and SHA-256 before activation. A server that does not support ranges can require a fresh download. A damaged prefix also triggers a clean retry. A stalled connection can take up to 30 seconds to time out while waiting for headers.

## Manage installed components

**Dependencies** shows installed components and detected local files. **F** filters by Weights, Engines, MCP or Runtimes & libraries. **S** opens [installed search](screens/package-search.png). **Ctrl-U** clears the query and **Esc** returns to the previous selection.

Press **Enter**, **I** or **F2** to inspect a component. The **Source** column identifies its provider. An arrow next to the version indicates an update. An exclamation mark indicates a problem. The [update command](#update-recover-or-remove) is available in the CLI.

Use **M** to [move a managed package](storage.md#move-an-installed-package) offline, **Z** to roll back or **D** to remove it. Select installed weights and press **Space** to mark a benchmark case or **T** to pick a profile first.

## Public downloads

The [component details](screens/upstream.png) show the original project and exact version when known. Reading these links stays offline. To inspect or install a standalone distribution, use its public ID in the CLI.

```sh
shoo package sources
shoo package sources hyperqwen-original --json
shoo install shoo/muse-gguf --dry-run
shoo install shoo/flux-klein-sdnq
shoo package verify flux-klein-sdnq
```

The [source map](../registry/origins.toml) links a local binding to a public
distribution. It makes no claim that a private build or local edits match the
public files. **Version** shows the installed version when known. To compare a
local model against the linked files, use `shoo package verify shoo/ID`. This
explicit check can read many gigabytes. A base-only link reports the difference
without hashing a modified model. Executable bindings check presence only.

| Public ID after `shoo/` | Contents |
| --- | --- |
| `bonsai-27b`, `prismml`, `llama-cuda@b11429` | Managed model and native builds with existing launch adapters |
| `bonsai-gguf` | Bonsai weights and vision projector using the configured PrismML binary |
| `muse-gguf` | Muse Glimmer model, DFlash draft and vision projector |
| `qwen-fast`, `qwen-original`, `qwen-uncensored` | Third-party prepared weights, the unmodified base used for local preparation, and the uncensored variant |
| `oss-20b-gguf`, `oss-heretic-gguf` | [GPT OSS 20B MXFP4](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) and [Heretic GGUF](https://huggingface.co/bartowski/p-e-w_gpt-oss-20b-heretic-GGUF/tree/7d1cdd0b512682dae86ea5e6064dad760ca76815) using the configured llama.cpp binary |
| `oss-20b-ollama` | Optional standalone Ollama manifest and layers |
| `flux-klein-sdnq`, `krea-turbo-sdnq`, `moss-w4a8`, `moss-sft` | Selected image model files including required subdirectories |
| `whisper-large-ct2` | Five CTranslate2 files. A matching configured Whisper transcriber enables a recipe |
| `ollama-linux`, `glimmer-source`, `hyperqwen-source` | Linux archive, source and patch, or upstream launcher and preparation sources |
| `vllm-wheel`, `diffusers`, `faster-whisper` | Upstream Python wheels. Existing service wrappers and their environments remain separate |

Standalone file sets download to a private, versioned directory with a
receipt. The plan reports total bytes before cache reuse. Only a confirmed
transaction fetches content. Reinstallation verifies and reuses matching files.
The installer never executes these files, extracts archives, runs pip or changes
an existing launcher. Use **F2** to locate the active directory. Use **M** to
move a managed copy or **Z** to restore its previous verified revision.

## Launch weights from a package

For a complete installation, use [Recipes → /](recipe-sources.md) or `shoo run ID`. The [speech worker](speech-runtime.md), [image worker](image-runtime.md) and [vLLM](vllm-runtime.md) can provision dependencies on a clean installation. [Strata and Basalt](accelerators.md) have pinned server builds. The standalone file-set operation below is useful for storing weights independently.

A bundled weight manifest can supply a `[recipe]` with a model ID, an adapter
and format labels. Shoo pairs the installed receipt with the existing engine
in the corresponding configuration section. The recipe becomes available
under **Recipes**. The manifest cannot supply a command or environment.
For example, the [GPT OSS package](../registry/downloads/oss-20b-gguf.toml)
uses the existing `[llama]` launcher.

```sh
shoo install shoo/oss-20b-gguf
shoo start oss-20b-gguf 0 --dry-run
shoo start oss-20b-gguf 0
```

A managed recipe takes precedence over its corresponding discovered weights.
Removing that installation leaves the original files available for discovery.
The GPT OSS recipes use llama.cpp directly, so they require no Ollama daemon.
The GPT OSS and Heretic distributions can differ from installed Ollama tags.
The public model IDs and the older client names remain usable.

Shoo checks the receipt, file list and SHA-256 digests before launch. The
first check can take several seconds for large models. The vLLM adapter
selects Safetensors and disables the optional pickle-based draft vocabulary.
The original and uncensored variants default to an 8192-token context on
large GPUs with speculative decoding disabled. These are conservative defaults
without a local performance claim.

A user-configured ImageGen plugin needs a matching models.json entry. Without that plugin, Shoo uses its [built-in worker](image-worker.md).
Shoo exposes the selected snapshot as a private Hugging Face cache inside
bubblewrap. The plugin cannot download missing files. Each MOSS launch
requires separate consent for that model code, version and GPU. Ordinary
SDNQ snapshots use the same isolation without a custom code prompt.
Whisper Large V3 uses the Shoo speech worker.

## Add a file set

To add a file set, follow the [Klein manifest](../registry/downloads/flux-klein-sdnq.toml).
Its filename supplies the public ID. Use a full commit for `hf` or `git`, an
exact GitHub release tag for `release`, an exact project version and official
wheel URL for `pypi`, or a tag plus a digest-pinned manifest and layers for
`ollama`. Include the relative path, byte count and SHA-256 of every file.
Add a mapping only for a corresponding known binding. Use a qualified variant
when the public scope differs. Run `shoo package validate` before sharing a recipe.

## Install from the terminal

Shoo requires Linux, Python 3.11 or later, and a systemd user session to run services. The registry ships package manifests for x86-64 builds with glibc. Executable packages require unprivileged [bubblewrap](https://github.com/containers/bubblewrap) with user namespaces enabled and support for `--disable-userns`. Stdio servers also require GNU `timeout`.

Choose a model by package ID. This example uses system RAM.

```sh
shoo package validate
shoo package list
shoo package plan qwen-05b --device cpu
```

The plan lists upstream URLs, file sizes, SHA-256 digests, hardware requirements and required approvals. Review the sources. Substitute the plan’s `trust` value for `TOKEN` to authorize that code version in the sandbox. Omit `--trust` when the field is empty. You can pin the complete plan with `--expected` and the value of `fingerprint`.

```sh
shoo package install qwen-05b --device cpu --trust TOKEN
shoo start qwen-05b cpu --wait
shoo stop cpu
```

Use a GPU index or UUID instead of `cpu` to choose a card. Without `--device`, the package CLI tries the NVIDIA GPU with the most free memory and can fall back to CPU during planning. An explicit device is honored. To combine installation and launch, review `shoo start qwen-05b 0 --dry-run` and then use `shoo start qwen-05b 0 --install --trust TOKEN --wait` if that plan needs code approval.

## Package a native engine

Start from [llama-cpu](../registry/engines/llama-cpu/package.toml). The author publishes a manifest in the registry and points to a versioned upstream release. Shoo supplies the launch adapter. Here is the CPU package with its [download step](../registry/engines/llama-cpu/install.toml) inlined.

```toml
schema = 1
id = "llama-cpu"
kind = "engines"
version = "b13708"
label = "llama.cpp · CPU"
entry = "llama-server"
adapter = "llama.cpp"
requirements = { arch = "x86_64", device = "cpu" }

[[fetch]]
name = "llama-b13708-bin-ubuntu-x64.tar.gz"
url = "https://github.com/ggml-org/llama.cpp/releases/download/b13708/llama-b13708-bin-ubuntu-x64.tar.gz"
size = 24833127
sha256 = "547db3d043ef0ceaebd7cd1712b47fdb7031659474bbc95c065efc0cba1a26b3"
```

1. Give each build its own directory under `registry/engines/<id>/`. Choose an existing adapter that understands the server’s arguments and health endpoint. A new protocol needs an adapter in Shoo. The manifest cannot supply launch scripts.
2. Check the exact release, filename, size and digest against the upstream publisher. Each fetch downloads a GitHub release `.tar.gz` directly. Keep the executable named by `entry` and all required `lib*.so*` files in the archives. The installer uses a flat directory, so filenames must be unique.
3. For an accelerator build, declare its hardware requirements and any extra libraries. The [standalone CUDA example](examples/llama-cuda.toml) declares `dependencies = ["shoo/llama-cudart@b13708"]`. The [pinned library file](../registry/libraries/llama-cudart@b13708.toml) contains only `[[fetch]]` steps. Shoo expands these into the engine’s install plan and verifies the resulting files together. Each library reference needs a matching bundled `registry/libraries/<id>@<version>.toml`. The [existing CUDA package](../registry/engines/llama-cuda/install.toml) keeps both downloads inline for older clients. Both forms resolve to the same files and consent digest.
4. To offer one name for alternative builds, add an entry in [engines.toml](../registry/engines.toml). Use an unused family name and list builds of one adapter in preference order. Each build belongs to at most one family.

```toml
llama-cpp = ["llama-cuda", "llama-cpu"]
```

`shoo/llama-cpp@b13708` selects a compatible member for the chosen device. Model manifests pin concrete build IDs and versions. Recipes can use the family name. The same installed build serves all recipes that select it.

```sh
shoo package validate
shoo install shoo/llama-cpp@b13708 --device cpu --dry-run
shoo install shoo/llama-cpp@b13708 --device 0 --dry-run
```

Use the GPU example on a machine with a suitable NVIDIA card. A dry run checks the declared constraints and shows the planned sources. Actual server startup, library compatibility and hardware support need separate testing.

## Shared dependencies

Use [local bindings and runtime providers](dependencies.md) to reuse existing engines, tools and CPython. An engine or MCP manifest may request `dependencies = ["shoo/python3.12"]`. The plan records the chosen interpreter and shows its provider alongside its version.

Qwen2.5 and [SmolVLM](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376) use the same pinned runtime on the same device type. SmolVLM adds its own weights and matching projector.

```sh
shoo package plan smolvlm-500m --device cpu
shoo package install smolvlm-500m --device cpu
shoo package verify smolvlm-500m
shoo start smolvlm-500m cpu --dry-run
```

After the Qwen CPU installation above, the SmolVLM plan shows `reused: true` for the shared dependency. Its download list omits the engine archive. Shoo checks the local files at installation time and mounts the same binary and libraries for both models. Concurrent installers use a lock and recheck the store before transferring or extracting anything.

Each artifact pins an engine ID and version. Two models can use different versions of one engine ID at the same time. Updating one model leaves other versions in place, including the files used by running instances. An installed engine version cannot be replaced with a different manifest under the same ID and version. Older single-version indices are upgraded in memory and saved on the next successful package change.

### Advanced choices

Press **E** on a model recipe in **Recipes** to edit its bindings. **N** creates a copy. The CLI accepts `--artifact`, `--engine`, `--preset` and `--set` where applicable. Use `shoo list --variants` to find installed IDs.

```sh
shoo package plan qwen-05b --device 0 --artifact q8
shoo package install qwen-05b --device 0 --artifact q8 --trust TOKEN_CUDA
shoo start qwen-05b 0 --artifact q8 --preset compact --set context=8192 --dry-run
```

An explicit `--engine` without `--device` plans that build directly, which allows staging packages before choosing a device. Hardware checks run again before launch. The full ID form, such as `pkg/qwen-05b/q8/llama-cuda`, remains available for scripts.

### Speech

All [Whisper recipes](model-catalog.md#speech-recognition) use the [Shoo worker](../shoo/transcriber.py). Each launch uses a private key, read-only model files and an isolated network namespace. Shoo can provision the [worker environment](speech-runtime.md) on a fresh machine. The sandbox needs bubblewrap with user namespaces.

Use `shoo run whisper-tiny --device cpu` for [automatic installation](speech-runtime.md). For an optional manually maintained environment on Linux x86-64 with system CPython 3.14 and uv, run the following from the checkout. Use a new directory. Shoo finds this environment automatically. The [wheel lock](../registry/runtimes/whisper-cp314.lock) pins the Python dependencies for this platform.

```sh
root="${XDG_DATA_HOME:-$HOME/.local/share}/shoo/runtimes/whisper"
uv venv --no-project --python /usr/bin/python3.14 --relocatable "$root/.venv"
uv pip install --only-binary :all: --require-hashes --python "$root/.venv/bin/python" -r registry/runtimes/whisper-cp314.lock
uv pip check --python "$root/.venv/bin/python"
```

For another location, set `root` under `[whisper]` to the directory containing `.venv`. CUDA also needs compatible driver and runtime libraries. If they live outside the environment, set `cuda_runtime` to the directory containing `nvidia/*/lib`. For CPU inference, preview the command below.

```sh
shoo package plan whisper-tiny
shoo package install whisper-tiny
shoo package verify whisper-tiny
shoo start whisper-tiny cpu --dry-run
```

Shoo checks two exact CTranslate2 layouts. [Tiny, Base, Small and Medium](../registry/models/whisper-tiny/package.toml) include `model.bin`, `config.json`, `tokenizer.json` and `vocabulary.txt`. [Large V3 Turbo](../registry/models/whisper-large-v3-turbo/package.toml) uses `vocabulary.json` and `preprocessor_config.json` in place of `vocabulary.txt`. The SHA-256 for `model.bin` comes from [LFS metadata](https://huggingface.co/api/models/Systran/faster-whisper-tiny/revision/d90ca5fe260221311c53c58e660288d3deb8d356?blobs=true). The [installer](../registry/models/whisper-tiny/install.toml) pins SHA-256 values for `config.json`, `tokenizer.json`, and `vocabulary.txt` computed after verifying each text file’s size, revision, and Git blob ID. Shoo checks the directory contents and hashes before launch.

### MCP

In **Recipes**, press **A** and search for `scratch-fs`. Review the server recipe and the requested code permissions before confirming. You can also use the commands below.

The `scratch-fs` server gives each stdio session a private, temporary `/tmp`. Files disappear when the session ends. The server cannot access your home directory. Autostart is disabled.

```sh
shoo package plan scratch-fs
shoo package install scratch-fs --trust TOKEN_MCP
shoo mcp start scratch-fs
shoo mcp status
shoo mcp stop scratch-fs
```

Connect through the gateway at `/mcp/scratch-fs`. See the [client API](api.md).

## Update, recover or remove

Use `update` after reviewing the current package manifest in the local catalog. Shoo uses the same device selection rules as installation. Stop instances of a package before switching its files.

```sh
shoo package plan qwen-05b --device cpu
shoo package update qwen-05b --device cpu --trust TOKEN_NEW
shoo package verify qwen-05b
```

If the new version fails at launch, run `shoo package rollback qwen-05b`. This restores the previous verified model and its matching build. Use `shoo package remove qwen-05b` to remove only its managed files. Other models retain their dependencies. Engines remain available for reuse. Removing an engine explicitly by ID covers all its installed versions. Shoo refuses removal if it would leave any artifact without a compatible build.

Shoo stores the package index, default installations and archive cache under `$XDG_DATA_HOME/shoo/packages-v2`, normally `~/.local/share/shoo/packages-v2`. An existing v1 store stays in place. A separate [weights disk](storage.md) has its own SHA-256 cache. Downloads go to temporary files. Shoo checks their sizes and hashes before caching them. A failed transfer leaves the active version in place. Retry the install to reuse verified files and restart incomplete downloads. The plan’s `bytes` field estimates new downloads before cache hits or repairs. Extracted libraries need additional disk space.

A single atomic index replacement under a lock activates the selected dependencies and weights together. Rollback restores the previous verified files and required engine build. Verification checks integrity and version compatibility. Run the model on the target machine to confirm that the combination works.

Removal keeps verified cache entries for future installs. It deletes only files that match its installation records and hashes. User additions and edits stay on disk. Existing Shoo, Ollama, and Hugging Face directories remain outside package management.

## Execution and isolation

`install.toml` contains declarative download steps. The built-in installer never runs shell scripts, Python, setup hooks, or programs from a downloaded archive. Executable packages require both explicit approval for that version and a launch request. The sandbox verifies SHA-256 digests after mounting files read-only. Changes to an executable component’s manifest require fresh approval. A merged PR, signature, or matching hash alone cannot establish that a program is safe.

The sandbox uses separate namespaces, blocks external networking and nested user namespaces, clears the environment, and drops Linux capabilities. It provides read-only system executables and libraries, private `/proc`, `/dev`, temporary storage, and the selected artifact’s files. CPU and MCP packages have no GPU access. CUDA builds get NVIDIA control devices and the device nodes for the explicitly selected GPU or pair, resolved by UUID. Driver access still carries risks, including memory and compute contention. Review the code before granting access. Shoo refuses to run package code without isolation and limits each invocation to 24 hours.

MCP servers use stdio. For a model, a trusted adapter listens on `127.0.0.1` and relays incoming data through a local socket pair to the service inside the private network namespace. The sandbox never receives the host TCP socket. Local ImageGen Python loaders use a separate `--trust-code` approval and the ImageGen adapter’s restrictions.

## Contribute a package

Create `package.toml` with inline `[[fetch]]` steps or a separate `install.toml` under `registry/models/<id>`, `registry/engines/<id>`, or `registry/mcp/<id>`. Use a unique ID across the entire registry. Start with a lowercase ASCII letter or digit and use only lowercase letters, digits, hyphens, and underscores.

1. In the [model manifest](../registry/models/qwen-05b/package.toml), set `schema = 1`, `id`, `kind`, `version`, `label`, the Hugging Face repository name in `identity`, and its full commit hash in `revision`. The package version and weights revision are independent. Each `[[artifacts]]` entry specifies an ID, quantization, files, and a mapping of engine IDs to exact versions. List the main GGUF or first shard first, then the remaining parts. Include the projector in the list and name it in `projector`. Local Whisper uses only `engines = { whisper-local = "local" }` with one of the CTranslate2 layouts listed above.
2. Add one `[[fetch]]` step per file to the [installer](../registry/models/qwen-05b/install.toml). Use direct Hugging Face resolve URLs pinned to that revision. Take file sizes and SHA-256 digests from the pinned revision’s LFS metadata. For example, compare the [Qwen2.5 0.5B Instruct GGUF files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) with their [metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF/revision/9217f5db79a29953eb74d5343926648285ec7e67?blobs=true).
3. In the [engine manifest](../registry/engines/llama-cuda/package.toml), specify `entry`, an adapter (`llama.cpp`, `PrismML`, or `Glimmer`), and `requirements`. Include architecture, device type, and known limits for `min_cc`, `min_cuda`, and `min_vram` in MiB. Keep an older pinned release of the same engine ID under `registry/engines/<id>/versions/<version>/package.toml`. Its ID and version must match the path. Separate CPU and CUDA builds use different IDs. The [CUDA installer](../registry/engines/llama-cuda/install.toml) and [runtime dependency](../registry/libraries/llama-cudart@b13708.toml) fetch the server and libraries from [llama.cpp b13708](https://github.com/ggml-org/llama.cpp/releases/tag/b13708). The [release API](https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13708) provides sizes and hashes. The minimum compute capability follows the [CUDA configuration](https://github.com/ggml-org/llama.cpp/blob/b13708/ggml/src/ggml-cuda/CMakeLists.txt) and [upstream build workflow](https://github.com/ggml-org/llama.cpp/blob/b13708/.github/workflows/release.yml). For this build, Shoo conservatively requires driver support for CUDA 12.8 or later.
4. For an [MCP package](../registry/mcp/scratch-fs/package.toml), use `adapter = "stdio"`, CPU, and an `args` array. The example uses [MCP Filesystem v0.11.1](https://github.com/mark3labs/mcp-filesystem-server/releases/tag/v0.11.1). Engine and MCP archives must be tar.gz files from a pinned upstream GitHub release. The installer extracts the selected executable and `lib*.so*` libraries with its own paths and permissions. It accepts internal library aliases with simple filenames and rejects special files or links outside the archive.
5. Optional `[[profiles]]` specify `id`, `label`, `options`, and `match` criteria for GPU name and minimum VRAM. Restrict a profile to an `artifact` or `engine` if needed. Use `candidate` for an untested suggestion. Both `third_party` and `verified` require a `source` link to a report reviewers can check against the revision, hardware, and settings. The bundled profiles are candidates. Local benchmark results stay separate. Users can override any profile with `--set` and save device-specific settings.
6. Give each supported device a default in the model manifest. Every choice must refer to a declared artifact, compatible build and valid profile. Include the following tables at the top level, after the identity fields and before any artifact or profile entries.

```toml
[defaults.cpu]
artifact = "q4"
engine = "llama-cpu"
preset = "compact"

[defaults.cuda]
artifact = "q4"
engine = "llama-cuda"
preset = "compact"
```

7. Run `shoo package validate`, `shoo package plan <id>`, and `python3 -m unittest discover -s tests -p test_packages.py -v`. Include a local fixture test, upstream license information, metadata links, and a summary of what you tested. Keep weights, binaries, tokens, and local results out of the PR. Other download sources require a separate adapter with source validation.

Offline tests use generated fixtures, a loopback server, fake executables, and unprivileged bubblewrap when available. They never download release archives or weights. Confirm system libraries, driver compatibility, and performance separately on the target machine.
