# Using Shoo

[Install Shoo](install.md) and run `shoo doctor` to check your system. From a checkout, use `bin/shoo` in place of `shoo`.

## First launch

Run `bin/shoo` from the checkout or use your existing `shoo` launcher. The interface and CLI use English. Keyboard shortcuts also work on a Russian layout.

1. In **Resources**, select a GPU or RAM with **←** and **→**. Press **Enter** on **Add model** to open the recipes for that device.
2. In **Recipes**, press **A** to find a recipe or **I** to [inspect an installed recipe](screens/recipe-info.png). **F** filters by LLM, Vision, Image, Speech, MCP or Service. Existing local models have default recipes.
3. Press **Enter** on an installed recipe to start it. To run another model on the same device, choose **Add alongside running models** or select an instance to replace. Inspect shared components in **Dependencies**.
4. Once the models are running, press **F3** on any tab and **S** to save their placement as a preset. To restore it, select the preset and press **Enter**. Review any replacements or stops before pressing **Y**. Third-party model code requires a separate confirmation. MCP servers and benchmark workers stay separate.
5. Press **Space** on a model recipe to mark it for comparison in **Benchmarks**. Browsing, changing a draft and marking cases stay offline.

[Recipes](screens/models.png) · [Dependencies](screens/packages.png) · [Build a recipe](screens/build.png) · [Saved presets](screens/layouts.png) · [Apply a preset](screens/apply.png)

Shoo runs on Linux with Python 3.11 or later and a systemd user session. NVIDIA monitoring uses `nvidia-smi`, NVML and procfs. The CPU path supports compatible llama.cpp builds and Whisper. AMD and Intel devices are detected through DRM. Compute on those devices is unsupported. Executable packages need unprivileged bubblewrap with user namespaces and `--disable-userns`. Whisper uses the [Shoo speech worker](packages.md#speech) and a separate Python environment. Existing local directories stay under your control.

The compact summary in **Recipes** shows the GPUs and system RAM. The arrow marks the selected target. A dot in the Device column marks a running instance. On small screens, use **[** and **]** to see additional columns. Press **I** for full details.

When space permits, **Resources** shows local disk usage below the CPU and GPUs. In **Dependencies**, the meters highlight the selected component’s file system. **On disk** shows how much space its files occupy. Press **S** to [search installed components](screens/package-search.png), **Enter** for [source and storage details](screens/upstream.png), or **M** to [move a managed package](storage.md#move-an-installed-package).

### Install by reference

In **Recipes**, press **A** and enter a [recipe file](../registry/recipes/qwen-chat.toml), `hf/OWNER/MODEL` or `github/OWNER/REPO@TAG`. For a standalone package such as `shoo/llama-cpp@b13708`, use the CLI.

From the checkout, preview an engine or the entire recipe offline.

```sh
bin/shoo install shoo/llama-cpp@b13708 --device cpu --dry-run
bin/shoo install registry/recipes/qwen-chat.toml --device cpu --dry-run
```

In a terminal, omit `--dry-run` to review and confirm. The recipe installs its dependencies automatically. For remote sources, the preview may fetch metadata. See [supported formats, version pins and approval](references.md).

Use `shoo package sources` to see public distributions and exact revisions. For example, `shoo install shoo/muse-gguf --dry-run` lists the weights, draft and projector. [Weight recipes](packages.md#launch-weights-from-a-package) pair verified Hugging Face files with configured engines. A standalone file set stores the verified data. A runnable recipe also needs a compatible engine or service.

Run `shoo recipe list` for named models and configured services. [Personal service recipes](services.md) accept an argument array in a local TOML file. Put each command in its own file under `~/.config/shoo/recipes/`. Installed MCP packages supply sandboxed recipes automatically.

To [reuse local components](dependencies.md), run `shoo package list --local`. Preview an interpreter with `shoo install shoo/python3.12 --dry-run`. A matching local provider costs zero download bytes. Packages can request a Python dependency without choosing a distribution.

To [use another GPU](presets.md#share-a-build-between-cards), select it in **Recipes** or use `shoo recipe run NAME --device 1`. Independent instances share the engine installation. Standard llama.cpp also supports [one instance across two GPUs](presets.md#split-one-model-across-two-gpus) with `--split 1:40`.

### Package and recipe commands

```sh
shoo package plan qwen-05b --device cpu
shoo package install qwen-05b --device cpu --trust TOKEN
shoo recipe create "Local chat" qwen-05b --device cpu --profile compact
shoo recipe run "Local chat"
shoo instances
```

Replace `TOKEN` with the reviewed plan’s `trust` value. Omit the flag if the value is empty. For a GPU, substitute an index or UUID for `cpu`. To review installation and launch together, run `shoo start qwen-05b 0 --dry-run`. If it reports missing components, start with `--install` and the requested `--trust` value. Use `--expected` with the plan fingerprint to pin a specific installation.

When your models are active, use `shoo preset save Studio` to capture their placement. Run `shoo preset plan Studio` to compare it with the current state. After reviewing the plan, apply it with `shoo preset apply Studio --confirm FINGERPRINT`. See [device presets](presets.md) for the approval and recovery steps.

For example, Qwen2.5 and SmolVLM use one copy of the same llama.cpp build on the same device type. The second model only needs its own files. Different versions can coexist if the packages pin different releases. Removing a model keeps the shared runtime. Installers fetch files from upstream and check their digests. The bundled registry and imported catalogs contain package manifests.

## Appearance

**Terminal** is the default. It uses your terminal’s background, text and ANSI accent colors, including a transparent background if your terminal provides one. The app leaves the terminal palette intact.

Press **F4** or **,** on any main tab. Use **←** and **→** to preview Terminal, Graphite or Paper without leaving the current screen. **Enter** saves the choice for future sessions in `$XDG_CONFIG_HOME/shoo/theme.json` (normally `~/.config/shoo/theme.json`). **Esc** restores the previous appearance. Terminals with fewer than 256 colors use Terminal automatically.

## Keyboard

| Key | Action |
| --- | --- |
| Tab or Shift-Tab | Cycle through tabs forward or backward |
| 1–4 | Jump directly to Resources, Recipes, Dependencies or Benchmarks |
| ↑ ↓ or J K | Move through the list. Home, End and Page Up/Down also work |
| ← → | Select the target GPU or RAM |
| C | Toggle CPU selection |
| F3 | Open device presets on any tab. Enter previews the changes |
| F4 or comma | Preview and choose a theme |
| Enter | Inspect an instance, launch an installed recipe, inspect a dependency or read a report |
| Enter in recipe search | Open a catalog result, then review installation from its card |
| I | Inspect the selection, including an installed model or MCP recipe |
| F2 | Open a recipe card in search or inspect an installed component in Dependencies |
| [ ] | Cycle through columns |
| F | Filter recipes by category or packages by component type |
| A or / | In Recipes, search for a recipe to install or paste a source |
| Ctrl-B, Ctrl-P | In recipe search, review installation only or choose a model profile |
| Ctrl-N, Ctrl-R | In recipe search, build a model recipe or refresh a public catalog |
| G | In Recipes, review a two-GPU layer split for llama.cpp |
| V | Open device presets in Resources, choose a profile in Recipes or resume a job in Benchmarks |
| S | In Dependencies, search installed components by name or ID. Esc restores the previous selection |
| S or F2 | In Recipes and Resources, edit model settings. Enter edits, Delete resets, S saves, Esc protects unsaved changes. S restarts a selected service |
| N, E, D | In Recipes, copy, edit or forget a named model recipe. Forgetting keeps the files |
| M | Choose a weights disk on a model recipe card or move a managed component in Dependencies |
| X | Stop a selected model or tool, or request benchmark cancellation |
| S, U, D | In the Presets menu, save the current layout, update the selection or forget it |
| Z, D | In Dependencies, roll back or remove a managed component |
| P | On a model card in search, choose a profile. In Resources and the installed model list, set a persistent GPU power limit. D in the power prompt restores the driver default |
| L | Read service logs |
| R | On a recipe card in search, review installation and launch. On a main tab, refresh catalog and status |
| Space or T | Mark a benchmark case using current settings or a profile |
| B | Edit and preview a benchmark plan. With no cases, this opens Recipes for selection |
| ? | Show the current section’s commands |
| Ctrl-X | Cancel an active file transfer. Repeat the installation to resume |
| Q or Esc | Exit. Esc also returns from placement to Resources. Running models and submitted jobs continue |

## Reading the meters

The thick accent line shows memory attributed to managed instances. The rest of the thick line represents other uses. The thin line shows free space. **I** lists compute and graphics processes and identifies their service. A PID in both lists is counted once per GPU. Process memory uses PSS and SwapPss when accessible. The RAM meter uses total minus MemAvailable. The CPU section comes first. A model that spans CPU and GPU has one selectable row and a read-only **↳ offload** row on the second device. Worker overhead stays in **System & other apps**. Press **I** for the source and per-process memory.

Shoo checks live compute workers against layer and weight reports from the current llama.cpp, PrismML, Glimmer or vLLM service invocation, the matching Ollama model in `/api/ps`, or a loaded ImageGen pipeline with active CPU offload. A configured budget or a helper process alone cannot create a second row. Without reliable placement evidence the model stays on the launch device. A **~** marks estimates, including worker PSS for ImageGen, which does not report individual weight sizes.

A model’s weight file size, configured memory budget, current free space and peak from a matching saved benchmark are distinct values. Shared placement checks available counters and known budgets again while holding the device lock. Models may allocate more memory later, especially during image generation or when growing context. Free space reflects the latest sample. Shoo does not reserve it. Missing counters and driver errors are shown in the device details.

## Models and instances

Each launch receives its own ID, user unit and loopback endpoint. Each GPU and the CPU can run independently. Multiple instances on the same device require an explicit choice. The default ports below are preferred addresses. If another Shoo device already owns a preferred port, the launcher can choose a free alternative. A foreign listener blocks launch. Check `shoo instances` for the actual address.

```sh
shoo status --json
shoo instances
shoo resources
shoo presets hyperqwen 0
shoo start hyperqwen 0 --set context=4096 --dry-run
shoo start hyperqwen 0 --wait
shoo start ollama/gpt-oss:20b 1 --wait
shoo logs 0
shoo stop 1
```

Use IDs from `shoo list`. A short package ID also works in benchmark cases and the client API. `shoo list --variants` includes the concrete build IDs for scripts. To share a device without stopping anything, use `shoo start MODEL DEVICE --alongside`. When several instances occupy the same device, pass `--instance ID` to `shoo logs DEVICE` or `shoo stop DEVICE`.

The device argument accepts an index, GPU UUID or `cpu`. A launch with the same model, build and options reuses its instance. Replacing a running model or applying changed settings requires a confirmation. In the CLI, supply `--replace UNIT` with the exact current unit name from `shoo status`. Shoo checks the instance again under a lock and refuses a stale confirmation. A benchmark cannot evict an existing service. If a replacement engine fails after the confirmed stop, inspect its log. The previous service is not automatically restarted.

`shoo presets MODEL DEVICE --preset ID --set NAME=VALUE --save` saves settings per device. Without `--save` it displays the proposed settings. Existing `model-settings.json` supplies the previous GPU defaults until a per-device entry is saved in `device-settings.json`. Explicit device settings take priority. Otherwise Shoo checks a saved local benchmark, matching verified profiles and the package defaults for CPU or CUDA. Saved benchmark results and registry profiles can provide a **Recommended** label. All profiles remain selectable. Hardware limits and unsupported arguments are checked before stopping a service.

| Adapter | Default port | Launch settings and constraints |
| --- | --- | --- |
| PrismML / Bonsai | 8085 | Context, reasoning, sampling, matching vision projector |
| Glimmer | 8088 | At least 22,000 MiB VRAM, context, KV cache, DFlash, projector placement |
| llama.cpp | 8090 | CPU or compatible CUDA build, layers, KV cache, parallel slots, sampling and optional projector |
| vLLM / HyperQwen | 8000 | Context, parallelism, VRAM fraction, CPU offload and vision when available. Below 22,000 MiB the default offload is 5 GiB. HyperQwen Uncensored requires at least 22,000 MiB |
| Ollama | 11434 | Existing manifest and blobs, context, KV cache, parallel requests and GPU preload |
| ImageGen MCP | 5006 | Lazy load, steps, guidance, VRAM budget and offload. OrbitQuant accepts only model or none |
| Whisper | 5012 | Shoo speech worker, CPU or CUDA, compute type, beam width and concurrency |
| Strata | 8130 | Muse Glimmer GGUF, CUDA 13, KV precision and CPU FFN placement |
| Basalt | 8140 | A compatible Basalt pack, NVIDIA Blackwell CC 12.0 and CUDA 13 |

Check `shoo start MODEL DEVICE --dry-run` for launch arguments, selected environment fields and memory estimates. The command does not start the engine. A systemd unit can be running while the API is still loading. The instance view distinguishes readiness, whether weights are loaded and whether the engine is busy. Unsupported observations are null. ImageGen may be ready for a first request with weights still unloaded.

### Local bindings and model code

Shoo reads `$XDG_CONFIG_HOME/shoo/config.toml`, normally `~/.config/shoo/config.toml`, or uses the [loopback defaults](../config/desktop.toml). You can install packages and create recipes without a personal configuration. Add local engine paths, optional model directories and device assignments to your own file. Personal service commands live in [recipes](services.md). To try the same local PrismML or Glimmer GGUF with an existing llama.cpp binary, add `also = ["MODEL_ID"]` under `[llama]`. The additional ID is `llama/MODEL_ID`. This is a manual compatibility choice. The original model and its files stay intact.

ImageGen recipes that use a custom pipeline, a loader or Python files in their snapshot require explicit consent for the exact snapshot and device. Review the code first. Use the digest from the dry run for `--trust-code SHA256` or review the prompt in the UI. The service receives read-only model and runtime files, only the chosen NVIDIA device, a temporary instance token and a private network namespace with a loopback bridge. It expires after six hours. If isolation is unavailable, the launch fails. Code and driver access still carry risk. Locally configured executables, personal service recipes and existing Python environments are trusted by the user.

## Quick generation

Use `shoo test` with an already running model. It connects directly to the local worker after checking the listener. It never installs a package, switches devices, or uses instances reserved for benchmarks.

```sh
shoo test
shoo test "Write a one-line story about a lighthouse."
shoo test text --model qwen-05b "What is 17 times 3?"
printf 'Name a planet.' | shoo test - --json
shoo test image
shoo test image "A red fox in the snow" -o fox.png -W 768 -H 512 -s 7
```

Text streams to stdout. Use `-n 256` to limit the number of generated tokens or `--json` for a single structured reply. A lone `-` reads the prompt from stdin. Omit the prompt to use a short sample.

Image mode saves a 512 × 512 PNG in the current directory and prints its path. Supply `-o FILE` or `-o DIRECTORY` to choose another location. Existing files are preserved. The `--image` flag also selects image mode. Use `--json` for the path, dimensions and seed.

When multiple models are running, pass a model or package ID with `--model`, or select a specific worker with `--instance ID` from `shoo instances`. Use `--timeout SECONDS` to change the request timeout.

## API and MCP

Use `http://127.0.0.1:8410/v1` for models, chat, completions, SSE, image generation and speech transcription. `/v1/instances` and `/v1/resources` provide read-only summaries. Streamable HTTP MCP clients connect to `/mcp/NAME`. The inference endpoints are accessible to local clients by default. Configure a client key in shared environments. MCP always requires a key. See [authentication, Origin rules and examples](api.md).

```sh
shoo mcp status
shoo mcp logs scratch-fs
shoo image "A red bicycle by the canal" -W 512 -H 512 -s 7 -o bicycle.png
```

The image command uses a running ImageGen model. If several are active, pass `--instance ID` from `shoo instances`. Use `-` for stdin or `--json` for structured output. Keep private API keys at mode 0600. Never publish keys, environment files, browser profiles, cookies or benchmark inputs.

## Benchmarks and power

Review the [example plan](night.json) with `shoo bench plan docs/night.json`. The example targets CPU and does not change power limits. See the [benchmark guide](bench.md) for running, resuming, comparing, saving a result, and previewing an anonymized export.

Persistent limits use `shoo power GPU WATTS` or `shoo power GPU default`. Only enable this feature with an administrator-provisioned [shoo-power helper](../contrib/shoo-power) and narrowly scoped permission. Shoo calls the helper through non-interactive sudo. Temporary sweeps require separate consent and never write the persistent preference. Recovery tries to restore the original observed limit and leaves external changes alone. The driver, journal and permissions must remain available. No software can restore a limit while the machine is powered off.

## Desktop integration and tests

Optional desktop files are in [contrib](../contrib/). The session service applies saved limits and configured autostart entries. Fresh installations start a transient local API on the first launch. The optional persistent gateway service also works independently. Running daemons keep their loaded Python code until restarted. Update them only during a maintenance window.

For Waybar, add `custom/shoo` to `modules-right` and use the settings in [waybar.json](../contrib/waybar.json) and [waybar.css](../contrib/waybar.css). The optional [configuration helper](../contrib/configure-waybar) accepts a backup directory.

Run `python3 -m unittest discover -s tests -v` for the isolated fixture suite. See [verification details](testing.md) for dependencies, coverage and hardware limitations.
