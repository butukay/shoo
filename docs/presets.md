# Device presets and recipes

A **recipe** in [Recipes](screens/models.png) launches one model or one [configured service](services.md). A **preset** in [Resources](screens/layouts.png) saves a group of running models and their placement across devices. For example, a Studio preset could put chat on one GPU, image generation on a second GPU and transcription on the CPU.

## Save the running models

1. In **Recipes**, use **←** and **→** to select a device or **C** to switch to the CPU. Start the models you want and wait for them to become active.
2. Press **F3** on any tab or **V** in **Resources**. Press **S**, enter a name and review the models, settings and devices.
3. Press **Y** to save. **U** updates a selected preset from the current assignments. **D** forgets the preset and leaves running instances and files alone.

Shoo saves the settings in use for each running instance on its launch device. An offload row in Resources belongs to the same instance. Editing a recipe later leaves the saved preset intact. GPU assignments follow the card UUID if its index changes. The snapshot excludes MCP servers, benchmark workers, unrelated processes, credentials, approvals and power limits.

## Apply a preset

Press **F3**, select a preset and press **Enter** to [review the plan](screens/apply.png). Shoo compares the saved assignments with the running models. Only devices named in the preset can change. If the preset covers GPU 0 and GPU 1, any model on the CPU keeps running.

| Action | Effect |
| --- | --- |
| Keep | Reuse a matching instance. |
| Start | Load a missing model on its saved device. |
| Replace | Stop the listed instance and launch the saved model there. |
| Stop | Stop a surplus instance on a device included in the preset. |
| Skip | Leave an unrelated device or instance alone. |

Review **Replace** and **Stop** carefully. Both can interrupt requests. Press **Y** to continue or **Esc** to go back. If a launch needs third-party model code, a separate screen lists the exact digests and devices. Only press **T** if you trust that code for this launch.

Shoo rechecks the plan before changing the running models. If something changed, review a fresh plan. A launch can still fail after another action succeeds. Check **Resources** and **L** for logs, then preview again. Matching instances can be reused. If a replacement fails after the old model stops, you may need to start it again.

## Manage presets from the CLI

With your models running, save their placement and inspect it.

```sh
shoo preset save Studio
shoo preset list --json
shoo preset plan Studio
```

`shoo preset apply Studio` also previews the plan. To apply it, replace `FINGERPRINT` with the reviewed plan’s `fingerprint`. If the plan lists third-party code approvals, include one `--trust-code DIGEST` for each digest you have reviewed.

```sh
shoo preset apply Studio --confirm FINGERPRINT
```

To overwrite a saved layout, use `--replace`. To delete a specific version, use `--expected`. In either example, replace `REVISION` with the current `revision` from the list.

```sh
shoo preset save Studio --replace REVISION
shoo preset remove Studio --expected REVISION
```

## Build a model recipe

In **Recipes**, press **A** or **/** to open search. Use **Ctrl-N** to [build a recipe](screens/build.png) from available weights. Shoo proposes a compatible engine. Choose the quantization, **Run on** device, [Storage](storage.md) directory and settings profile. Press **S** to review any missing components and save. In the installed list, press **I** to [inspect the recipe](screens/recipe-info.png) or **Enter** to start it.

In **Recipes**, **F** filters categories. **N** copies a model recipe, **E** edits its components and **D** forgets a named recipe. **V** picks a settings profile. **S** edits model settings or restarts a selected service. **X** stops the selection. **L** shows logs. Use `shoo recipe list` to see named models and services. Use `shoo recipe run service/NAME` for service commands. The `shoo mcp` commands remain available for MCP transports.

To create two recipes with different context sizes from the same installed Qwen weights and CPU engine, use these commands.

```sh
shoo recipe create 'Short chat' qwen-05b --device cpu --profile compact
shoo recipe create 'Long chat' qwen-05b --device cpu --set context=16384
shoo recipe list
shoo recipe run 'Short chat' --dry-run
shoo recipe run 'Short chat'
```

For a GPU, pass its index or UUID from `shoo status`. Omitting `--artifact` and `--engine` lets Shoo choose a compatible installed pair. This example pins both.

```sh
shoo recipe create 'GPU chat' qwen-05b --device 0 --artifact q4 --engine llama-cuda --set context=8192
shoo recipe run 'GPU chat' --dry-run
```

Use `shoo list --variants` to see exact model IDs. Local IDs also work. A recipe starts with the device settings or the specified profile. Each `--set KEY=VALUE` applies an override. A dry run shows launch arguments and the fingerprint for any third-party model code. Use `--trust-code SHA256` only after reviewing that revision. For shared placement use `--alongside`. To authorize replacement, use `--replace UNIT` with the current service from `shoo instances`.

To forget a named recipe, use `shoo recipe remove 'Short chat'`. This keeps installed files and running instances.

## Share a build between cards

Select the GPU in **Recipes** before launching. The same saved recipe is available on other compatible devices. The CLI uses the original device unless you pass `--device`. The override applies to a single launch. Editing the settings from another GPU preserves the saved default and checks both devices.

```sh
shoo recipe run 'GPU chat' --device 0 --dry-run
shoo recipe run 'GPU chat' --device 1 --dry-run
```

Each independent instance has its own port and GPU memory. The executable and weight files are shared on disk. A CPU-only build or incompatible setting can prevent reuse on a different device.

## Split one model across two GPUs

For standard llama.cpp with a CUDA build, select the primary GPU in **Recipes**, press **G**, select the second GPU and enter its percentage. Inspect the [split preview](screens/split.png) and confirm with **Y**. The CLI accepts the same placement on both `start` and `recipe run`.

```sh
shoo start qwen-05b 0 --split 1:40 --dry-run
shoo recipe run 'GPU chat' --device 0 --split 1:40 --dry-run
```

This requests a 60/40 [layer split](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md). Allocation depends on layers, KV cache, hardware and available memory. **Resources** reports measured VRAM on each card. There is one unit, one endpoint and one stop control on the primary GPU. Both devices must be free of other Shoo instances. A split cannot displace a model, share an occupied card, or run as a benchmark. External processes are never stopped. Split placement is opt-in and limited to the standard llama.cpp adapter.

**F3** captures the UUIDs and ratio in the device preset. A matching live split is kept. If an assignment conflicts, free the devices explicitly before restoring. Reopen older TUI sessions before managing a split so they know about the secondary card.

## Storage and compatibility

Shoo stores device presets in `$XDG_CONFIG_HOME/shoo/device-presets.json`. Named model recipes keep the existing `$XDG_CONFIG_HOME/shoo/launch-presets.json` file. The default configuration directory is `~/.config/shoo`.

Managed recipes record the weight revision, artifact digest and engine build. Moving managed weights to another disk preserves the binding. If a version changes, rebuild the recipe or roll back the package. Local files outside package management use a fingerprint of file metadata, the launcher and configuration.

Earlier `shoo preset create` and `shoo preset run` commands remain available for individual model recipes. When both types exist, `shoo preset list --json` distinguishes them by `kind`. If names coincide, use `shoo recipe remove NAME` for the recipe or `shoo preset remove NAME --expected REVISION` for the device preset. The older `shoo presets MODEL DEVICE` command and `--preset` option refer to model settings profiles.
