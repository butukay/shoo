# Disk usage and package storage

The [Dependencies tab](screens/packages.png) shows used and total space on local file systems. The arrow marks the selected package’s disk when it can be identified. Wide terminals also show free space available to your account. Reserved space can make this smaller than total minus used. Press **F2** for full paths and readings. Disk counters refresh in the background about every two seconds while Dependencies is open. Per-package measurements refresh every 30 seconds, after package changes and on **R**.

**On disk** counts allocated blocks for each package, including stored rollback versions. Shared local weight files and program files are counted once within each group. Press **F2** for bytes already counted on an earlier row. Engines have their own rows. Adding all rows can count files shared across packages more than once, and separate caches also take space. Use the disk meters to check actual free space.

- **—** means no installed files to measure.
- **?** means the size is unavailable.
- **~** marks a partial size. For a local engine this can include its identified libraries and virtual environment. A shared system Python row measures the executable only. Shoo leaves existing user-owned files and environments in place.

In **Recipes**, press **A**, select a model and open its [recipe card](screens/recipe-preview.png). Press **M** to choose a disk for new weights. Several recipes can share the same files and engine. Changing the execution device can require a different build, such as a CUDA build for a GPU.

## Choose a disk

When [building a custom recipe](presets.md#build-a-model-recipe), select **Storage**. Choose a writable local volume or enter an existing absolute directory. The default is `$XDG_DATA_HOME/shoo/packages-v2`, normally `~/.local/share/shoo/packages-v2`. Existing v1 installations keep their current store. Reviewing a plan creates no directories and transfers no files.

The following example uses a directory that you already own on a mounted drive. Review the plan before granting trust. Replace `TOKEN` and `FINGERPRINT` with the returned values. Omit `--trust` if `trust` is empty.

```sh
shoo package plan qwen-05b --device 0 --storage /mnt/ssd/models
shoo package install qwen-05b --device 0 --storage /mnt/ssd/models --trust TOKEN --expected FINGERPRINT
shoo package verify qwen-05b
```

All artifacts for one package, including vision projectors and rollback versions, share one location. Updates and repairs reuse it. On a custom disk, the private directory `.shoo-weights-v1-UID` holds verified files and the local SHA-256 cache. Hard links share identical weight files within that directory. The package index and compressed engine and MCP download archives stay in the default store. You can move the installed programs independently of model weights. Existing files discovered outside the package manager stay under your control.

Use a filesystem that supports Linux permissions and hard links. Automatic choices cover writable local Linux filesystems. For a drive with a system-owned root, enter a writable directory on that drive. Network filesystems, unmounted automounts and symlink paths are excluded. Explicit temporary filesystem paths are suitable for disposable tests only.

## Move an installed package

In **Dependencies**, select managed weights, a shared engine or an MCP server and press **M**. Choose a destination, review both locations and the transfer size, then press **Y** to approve. **Esc** cancels the preview. Stop any service using the package first. A shared engine moves with all of its installed versions. The destination must support execution for engines and MCP programs.

The CLI accepts the package ID of any installed component. To move a specific engine, substitute its ID, such as `llama-cuda`, for `qwen-05b` in both commands below.

```sh
shoo package move qwen-05b --storage /mnt/second/models --dry-run
shoo package move qwen-05b --storage /mnt/second/models --expected MOVE_FINGERPRINT
```

Use the fingerprint from the dry run. The estimate uses file lengths across recorded versions, before any destination cache hits. This can differ from the allocated blocks in **On disk**. Keep both disks connected and allow enough space for the copy. A move uses only local files. Shoo checks SHA-256, rechecks whether any dependent model or MCP server is running and atomically switches the package index. It then cleans up verified source files and their unshared cache entries. Unrelated files stay in place. Saved recipes and device presets continue to resolve the same model and engine.

If a selected disk is disconnected or replaced, Shoo keeps the package record. Reconnect the original disk at the same path. An interruption before the index switch leaves the original installation active. An interruption during cleanup can leave an extra copy. Check `shoo package list --json` for `installed_storage` and run `shoo package verify` with the package ID.
