# Registry sources

Shoo reads [bundled package manifests](../registry/) and previously imported metadata offline. Use the CLI to import a local manifest or sync package metadata from a public GitHub commit. Importing metadata leaves installations and running instances alone. To refresh a [recipe catalog](recipe-sources.md#search-an-external-catalog), press **Ctrl-R** in recipe search.

## Install one reference

In **Recipes**, press **A** or **/** to [find a model or MCP server](screens/find-recipe.png). You can also paste a [recipe file or reference](references.md) into search. Once a recipe is installed, **Dependencies** lists its components. Use `shoo install` for a standalone model, engine or MCP package.

## Import a local package

Use a regular TOML file or a directory containing `package.toml`. A self-contained manifest has its own `[[fetch]]` steps. A split package stores those steps in a neighboring `install.toml`. Choose one form. The parser accepts data only. It never evaluates scripts or setup hooks.

```sh
shoo registry import ./package.toml
shoo registry import ./package.toml --approve SHA256
shoo registry list
```

The first command prints a plan with the source, package IDs, versions, changes, conflicts and an `id`. Review the manifest and replace `SHA256` in the second command with that ID. A changed manifest or catalog requires a new review. The approved copy stays available even if you move or remove the original file.

Import an unfamiliar engine manifest before importing a standalone model that requires it. A GitHub snapshot can provide models and dependencies together. See [package installation and contribution rules](packages.md) for executable code approval, download sources and file checks.

## Sync a GitHub catalog

Use the public repository’s `OWNER/REPO` and a full lowercase 40-character commit SHA. Branch names, tags, URLs, credentials and abbreviated commit IDs are rejected. Supply your own values for the placeholders below.

```sh
shoo registry sync OWNER/REPO COMMIT_SHA
shoo registry sync OWNER/REPO COMMIT_SHA --approve SHA256
```

Both sync invocations fetch GitHub metadata. A single `github/OWNER/REPO@TAG` reference can resolve a tag first. Full catalog sync requires the commit SHA directly. Shoo uses the [Git commit](https://docs.github.com/en/rest/git/commits#get-a-commit) and [Git tree](https://docs.github.com/en/rest/git/trees#get-a-tree) APIs and reads the matching TOML blobs from the pinned revision on `raw.githubusercontent.com`. It checks Git object IDs and sizes and rejects redirects, symlinks and truncated trees. Requests use no GitHub credentials or environment proxies. Public API limits apply. Each manifest or installer file is limited to 1 MiB. A sync accepts up to 256 package directories and 8 MiB of TOML. The saved catalog also has an 8 MiB limit.

The repository uses these paths.

```text
registry/models/<model-id>/package.toml
registry/mcp/<tool-id>/package.toml
registry/engines/<engine-id>/package.toml
registry/engines/<engine-id>/versions/<version>/package.toml
```

Every directory can also contain `install.toml`. The top-level engine manifest selects the current version. Additional version folders let different model packages pin different releases of the same engine ID. The version and ID must match the directory names. A [model package](../registry/models/qwen-05b/package.toml) declares exact dependency versions under each artifact’s `engines` mapping.

The family table `registry/engines.toml`, library files under `registry/libraries/` and sample recipes under `registry/recipes/` belong to the bundled registry. Catalog sync reads the package paths listed above. External builds can include all required archive steps directly in their manifest or use [library dependencies already bundled with Shoo](packages.md#package-a-native-engine).

## Set device defaults

Defaults belong to the model package. The following example from Qwen2.5 0.5B uses the same quantization and context profile on both devices.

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

Each optional table accepts one or more of `artifact`, `engine` and `preset`. The combination must match an artifact, its target device and a declared profile, or the built-in `default`. These choices express the package author’s preferences. They do not count as benchmark evidence. Users can still select other supported variants and profiles. The `preset` key in a manifest selects a model settings profile. Device presets are saved in [Resources](presets.md).

## Updates and conflicts

A sync merges the specified snapshot. Missing entries in a newer snapshot do not silently delete local manifests. A different version of an existing package appears in the review’s `conflicts` list before it can become current. Imported older engine versions remain available to dependent models. A type change requires a new package ID. Changing a manifest while reusing the same current ID and version is rejected.

Shoo checks dependencies, profiles and platform bindings before publishing a single atomic catalog update. Only metadata changes. To download and use a newer release, review the installation separately. The import digest binds the reviewed changes to the current catalog. It grants no permission to run third-party code.

Use `forget` to remove imported metadata for one ID, including any imported alternate versions. Bundled manifests and installed files remain. Shoo rejects the operation if it would leave other packages with unresolved dependencies.

```sh
shoo registry forget PACKAGE_ID
shoo registry forget PACKAGE_ID --approve SHA256
```

The private snapshot lives in `$XDG_DATA_HOME/shoo/registry-v1/catalog.json`, normally `~/.local/share/shoo/registry-v1/catalog.json`. It includes source paths and revisions. Avoid publishing this file. Local paths are used for attribution only when browsing the saved catalog.
