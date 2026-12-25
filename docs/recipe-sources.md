# Share and discover recipes

A [model recipe](../registry/recipes/qwen-chat.toml) selects weights, an engine and optional settings. Put the file at `recipe.toml` in a public GitHub repository to make the repository itself a launch reference. A repository with several recipes can also publish a searchable index.

## Find and install a recipe

Open **Recipes** and press **A** or **/** to [search the catalog](screens/find-recipe.png). Type a name or ID, then use **↑ ↓** to highlight a result. The summary follows the selection offline. For models, use **← →** to change the target device.

- **Enter** or **F2** on a result opens its [recipe card](screens/recipe-preview.png). **Esc** returns to the results.
- On a model card, **P** selects a profile and **M** chooses a disk for new weights.
- **Enter** on the card [reviews installation](screens/review-recipe.png). **R** reviews installation and launch together. Confirm the plan to proceed.
- In search, **Ctrl-B** goes straight to the install-only review. **Ctrl-P** picks a model profile. **Ctrl-N** opens the [custom recipe builder](presets.md#build-a-model-recipe).
- For a local file, URL, GitHub repository or supported model reference, paste the source into search and press **Enter** to read metadata and open the plan. A remote lookup can contact the named providers.

After installation, press **I** on a recipe in **Recipes** to [inspect it](screens/recipe-info.png). Use **Enter** to start a model or MCP server. **Dependencies** lists the installed components and where they live.

## Try one recipe

Preview a local file from the checkout.

```sh
shoo run registry/recipes/qwen-chat.toml --device cpu --dry-run
```

Replace the example owner, repository, revision and host below with your own. Omit `--dry-run` to review and run the recipe. Reading a remote recipe can contact its host and the metadata providers for its packages.

```sh
shoo run github/OWNER/REPO --dry-run
shoo run github/OWNER/REPO@v1/registry/recipes/chat.toml --dry-run
shoo run https://github.com/OWNER/REPO/blob/main/registry/recipes/chat.toml --dry-run
shoo run https://example.org/recipes/chat.toml --dry-run
```

A GitHub repository URL also works. The default revision is `HEAD`. Shoo resolves a branch or tag to a full commit before reading raw files. For a branch containing a slash, use the full commit SHA. A direct HTTPS file stays at the supplied URL. Inspect its content digest when reviewing the plan. A changed recipe or changed dependency warrants a fresh review.

## Search an external catalog

Press **Ctrl-R** in recipe search and enter a public GitHub repository or HTTPS catalog URL. To do the same from the CLI, run these commands.

```sh
shoo recipe refresh github/OWNER/REPO
shoo recipe search chat
```

Refresh reads `recipes.toml` at the repository root and downloads the small recipe files listed there. You can also supply a specific index file. To verify an independently obtained digest, use a command like `shoo recipe refresh https://example.org/recipes.toml --sha256 "$DIGEST"`.

Search reads the last saved snapshot offline. Refresh again to discover new entries without updating Shoo. A successful refresh replaces the previous external catalog. It leaves installed packages, saved recipes and bundled definitions alone. A failed transfer, invalid recipe, digest mismatch or concurrent update cannot partially replace the catalog.

The snapshot lives in `$XDG_DATA_HOME/shoo/recipe-catalog-v1` or `~/.local/share/shoo/recipe-catalog-v1`. Its files are private to the current account.

## Publish an index

1. Place public TOML files in `registry/recipes/` under your project root. Use a short lowercase filename such as `chat.toml`. Its stem becomes the recipe ID. Use immutable upstream references for reproducible results.
2. Run `shoo recipe index . > recipes.toml` in the project root and review the generated index. The command only reads `registry/recipes/*.toml`. It never uploads anything.
3. Publish the index and its referenced files together. Regenerate it after any change to a recipe, including a change to line endings.

The index has a top-level `schema = 1` and one `[[recipes]]` table per file. Each table contains a unique `id`, a relative `path` such as `registry/recipes/chat.toml` and a lowercase `sha256` of the exact file bytes. Relative paths stay under the index directory on the same host. GitHub files share the index commit.

Shoo accepts at most 256 entries, a 256 KiB index, 64 KiB per recipe and an 8 MiB saved snapshot. Keep files in UTF-8. Avoid secrets, personal paths and executable code. For local service commands, use [personal service recipes](services.md).

## Network and trust

The recipe reader requires HTTPS on the default port and a public DNS name. It rejects private network destinations, mixed public and private DNS answers, redirects, embedded credentials, query strings, URL escapes and fragments. Use simple ASCII filenames. Each request connects to a checked address and authenticates the original host using the system certificate store. The reader sends no cookies, API tokens or proxy credentials.

A digest can detect a change since review. A source can still publish a dangerous recipe with a matching digest. Inspect the resolved dependencies, permissions and device placement before approving a run. Catalog refresh never installs packages, starts a process or grants code trust.

## Write a recipe

The only mandatory fields are `name` and `weights`. Use a public [package reference](references.md) or an ungated HuggingFace repository with a supported file format. An optional `engine` selects a family or pins a build. Engine support depends on the weight format. Arbitrary shell commands, Python entry points, credentials, exported environment variables, device assignments, ports and host paths are outside the format.

```toml
schema = 1
name = "My chat"
weights = "hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5db79a29953eb74d5343926648285ec7e67"
engine = "shoo/llama-cpp@b13708"
quant = "Q4_K_M"

[settings]
context = 4096

[[profiles]]
id = "larger"
device = "cuda"
min_vram = 8192
quant = "Q8_0"
settings = { context = 8192 }
```

Profiles match `cpu` or `cuda`, optionally with `gpu` as a case-insensitive model-name substring and `min_vram` in MiB. A specific GPU match wins, then the largest matching VRAM threshold. Ties follow file order. A profile can override the engine, quantization, artifact and individual settings. Giving it a quantization or an artifact resets the base weight choice. With no match, Shoo uses the base values. Try `shoo run ./chat.toml --profile larger --dry-run` to choose a profile explicitly. The engine's device constraints still apply.

Search suggests at most one **Recommended** recipe per workload on the selected GPU. A candidate needs a matching bundled profile and known files that take at most 75% of currently free VRAM. A GPU-specific match wins, then a size near 60% of free VRAM. **Low VRAM** flags files larger than currently free memory. **Needs RAM** flags files larger than the card. These are size estimates. KV cache, runtime buffers and offload change actual usage. A profile still applies to its device even when another model is using memory.

**Compatible** means the available metadata passed adapter checks. **Check on review** means Shoo needs more metadata. Browse any profile and use **F2** for the selected source. An external entry can use the same filename as a bundled recipe without replacing it. The CLI refers to it as `catalog/ID`.

For a new GGUF repository without a manifest, Shoo groups complete shards. If the recipe omits a weight choice, it prefers the package default, then a quantization that fits a conservative estimate based on available VRAM. The explicit `quant` or `artifact` fields override that estimate. Metadata cannot establish the model architecture's runtime compatibility.

Use `--storage /existing/directory` to select the weights disk. Dependencies remain shared. Use `--replace UNIT` only after inspecting `shoo instances`, or `--alongside` to request shared placement. Shoo checks the current placement under a lock. A recipe file cannot evict a running instance.

In scripts, `shoo run SOURCE --dry-run` prints JSON. Review its source URLs, storage, settings, dependencies and hardware. Repeat the command with `--confirm FINGERPRINT` using the reviewed `fingerprint`. A changed plan requires a new approval. When the plan includes `code_approval`, review the listed model Python separately and pass `--trust-code DIGEST` only if you accept that code for the selected GPU. No consent flag belongs in a shared document.
