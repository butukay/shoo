# Verification

The fixture suite runs without installed models. It uses generated artifacts, ephemeral loopback ports, private state directories, a simulated service manager, and a fake power adapter. No test needs sudo, a privileged driver session, real downloads or an active user service. The real isolation checks require a non-root account and a recent bubblewrap. The terminal checks need `libvterm.so.0`. The process-ownership test needs an accessible, non-root cgroup v2 session.

Run in a private environment from the project root.

```sh
lab=$(mktemp -d)
env HOME="$lab" XDG_RUNTIME_DIR="$lab" XDG_CONFIG_HOME="$lab/config" \
    XDG_CACHE_HOME="$lab/cache" XDG_DATA_HOME="$lab/data" XDG_STATE_HOME="$lab/state" \
    DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent PYTHONDONTWRITEBYTECODE=1 \
    python3 -W error::ResourceWarning -m unittest discover -s tests -v
```

The test session on Linux with Python 3.14 passed 427 tests without skips. The detached CLI test runs an actual worker and the internal launch command with a local fixture engine. It checks completion of two trials after submission exits, the report, saving a result, and cleanup. Separate tests interrupt the queue and verify that completed trials are never repeated. The package tests use a private loopback artifact server. They exercise pinned downloads, corrupted content, archive handling, cache repair, concurrent installs, cancellation, update, rollback and removal. Sandbox checks run generated test programs in real namespaces. No upstream installer or model executable is used.

The API suite covers streaming chat, inline vision, binary multipart transcription, ImageGen media cleanup, Streamable HTTP, stdio sessions, local authentication, Origin validation, peer ownership, cancellation and redirects. Runtime tests cover simultaneous replacement attempts and two independent devices, legacy settings and records, and launch arguments. The power suite verifies recovery after errors and cancellation, journal recovery, missing privileges, an intervening external change, counter reset, integration fallback and separate persistent settings.

A shared-dependency test installs two different models concurrently and checks that only one copy of the engine is downloaded and stored. Other checks cover pinned versions side by side, rollback, migration from the earlier index, local package import, mocked GitHub responses, aliases in the gateway and the benchmark queue, and explicit placement of two instances on one GPU. GitHub sync was exercised against fixtures only.

An end-to-end CLI test installs two sets of generated weights in separate temporary directories with one shared build. It moves the first package and projector, checks a saved recipe after GPU indices change, inspects the actual launch arguments and rejects a different UUID or changed build. Rollback restores the original binding. Other storage tests simulate a full disk, a missing mount and a conflicting launch during transfer.

The device preset suite restores four instances across two GPUs and CPU, including a shared GPU. It verifies preview without changes, UUID matching after GPU renumbering, preservation of unrelated devices, benchmark exclusion, port conflicts, concurrent approval, version checks, a separate trust decision and recovery from a partial launch. A test changes a second device during the first launch and checks that the new occupant survives. The preset menu tests cover save, overwrite, review, cancel, code approval and deletion.

Package storage tests count allocated blocks for hard links and sparse files, measure GGUF shards and referenced Ollama blobs, and exercise hidden or unavailable disks. Offline moves cover managed weights, multiple engine versions and MCP programs. The tests verify executable modes, shared libraries, rollback, sandbox mounts and refusal if a dependent service starts during transfer.

The [reference installer](references.md) tests exercise automatic and explicit target selection, exact and fallback engine releases, GGUF shards, CTranslate2 metadata, pinned library dependencies, GitHub tags and catalog conflicts. Two providers can participate in one reviewed plan. Tests change a model revision and move an engine tag between review and confirmation. A generated model installed through the CLI is reused in a new recipe and resolved offline. These checks use synthetic files and mocked metadata. All six original bundled manifests still resolve to their previous contents.

File set tests cover offline lookup on a clean machine, pinned public URLs, nested directories, cache sharing, source changes after review, symlinks, failed downloads, moves, rollback and the five-file Whisper layout. Service recipe tests exercise literal arguments, changed configuration, environment filtering, ignored obsolete configuration, explicit MCP autostart, collision handling, CLI start and stop, and exclusion of plain processes from MCP routes and bulk actions. Personal commands and upstream installers are never run by the suite.

## Shared packages and GPU placement

The [local package](dependencies.md) fixtures use a virtual environment layout, fake launchers, service recipes that share one Python interpreter and multi-shard weights. CLI tests change the launcher, metadata and weights between approval and use. Interpreter discovery tests use inert ELF files and fixture package indexes. The runtime installer tests use generated tarballs and loopback HTTP. They cover archive traversal, links, provider changes, failed transfers, cache reuse, concurrent installations and one Python build shared by an engine and an MCP server.

GPU tests use fake cards, process accounting, service units and device nodes. They cover two independent instances sharing a build, one [layer split](screens/split.png) with one unit, both UUID orders, contention during startup, per-card VRAM, benchmark exclusion, preset restoration after renumbering and confirmation during a resize. These tests check arguments and state transitions. Measuring actual layer placement requires a hardware run.

## Terminal

Screenshots use **synthetic data**. The pre-change screen was captured from the saved source snapshot. The final screenshots were taken in Foot under a separate headless Sway compositor, using the same offline fixture. The fixture blocks subprocess launches, network connections and hardware control.

[Before](screens/before.png) · [Recipes](screens/models.png) · [Recipe search](screens/find-recipe.png) · [Catalog recipe](screens/recipe-preview.png) · [Installed recipe](screens/recipe-info.png) · [Review recipe](screens/review-recipe.png) · [Build a recipe](screens/build.png) · [Device presets](screens/layouts.png) · [Apply a preset](screens/apply.png) · [Light terminal](screens/models-light.png) · [Theme preview](screens/theme.png) · [Resources](screens/resources.png) · [Partial offload](screens/offload.png) · [Dependencies](screens/packages.png) · [Source details](screens/upstream.png) · [Installed search](screens/package-search.png) · [Service recipes](screens/services.png) · [MCP category](screens/tools.png) · [Benchmark plan](screens/benchmark.png)

The PTY check renders real curses output through libvterm and changes size during confirmation and settings edits. It also checks empty and long values, non-ASCII text, a slow driver poll, native terminal colors, theme preview and persistence, Tab and Shift-Tab navigation, numeric shortcuts, logs and benchmark submission. For a terminal-only demonstration from the project root use `env -i HOME="$(mktemp -d)" PATH=/usr/bin TERM="$TERM" LANG=C.UTF-8 PYTHONPATH="$PWD" python3 -B tests/terminal_fixture.py`.

Search checks cover the recipe catalog in **Recipes** and the installed inventory in **Dependencies**. Use a fixture with an installed model and search for it in each tab. Selecting a result should update its summary offline. **Enter** on a catalog result should open its recipe card. **I** on an installed recipe should show its details. In **Dependencies**, **Enter**, **I** and **F2** should only inspect the component. Check that cancelling the review, changing the terminal size and returning to the list preserve the selection and leave the installer idle.

The PTY tests cover 45 × 19, 80 × 24, 108 × 32 and 120 × 36. They check the four tabs, GPU and RAM placement, offload without duplicate controls, confirmation of replacement, choosing a shared device, installing model and MCP recipes, and preserving the selected device across a theme preview. The launch list excludes uninstalled recipes. Its summary shows both GPUs and RAM. The tests check category spacing, engine and format columns, right-aligned device markers and paging on a narrow terminal. A PTY test chooses Q8 weights, changes device and disk, saves a named recipe and starts it through the fake runtime. Another filters to MCP and checks server controls. Package tests check muted section headings, visible on-disk sizes, disk highlighting after a move, confirmation and cancellation, and responsiveness during slow disk reads. A message may take one row. Below 45 × 19 the UI disables actions until it can show their context again.

## Portable recipes and the sandbox

The [recipe suite](../tests/test_recipes.py) starts with a private catalog and an empty store. It checks automatic selection, overrides, pinned documents, changed approvals, shared builds, repeat launches and the search UI. The test registry and its local HTTP server supply generated data. The [sandbox test](../tests/test_recipe_sandbox.py) starts a generated native launcher through the same sandbox code as a configured launcher reading managed weights. It checks the absence of the host environment variable, a neighboring `.env` and a private file, an unsuccessful write to the model, and a refused connection to a host loopback server. A separate test checks that model-Python approval cannot move between GPUs.

The hosted [CI job](../.github/workflows/check.yml) runs a portable subset and validates the public index. The full local suite additionally covers system facilities such as terminal rendering and user namespaces.

## First installation on CPU

For v0.1.0, a clean temporary home on Arch Linux used the user installer, a private package store and the host systemd user manager. The `qwen-chat` plan fetched 492.3 MiB including the upstream llama.cpp b13708 CPU archive. The Q4_K_M model ran in bubblewrap. The on-demand gateway used a separate free loopback port. Both JSON and SSE chat returned a nonempty answer. A second plan required zero download bytes. The test stopped the two temporary units, removed the recipe, weights and engine and uninstalled the application. This checks one CPU path on an existing Linux installation.

## Separate hardware smoke checks

On a Linux host with NVIDIA driver 620.85.02, each supported placement below received one or more requests. The checks used installed local engine builds, verified Shoo weights and private loopback endpoints. Model changes were temporary. A successful response establishes basic inference for those particular settings only.

| Recipe | RTX 3090 | RTX 5080 |
| --- | --- | --- |
| Bonsai 2.5 27B | Chat | Chat and SSE |
| GPT OSS 20B | Chat | Chat |
| GPT OSS 20B Uncensored | Chat | Chat |
| Muse Glimmer 1.5 30B with Glimmer Turbo | Chat | Below adapter minimum |
| HyperQwen 3.8 27B | Chat | Chat with 7 GiB CPU offload |
| HyperQwen 3.8 27B Original | Chat | Chat with 10 GiB CPU offload |
| HyperQwen 3.8 27B Uncensored | Chat | Below adapter minimum |
| FLUX.2 Klein 4B | PNG | PNG |
| Krea 2 Turbo | PNG | PNG |
| MOSS Image SFT OrbitQuant | PNG | PNG |
| MOSS Image SFT BF16 | PNG | PNG |
| Whisper Large V3 | Audio | Audio |

The chat probes used short prompts and a 4096-token context on temporary instances. HyperQwen used one sequence and a GPU memory fraction of 0.90 on the 3090. The allocator reported memory pressure on the 5080 at 0.90. Both supported variants responded with 0.84 and the offload settings above. Image probes used 256 × 256 pixels, one step and a fixed seed, then fetched and released the PNG resource. Both MOSS revisions were explicitly approved in isolation. Whisper received a one-second silent WAV and returned a JSON text field. These checks cover loading and request handling. They do not measure quality, speech accuracy, sustained memory use or speed.

## What remains unverified

- Disk placement uses temporary local directories in the tests. A second physical drive, disconnects during actual I/O and GPU inference on the new placement still need hardware verification.
- Other engine builds, archive installations, GPU architectures and memory budgets need hardware runs. Adapter checks and published requirements cannot prove that a particular model will load.
- The fixture suite does not manage live systemd units. The separate hardware smoke checks used temporary user units and restored the original placements.
- No real power limit was changed. Power measurements, speed rankings, image similarity and speech accuracy from the fixtures are test inputs only. There are no bundled benchmark claims.
- The packaged Strata and Basalt servers were exercised with synthetic archives and test servers. The automatic Python environments were tested with generated wheels. The actual upstream archives, complete Python wheel installations and their GPU compatibility still need an end-to-end clean-machine run. No measured claim is made for those builds.
