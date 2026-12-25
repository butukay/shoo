# Shoo

**A package manager for local inference.** Pick a model and a device. Shoo downloads the weights, shares engines between recipes and serves your models through one local API.

![Shoo in a terminal, from resource usage to a Gemma installation plan](docs/screens/demo.gif)

*Recorded in Foot with sample devices and models.*

## Install

Linux x86-64, Python 3.11+, a systemd user session and bubblewrap with user namespaces. A GPU is optional. CUDA recipes need a compatible NVIDIA driver.

```sh
git clone --depth 1 --branch main https://github.com/butukay/shoo.git && python3 shoo/install.py
```

Already have the source? Run `python3 install.py` from its root. The installer uses `~/.local/bin/shoo` and leaves your shell configuration alone. If that directory is missing from your PATH, use the full path.

```sh
shoo doctor
shoo
```

## From a recipe to a reply

Start a small model on CPU, ask a question and stop the model. Shoo shows the files and permissions before asking for approval. The first download is about 492 MiB.

```sh
shoo run qwen-chat --device cpu --wait
shoo test "What is the capital of France?"
shoo stop cpu
```

The reply streams to your terminal. Omit the prompt to try a sample greeting with `shoo test`.

With an image generator running, save a PNG in the current directory.

```sh
shoo test image "A red fox in the snow" -o fox.png
```

Use `--model` or `--instance` to [choose a running model](docs/guide.md#quick-generation). If you installed v0.1.0, [update from main](docs/install.md#update-or-roll-back) to get `shoo test`.

The API starts on demand with the default configuration. Other users on the same machine can reach it. [Set a client key](docs/api.md#authentication-and-access) on shared hosts.

## Bring your own recipe

Save this as `chat.toml`, then run `shoo run chat.toml --dry-run` to inspect the plan. Omit `--dry-run` to review and start it.

```toml
name = "Desk chat"
weights = "shoo/gemma4-12b"

[settings]
context = 8192
```

Open **Recipes** and press **/** to search. You can paste a local path, HTTPS link, `github/owner/repo` or `hf/owner/model`. On a catalog result, press **Enter** for details and **R** to review installation and launch. The [catalog](docs/model-catalog.md) includes chat, coding, vision and speech models. Shoo also runs [image generators](docs/image-runtime.md) and [MCP servers](docs/services.md).

| Tab | What you can do |
| --- | --- |
| [Resources](docs/screens/resources.png) | Check RAM, VRAM and disk use. Save a device layout with F3. |
| [Recipes](docs/screens/find-recipe.png) | Find a recipe, choose a device and launch it. Inspect an installed recipe with I. |
| [Dependencies](docs/screens/packages.png) | Inspect shared engines and weights, move files between disks or roll back. |
| [Benchmarks](docs/bench.md) | Compare configurations locally and save a result for your hardware. |

Use **Tab** to switch tabs and **?** for shortcuts. Press **Ctrl-X** to cancel a transfer. Repeat the installation to resume when the server supports it.

## Trust and compatibility

Managed workers run in bubblewrap with read-only inputs and a private network. Shoo verifies file hashes. Model-supplied Python needs separate approval. Personal service commands run as your user. Review the [security boundaries](SECURITY.md) and [tested configurations](docs/testing.md) before trusting a new source. Hardware recommendations are estimates.

[Install and update](docs/install.md) · [Troubleshooting](docs/doctor.md) · [User guide](docs/guide.md) · [Recipe format](docs/recipe-sources.md) · [API](docs/api.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

[MIT](LICENSE). Models and engines retain their own licenses.
