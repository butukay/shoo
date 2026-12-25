# Whisper recipes

On Linux x86-64 with glibc 2.28 or newer, preview [Whisper Tiny](../registry/recipes/whisper-tiny.toml) on CPU from the checkout.

```sh
bin/shoo run whisper-tiny --device cpu --dry-run
bin/shoo run whisper-tiny --device cpu --wait
```

The second command asks for approval in the terminal. It installs the missing components, saves the recipe and starts the speech worker. Other [speech recipes](model-catalog.md#speech-recognition) include `whisper-base`, `whisper-small`, `whisper-medium`, `whisper-large-v3-turbo` and `whisper` for [Large V3](../registry/recipes/whisper.toml). Use a GPU index or UUID instead of `cpu` for NVIDIA. You can also save this as `speech.toml` and run `bin/shoo run speech.toml --device cpu`.

```toml
name = "Dictation"
weights = "shoo/whisper-tiny"

[settings]
beam_size = 3
```

## What the plan includes

- An existing environment under `[whisper].root` or `$XDG_DATA_HOME/shoo/runtimes/whisper` takes precedence. Shoo leaves that environment and its CUDA configuration under your control.
- On a fresh machine Shoo looks for an eligible [Python 3.14 provider](dependencies.md). If none is installed, the plan includes the pinned portable interpreter.
- The [Linux wheel set](../registry/runtimes/whisper-cp314.toml) includes faster-whisper, CTranslate2, PyAV and their dependencies. Its 23 downloads total about 126 MiB before cache reuse, excluding the interpreter and weights. Each version and SHA-256 must also occur in the [Python lock](../registry/runtimes/whisper-cp314.lock).
- Selecting NVIDIA for a managed runtime adds the [CUDA 12 library set](../registry/runtimes/whisper-cuda12.toml) unless `cuda_runtime` is configured. The extra downloads total about 1.30 GiB. CPU and GPU recipes share the Python environment. The driver must already support the selected GPU. Shoo does not install or change drivers. The library selection follows the [faster-whisper GPU instructions](https://pypi.org/project/faster-whisper/1.2.1/) and [PyPI release metadata](https://docs.pypi.org/api/json/).

## Installation and verification

Planning reads local manifests. Installing requires approval for the selected device and versions, plus a working bubblewrap with user namespaces. Shoo downloads pinned archives directly from their publishers, checks lengths and SHA-256, and extracts only the required files. It never runs pip, build hooks or wheel code during installation.

Each managed component gets a private directory under the package store. A verified replacement becomes active through an atomic pointer update. Earlier directories are retained. Rerun the recipe to review repairs when files are missing or changed. The worker verifies installed files against the retained wheels before launch, including the hashes in their [RECORD tables](https://packaging.python.org/en/latest/specifications/binary-distribution-format/). The worker uses read-only mounts, a per-instance key and private loopback networking.

The [fixture tests](../tests/test_speech_store.py) use generated wheels and synthetic model files. They cover clean installation, adding GPU libraries later, cancellation, repair, unsafe paths and an isolated Python import. The fixtures do not establish accuracy or GPU compatibility for the published builds.
