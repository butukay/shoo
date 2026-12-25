# Image generation runtime

Use an [image recipe](../registry/recipes/flux.toml) to install its weights and prepare the isolated [Shoo worker](../shoo/image_worker.py). On a clean Linux x86-64 system, Shoo looks for CPython 3.14 and offers its pinned Python package if needed. The wheel set requires glibc 2.28 or newer and an NVIDIA GPU with CUDA 13 driver support. A configured personal `[imagegen].root` continues to use its existing environment.

```sh
bin/shoo run flux --dry-run
bin/shoo run krea --dry-run
bin/shoo run moss --dry-run
bin/shoo run moss-bf16 --dry-run
```

Omit `--dry-run` to review the plan and approve installation and startup. MOSS includes Python code in the model repository. It requires separate approval for the selected snapshot and device. An active worker waits for the first generation request before loading its model.

## What gets installed

All four recipes share a [lock of 65 wheels](../registry/runtimes/imagegen-cp314.toml). The download is 3,068,857,637 bytes before cache reuse, excluding model files, a possible interpreter download and space for unpacking. The lock selects [PyTorch 2.14.1+cu130](https://download.pytorch.org/whl/cu130/torch/), CUDA libraries and PyPI releases of [Diffusers 0.42.1](https://pypi.org/project/diffusers/0.42.1/), [Transformers 5.22.0](https://pypi.org/project/transformers/5.22.0/), [Accelerate 1.15.0](https://pypi.org/project/accelerate/1.15.0/), [SDNQ 0.2.8](https://pypi.org/project/sdnq/0.2.8/), [OrbitQuant 0.14.0 with HuggingFace dependencies](https://pypi.org/project/orbitquant/0.14.0/) and Pillow 13.0.0. The worker implements its own MCP transport.

The package manager checks download sizes and SHA-256 digests, then verifies installed files using each wheel's RECORD. It publishes the new directory under the private package store after verification. Installation invokes no package code or pip build hooks. An isolated launch checks the files again and binds the environment read-only at `/venv`. The process sees the selected GPU and read-only weights, uses a private loopback network and writes temporary files within its sandbox. Review third-party code before approving any version.

## Checking a dependency update

Resolve the seven direct dependencies above against CPython 3.14 on Linux x86-64. Check each selected wheel's version, Python requirements, platform tag and active transitive requirements, including the `hf` extra for OrbitQuant. For PyTorch use the pinned CUDA index's wheel hash and encoded release URL. For PyPI packages use the distribution metadata and the SHA-256 of the specific wheel. Review all changes to the lock and its digest in [image_store.py](../shoo/image_store.py).

The [offline tests](../tests/test_image_store.py) use generated wheel contents and the real release filenames. They check approval, reuse, corruption handling and representative CUDA and PyTorch directories. They do not establish that the real archives unpack successfully, all native libraries load or a given GPU can render an image. Verify those separately on a supported host.
