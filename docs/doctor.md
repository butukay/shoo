# Check your installation

Run `shoo doctor` from the account that will run your models. From a checkout, use `bin/shoo doctor`. The command probes the sandbox with `/usr/bin/true` and checks the user service manager. It does not install files, start services, load weights or change power limits.

```sh
shoo doctor
shoo doctor --device cpu
shoo doctor --device 0 --json
```

With no device selected, an unsupported or unavailable GPU leaves the CPU path open. Use `--device cpu` to skip GPU discovery. Supply a GPU index or UUID to require that card. The GPU check uses the [bundled llama.cpp CUDA requirements](../registry/engines/llama-cuda/package.toml). Each recipe can have additional constraints.

## Fix a failed check

| Check | What to verify |
| --- | --- |
| Python and platform | Run Python 3.11 or newer on Linux x86-64 with glibc. The launcher uses `/usr/bin/python3`. |
| CPU | Check available memory in `/proc/meminfo`. Match the context and model size to the memory on hand. |
| Storage | Check space on the disk that holds the package store under `$XDG_DATA_HOME/shoo` or `~/.local/share/shoo`. A warning below 1 GiB is a reminder to check the full download and cache requirements in the recipe plan. |
| systemd | Check `systemctl --user status` in your login session. Shoo uses `systemd-run --user` to launch models. |
| Sandbox | Run as a normal user. Check that `bwrap --help` lists `--disable-userns` and that the host allows bubblewrap to create private user namespaces. |
| Gateway | A free API port is a valid result. If the port is occupied, Shoo checks socket ownership before querying the local health endpoint. A key-protected response confirms the authentication challenge only. For a conflict, select another port in `[gateway]`. See [API configuration](api.md). |
| GPU | Check `nvidia-smi`, NVML and permissions for the device nodes. CUDA refers to driver support, and CC means compute capability. A successful check does not guarantee enough VRAM for the selected model. |

## Automation

`--json` returns the Shoo version, an overall `ok` boolean and a `checks` list. Each item has `name`, `status`, `message` and `hint`. A `fail` sets the exit status to 1. Reports containing only `ok` and `warn` exit with 0. Review the report before sharing. It includes hardware specifications and free memory and disk capacity.
