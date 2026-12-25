# Install Shoo for one user

Use Linux with a stable Python 3.11 or newer. Model services need a systemd user session and bubblewrap with user namespaces and `--disable-userns` support. The bundled native builds target x86-64. You can browse the catalog and review a CPU plan without a GPU.

## Install

Choose a trusted checkout. To get the tagged release and install it, run this from a directory without a `shoo` subdirectory.

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/butukay/shoo.git && python3 shoo/install.py
```

If you already downloaded the source archive, extract it, enter its top-level directory and run `python3 install.py`. The installer runs local code from that release. Check its origin before running it. Installation needs no root access, pip, package manager or model downloads.

```sh
~/.local/bin/shoo --version
~/.local/bin/shoo doctor
~/.local/bin/shoo run qwen-chat --device cpu --dry-run
```

If your shell already includes `~/.local/bin` in `PATH`, the short command is `shoo`. Otherwise use the full path or add `export PATH="$HOME/.local/bin:$PATH"` to your shell configuration. The installer leaves shell files and services alone.

Shoo installs its Python modules, launcher, default configuration, license and registry in a private release directory under `~/.local/lib/shoo`. The launcher in `~/.local/bin/shoo` follows a single active release link. The installer checks the bundled packages and recipe index in an empty home before switching the link. You can move or delete the downloaded checkout afterward. Keep the Python interpreter used for installation available.

If the launcher already belongs to a checkout or another program, installation stops. Inspect the existing file or link before deciding whether to move it. You can also keep running `bin/shoo` directly from a checkout.

## Update or roll back

Download and inspect the release you want, then run its installer. For the same release layout you can also point the installed command at the extracted directory.

```sh
shoo update /path/to/shoo
```

The same steps work with an earlier release. A failed validation leaves the active release intact. Previous copies remain available for running processes until you uninstall. Services keep using their loaded code until you restart them. Finish active jobs and restart services at a convenient time. Updating Shoo leaves installed models, personal recipes and settings in place.

## Uninstall

Finish running jobs and stop any services that depend on this installation first. Run `shoo instances` to identify models. If the [on-demand API](api.md) is running at the default port, stop it with `systemctl --user stop shoo-api-8410.service`. Remove any optional systemd user units you installed separately when you no longer need them.

```sh
shoo uninstall
```

Use `shoo uninstall --yes` for non-interactive removal. Shoo checks its launcher and the installed release contents before removing the managed copies. Unexpected files or local edits stop the operation. Back up changes and restore the original files before retrying.

Models, caches, personal configuration and benchmark results stay in their existing locations. To free space used by managed model files, remove those components in **Dependencies** before uninstalling the app.
