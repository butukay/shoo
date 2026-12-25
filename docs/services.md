# Service recipes

A service recipe starts one command in a transient systemd user unit.
Keep each personal command in `~/.config/shoo/recipes/NAME.toml`. Its ID is
`service/NAME`. A managed MCP package supplies its own sandboxed entry point
and needs no personal file.

## Personal commands

Create `$XDG_CONFIG_HOME/shoo/recipes/indexer.toml`, usually
`~/.config/shoo/recipes/indexer.toml`. Replace the example executable with a
trusted local program.

```toml
kind = "service"
description = "Document indexer"
command = ["~/.local/bin/indexer", "--foreground"]
cwd = "~/Documents"
```

```sh
shoo recipe list
shoo recipe list --json
shoo recipe run service/indexer --dry-run
shoo recipe run service/indexer
shoo recipe stop service/indexer
```

In **Recipes** use **Enter** to start a service, **L** for logs, **S** to
restart and **X** to stop. **I** shows the transport and status. A plain
process reports its unit state. Only MCP transports report request readiness.
The CLI also accepts `shoo recipe start service/indexer`.

The filename supplies the name. Use up to 64 lowercase letters, digits,
underscores and hyphens, beginning with a letter or digit. The names `all`
and `imagegen` are reserved. Give each service a unique name. A collision
with an installed MCP package prevents the new command from
running. The original MCP route and MCP controls keep working. Resolve
the name conflict before using the recipe controls for that name.

The command is an array of arguments. Shoo expands a leading `~/` and passes
the remaining text literally, including spaces, dollar signs and wildcards.
Use an absolute executable path when possible. The working directory defaults
to your home directory. Session autostart is off by default.
Plain processes stay outside `shoo mcp`, including bulk actions.

## MCP transports

| Transport | Behavior |
| --- | --- |
| `process` | Default without an endpoint. Status tracks the user unit. No MCP route or health URL. |
| `stdio` | Shoo runs its local bridge and starts one command per initialized MCP session. Omit both URLs. |
| `http` or `streamable-http` | Supply an MCP endpoint. An optional health URL can check readiness. HTTP is inferred when an endpoint is present. |

Save a local HTTP server in `recipes/search.toml`.

```toml
kind = "service"
command = ["/opt/search/bin/server", "--host", "127.0.0.1", "--port", "9123"]
transport = "http"
endpoint = "http://127.0.0.1:9123/mcp"
health = "http://127.0.0.1:9123/health"
autostart = false
```

Bind the server to loopback. URLs must use HTTP on `127.0.0.1` or
`localhost` with an explicit port and no credentials, query or fragment.
The gateway serves these two MCP transports through its authenticated
`/mcp/NAME` route.

For stdio, omit the URLs and specify the transport explicitly.

```toml
kind = "service"
transport = "stdio"
command = ["~/tools/.venv/bin/python", "-m", "search"]
cwd = "~/tools/search"
```

Set `autostart = true` on an MCP recipe to include it in session startup
and restart it after a failure. The setting is optional. For an authenticated
HTTP service, `key_file` gives Shoo the path to the backend key. The server
can take the same path through its own environment variable. Include these
settings in the HTTP recipe only when the server supports them.

```toml
key_file = "~/.config/search/api-key"

[env]
SEARCH_API_KEY_FILE = "~/.config/search/api-key"
```

The `env` table takes string values. Shoo expands a leading `~/`. Put
top-level settings before the table. Use a private key file with mode 0600.
The gateway client key is configured separately under [gateway settings](api.md).

## Trust and files

Use only commands you trust to run as your account. Personal services have
access to your files and network. Shoo does not sandbox a personal command.
Keep secrets out of descriptions and arguments, which can appear in system
tools. The child receives basic user, path, language and XDG variables
plus the recipe's explicit environment. HTTP services also receive display
settings for interactive browser logins. Shoo omits arguments, environment
values and key paths from service listings.

Use a directory and files you own, with group and public writes disabled.
Modes 0700 for the directory and 0600 for each file work well. Use regular
files of at most 64 KiB with no hard links or symbolic links. Directory
components must also be free of symbolic links. Shoo reads personal service
commands only from this directory. A package, registry entry or install
reference cannot register an arbitrary service command here.

A change to the file between selection for launch and execution invalidates
the unit's command. Stop a running service before renaming or deleting its
file. To apply changes, review the file and start the service again.
