# Local API

Fresh installations start the API at `http://127.0.0.1:8410` on the first explicit launch of a model or managed MCP server. The transient user unit `shoo-api-8410.service` stays available after the model stops. Change the number in the unit name if you use a custom port. To stop the automatic API, use `systemctl --user stop shoo-api-8410.service`. A subsequent launch starts it again. Browsing, dry runs and benchmarks do not start an API.

An existing Shoo listener is reused. A port conflict stops launch before a running model is replaced. Run `shoo doctor` to inspect it. Shoo leaves a separately installed `shoo-gateway.service` under your control.

When you supply your own config, include `autostart = true` in `[gateway]` to opt in. Set it to `false` for manual startup with `shoo gateway`. Existing personal configs without that field keep manual startup. The API is independent of any web search tools.

Requests use running services only. Install recipes, start models, assign GPUs and set power limits from the TUI or CLI. The gateway excludes instances reserved by benchmark jobs.

## Models and resources

| Method and path | Result |
|---|---|
| `GET /health` | Gateway status and running models |
| `GET /v1/models` | Local catalog with `metadata.running`, `metadata.capabilities`, input and output modalities |
| `GET /v1/models?capability=vision` | Models matching one of `chat`, `vision`, `image` or `speech` |
| `GET /v1/models/{id}` | One model, including IDs containing `/` |
| `GET /v1/instances` | Instance ID, model, engine, GPU, state, `ready`, `loaded` and `busy`. Unknown values are `null` |
| `GET /v1/resources` | GPU, CPU and RAM totals without process names, paths or error messages. Memory is in MiB, utilization in percent and power in watts. `partial` flags missing data |
| `POST /v1/chat/completions`, `POST /v1/completions` | JSON or an SSE stream when `stream` is true |
| `POST /v1/images/generations` | One ImageGen PNG in `data[0].b64_json` |
| `POST /v1/audio/transcriptions` | Whisper transcription of a multipart or binary request |

For a managed model, use its package ID in the `model` field, for example `"model": "qwen-05b"`. The gateway lists one entry per installed package and routes to a matching running instance. The optional `metadata.variants` field contains the installed concrete IDs. Existing clients can still request `GET /v1/models/pkg/qwen-05b/q4/llama-cpu` or send that full ID to select the exact variant. Local model IDs, local labels and reserved names such as `auto`, `default` and `whisper-1` take priority. Packages with conflicting names appear under their full IDs. Inference requests never fetch or install a dependency.

The gateway also accepts these routes without the `/v1` prefix. Use `"model": "auto"` when only one running instance handles your request. To select a specific instance, set the `X-Shoo-Instance` header to an ID from `GET /v1/instances`. When the same named LLM is ready on several GPUs, Shoo prefers the largest context unless you specify an instance. An ambiguous automatic choice returns HTTP 400, an unknown model returns 404, and a model that is not ready returns 503.

Start a compatible model before each request. These examples assume the default configuration without a shared client key.

```sh
api=http://127.0.0.1:8410/v1
curl -fsS "$api/models?capability=chat"
curl -N "$api/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Name a color."}],"stream":true}'
curl -fsS "$api/audio/transcriptions" -F model=whisper-1 -F file=@speech.wav
curl -fsS "$api/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"auto","prompt":"A wooden chair","size":"512x512","seed":42,"response_format":"b64_json"}'
```

For vision, send `text` and `image_url` parts in the chat message's `content` array. Use an inline data URL such as `data:image/png;base64,...` for `image_url.url`. JPEG, WebP and GIF also work when supported by the engine. The gateway rejects remote image links and file paths. For transcription, `whisper-1` selects the only active Whisper instance. The gateway preserves the binary content of `file` and the multipart boundaries.

For image generation, send a `prompt` and optionally `size`, `seed`, `n=1` and `response_format="b64_json"`. The default size is 1024×1024. Use multiples of 16 between 256 and 1536 for both dimensions, up to 1,048,576 pixels in total. Seed −1 selects a random seed.

Shoo calls `generate_image` on the local stateless ImageGen MCP server, validates metadata and `resources/read` chunks, and requests `release_media` even if assembly fails. The gateway removes the temporary file. If the connection fails before ImageGen returns a resource URI, cleanup depends on the server.

## Authentication and access

Legacy configurations allow clients on the same machine to access models without a key. This includes other local users. To protect every route, set `key_file`. You can give MCP clients a separate key using `mcp_key_file`. Add the settings you need to the existing `[gateway]` section.

```toml
[gateway]
host = "127.0.0.1"
port = 8410
key_file = "~/.config/shoo/client.key"
mcp_key_file = "~/.config/shoo/mcp-client.key"
allowed_origins = ["http://localhost:3000"]
```

Each key file must belong to the current user, be private (mode 0600) and contain one random token without spaces. Send it as `Authorization: Bearer <token>`. Routes under `/mcp/` always require a token. The gateway checks `mcp_key_file` first and falls back to `key_file`. If neither is configured, starting the gateway creates a random token in `$XDG_RUNTIME_DIR/shoo/mcp.key` with mode 0600. Set a persistent key file for clients that need to reconnect across user sessions.

The gateway strips client credentials, cookies, arbitrary headers and query strings before forwarding requests. Whisper, ImageGen and MCP use their own backend keys. An isolated ImageGen instance gets a temporary key. On Linux, Shoo verifies that the local TCP listener belongs to the user service's cgroup v2. If the gateway cannot read `/proc/net/tcp`, the service's file descriptors or its cgroup, the request fails. The gateway does not follow redirects.

CLI clients may omit `Origin`. Browsers can use only the gateway's local origins by default. To allow a trusted local web app, add its exact HTTP or HTTPS origin on `localhost` or `127.0.0.1` to `allowed_origins`. Give the MCP key only to clients you trust with every available tool, including tools that interact with external services or local files.

## MCP

Run `shoo mcp status` to list servers. In **Recipes**, press **F** and choose **MCP**. Press **Enter** to start a server or **X** to stop it. From the CLI use `shoo mcp start <name>` and `shoo mcp stop <name>`. Connect a [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) client to `http://127.0.0.1:8410/mcp/<name>`. An active ImageGen model also provides `/mcp/imagegen` unless a configured service already uses that name.

- POST accepts a single JSON-RPC 2.0 message with `Content-Type: application/json` and `Accept: application/json, text/event-stream`. Follow [MCP initialization and version negotiation](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) and send `notifications/initialized`. Retain the returned `Mcp-Session-Id`, if present, and send it with `Mcp-Protocol-Version` on subsequent requests.
- GET with `Accept: text/event-stream` opens a stream for server messages. The gateway forwards `Last-Event-ID` to HTTP servers. DELETE ends a session when supported by the server.
- To [cancel an MCP request](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/cancellation), send `notifications/cancelled` with the original `requestId`. Disconnecting releases the proxy connection. The tool may keep running.
- Personal MCP commands use one [service recipe](services.md) per server. Choose `transport = "stdio"` or specify a loopback HTTP endpoint. Commands run with your user privileges. Use the Shoo package installer for third-party servers.
- For stdio, the user service opens a Unix socket. Health checks verify the socket. Each initialization starts a separate process. The adapter allows up to eight sessions per service and 64 outstanding requests per session. Sessions end on DELETE or after 30 minutes of inactivity. The stdio event stream has no replay. Managed package units also limit tasks to 256 and memory to 25% of system RAM, disable core dumps and set `NoNewPrivileges`.

The gateway allows 64 concurrent connections. Maximum request body sizes are 64 MiB for inference and 16 MiB for MCP. Read timeouts are 30 seconds for clients and 600 seconds for backends. The legacy HTTP+SSE transport with separate message and event URLs is unsupported.
