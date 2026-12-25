# Trust boundaries

Treat downloaded recipes, model files and executable packages as untrusted. A checksum identifies content. It cannot certify behavior. Review the upstream source and required permissions. Report suspected security problems privately to the project maintainers. Avoid including private prompts, credentials, machine identifiers or full logs.

## What runs where

- Shoo parses recipe TOML with a bounded schema. A document can refer to packages and set validated inference options. It cannot invoke a shell or select private files, credentials, sockets, environment variables, port forwarding or a device to evict.
- Search uses cached metadata. Explicit remote lookups, catalog refreshes and approved downloads contact upstream servers from the host. A server can observe the network address, request time and requested path. Do not put secrets in links. Recipe URLs require public HTTPS. The reader pins its DNS result, rejects private destinations and redirects, and sends no credentials.
- Host code handles downloads, hashes, receipt validation and bounded archive extraction. Shoo does not execute setup scripts, wheel hooks or upstream installers on the host. Packages from the registry and configured local engines opening managed weights run in a private bubblewrap namespace. Launch fails if the required isolation is unavailable.
- The worker gets a clean environment, selected read-only files, a private temporary directory, system programs and libraries, and the requested device nodes. Some CUDA workloads need system headers and a compiler for private runtime code generation. The network namespace has private loopback. A bounded bridge forwards local requests through Unix socket pairs. Image and speech workers get per-instance keys.
- Model Python, including MOSS loaders, needs additional approval for the specific model revision and GPU. The worker verifies the selected snapshot. Changes to the reviewed plan, recipe or component identities invalidate approval.

## Limits

Local service commands you write yourself, existing systemd units and legacy models outside managed storage are trusted host configuration. They are separate from portable recipes. Never copy a stranger's service command into your personal configuration. Protect your application checkout and your user account.

A worker can see requests sent to it and can return arbitrary responses. Its logs and responses may contain input data. Keep the gateway local, use its authentication settings on shared hosts, and avoid sending sensitive prompts to untrusted models. Isolation shares the kernel, NVIDIA driver and selected hardware. It does not eliminate driver bugs, side channels, resource exhaustion or malicious output. VRAM and allocator budgets are estimates, not hard isolation between tenants.

The reusable deployment check is [documented here](docs/testing.md). It exercises a fixture engine denied access to host files, a host loopback server and secret environment variables. No test can guarantee absence of all data leaks.
