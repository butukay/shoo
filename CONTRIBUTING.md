# Contributing to Shoo

To share a model without shipping any artifacts, start with [one portable TOML file](docs/recipe-sources.md#write-a-recipe). Put it in `registry/recipes/`, run `bin/shoo recipe index > recipes.toml`, review the index and include both changes. Try `bin/shoo run ID --dry-run` on a clean profile. Include the tested hardware and disclose unverified combinations.

For a new model, first check whether an [existing reference](docs/references.md) or a [recipe](registry/recipes/qwen-chat.toml) can reuse an engine. Add a registry entry when other users would benefit from a pinned file selection or a reusable dependency.

1. Follow [the package guide](docs/packages.md#contribute-a-package). Link the upstream project, version, license and download origin. Pin the revision, sizes and hashes. Keep weights, credentials, local caches and personal paths out of the change.
2. Run `bin/shoo package validate`. Preview the resulting recipe with `bin/shoo install registry/recipes/qwen-chat.toml --device cpu --dry-run`, substituting your file and device. Check that selecting an item never starts an installer.
3. Add a small offline test with generated files. Cover a failed or cancelled operation as well as a successful one. Run [the fixture suite](docs/testing.md) in a private environment.
4. Include the commands and results in your change. Identify which checks used fixtures, which ran on hardware and which remain untested. Use synthetic data for screenshots. Remove tokens, prompts, device identifiers, private paths and personal service URLs from logs.

Keep executable changes separate from data updates so reviewers can inspect the trust boundary. Explain any additional filesystem, device or network access a worker needs. A pinned digest verifies the downloaded bytes. It cannot establish that the code is safe.

## Before publishing

Run `python3 scripts/check_release.py --staged` after staging your changes. It scans the exact index for unexpected paths, key and token patterns, binary files and broken local links. Run it without flags only in a clean, extracted source archive. Review screenshots and the staged diff yourself. Pattern checks cannot identify every secret.
