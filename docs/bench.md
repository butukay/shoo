# Overnight benchmarks

## Run from the terminal UI

1. Open **Recipes** with **2**. Use **←** and **→** to choose a GPU or **C** for CPU. Select a model recipe and press **Space** to mark its settings or **T** to pick another profile. You can compare several profiles of one model.
2. Press **B** to edit the plan. Choose repeats, settings, workloads and a time limit. Power sweeps are optional. Review the trials, downloads and requested permissions before starting.
3. You can close the UI once the worker starts. Open **Benchmarks** with **4** to check progress. **Enter** opens a report, **X** requests cancellation and **V** resumes an interrupted job.
4. Press **S** and enter a row number to save its model settings as the local `best` profile. Saving a profile leaves the power limit unchanged.

## Run from the CLI

Use `shoo status`, `shoo list` and `shoo package list` to find device and model IDs. For a quick CPU plan, run `echo '{"gpu":"cpu","cases":[{"model":"qwen-05b"}]}' | shoo bench plan -`. Shoo chooses a compatible build and the package’s default profile.

The [sample plan](night.json) schedules 24 measured trials plus warmups across two CPU quantizations, two context sizes, two workloads and three repeats.

```json
{
  "gpu": "cpu",
  "cases": [
    {"model": "qwen-05b", "artifact": "q4"},
    {"model": "qwen-05b", "artifact": "q8"}
  ],
  "matrix": {"context": [4096, 8192]},
  "workloads": [
    {"prompt": "Compute 12 + 30. Output the number alone.", "expected": "42", "seed": 42, "max_tokens": 64},
    {"prompt": "Reply with only the lowercase name of the capital of Italy.", "expected": "rome", "seed": 7}
  ],
  "repeats": 3,
  "warmup": 1,
  "timeout": 300,
  "budget": 7200,
  "until": "07:00",
  "wait": 60
}
```

Preview the plan with `shoo bench plan night.json`. This checks the catalog, settings and conflicts without installing packages. The preview lists sources, checksums, permissions and the plan ID. The `seconds` estimate uses trial timeouts and the budget. Hashing, installation and cleanup can add overhead. The download estimate sums unique files before checking the local cache. If two packages or quantizations use the same build, `dependencies` lists the build once, including its version, reuse status and dependents. Each installation's `download_bytes` counts only additional files. The total is `download_bytes` at the top level. The worker uses the exact variants and approvals from the reviewed plan, even when resuming.

Start with `shoo bench run night.json`. For each requested action, review the details and append the corresponding flag. Replace `SHA256` with the preview's `id`.

| Flag | Permission |
| --- | --- |
| `--approve-install SHA256` | Download and install the listed revisions and builds with the stated sandbox permissions |
| `--approve-code SHA256` | Run the listed Python code bundled with model weights in isolation on the selected device |
| `--approve-power SHA256` | Use the configured helper to change the selected GPU's power limit temporarily and restore its original value |

The plan ID changes with the device, power range, revision or settings. The command returns a job ID. Use it in place of `JOB` below.

```sh
shoo bench status
shoo bench report JOB
shoo bench report JOB --json
shoo bench cancel JOB
shoo bench resume JOB
shoo bench save JOB --rank 1
```

For `resume`, repeat any required approvals using the saved plan ID from `shoo bench report JOB --json`. Create a new plan if the model files have changed.

## Settings and workloads

- **Device.** Enter an index, a UUID or `cpu`. Each plan targets one device and records the GPU UUID when applicable.
- **Cases.** A package ID such as `qwen-05b` is enough. An existing local ID takes precedence. Shoo resolves the artifact, build and settings for the selected device during preview. Use optional `artifact` and `engine` fields with a package ID for controlled comparisons. Existing full IDs such as `pkg/qwen-05b/q4/llama-cpu` continue to work. A case may also set `preset`, `options` and `matrix`. The `preset` field selects a model settings profile. Omitting both `preset` and `options` uses the device’s effective settings. Explicit options override the profile or adapter defaults. For example, `{"model":"qwen-05b","preset":"compact","options":{"parallel":2}}` requests two server slots with the compact profile.
- **Matrix.** Case-specific fields override the corresponding global axes. Shoo pairs each settings combination with each workload and shuffles their order for each repeat using the plan's seed. A plan can contain up to 10,000 trials. Use separate plans for different workload types.
- **Time limits.** `timeout` caps each trial in seconds, including waiting for the GPU, startup, warmup and measurement. `budget` counts seconds from submission. `until` sets the next occurrence of a local HH:MM time. The earlier deadline wins. The worker checks cancellation between operations and during requests. A pending system call, network timeout or service shutdown can delay cleanup.
- **Conflicts.** A busy device is skipped immediately or after `wait` seconds. Every instance on the target device is checked, including additional placements. Shoo leaves other services running. `max_load` caps initial GPU utilization as a percentage. Normal trials record external graphics activity and skip competing compute processes. Power trials require exclusive access, including graphics.
- **Cold and warm runs.** Each trial starts a fresh instance. Cold startup ends at service readiness. The OS file cache stays intact. ImageGen may load weights during the first request. After `warmup` batches, `stabilize` can add a period of sustained requests in seconds. The loop ends after several similar temperature readings or at the next batch boundary after the target duration. Disabling both stages measures the first request. Repeated prompts may use the prefix cache.
- **Concurrency.** A workload's `concurrency` controls simultaneous requests from 1 to 32. The model's `parallel` setting controls server slots where supported.

| Workload | Example entry in `workloads` |
| --- | --- |
| Chat | `{"prompt":"2+2? Reply with just the number.","expected":"4","temperature":0.0,"top_p":1.0,"max_tokens":64,"seed":1,"concurrency":2}` |
| Vision | `{"image":"./sample.png","prompt":"Which color dominates?","expected":"blue","seed":1}` |
| Image generation | `{"prompt":"A green teapot","width":512,"height":512,"seed":42,"reference":"./reference.png","max_mae":0.05}` |
| Speech | `{"audio":"./sample.wav","reference":"the expected transcript","max_wer":0.1}` |

Set `temperature` and `top_p` in the chat workload. The plan records the prompt, sampling parameters and seed. The response must match `expected` exactly after trimming leading and trailing whitespace. Vision accepts a local PNG or JPEG.

For ImageGen, set steps and guidance in `options` or `matrix`. The reference must be a non-interlaced, 8-bit RGB or RGBA PNG of the same dimensions. Mean absolute error (MAE) measures pixel differences in RGB on a scale from 0 to 1. It measures similarity to that reference and cannot judge artistic quality.

Speech requires a local PCM WAV file and a reference transcript. Word and character error rates (WER and CER) use case folding and normalized whitespace, preserving punctuation. A run without a quality criterion can measure speed but cannot earn a recommendation.

## Read the report

Shoo groups trials by weight SHA-256, quantization and workload. Compare engine builds within one group. Different quantizations get separate groups. The JSON report records settings, build and library versions where available, driver, CPU, memory and device identity. For local builds without version metadata, Shoo records the executable or launcher checksum. Changes to external libraries may go undetected.

- **Chat.** Throughput uses the token count from `usage` and elapsed batch time. Time to first token (TTFT) ends at the first nonempty delta, including reasoning. `prefill_tps` uses server timings. The separate `prompt_over_ttft` estimate includes transport overhead. Decode speed uses server timings or an estimate based on token count and the first and last deltas. Inter-token timing requires matching delta and token counts. Otherwise the report shows delta intervals. An SSE stream that ends before `[DONE]` fails the trial.
- **Images and speech.** Image metrics include generation and retrieval time, images per second and MAE with a reference. Speech metrics include latency, real-time factor (RTF), WER, CER and audio seconds processed per second. Batch throughput includes client processing.
- **Distribution and memory.** The report shows median throughput and range. JSON includes p50 from three observations and p95 from twenty. VRAM peaks cover the entire GPU. System RAM usage uses MemAvailable. Brief peaks between samples can be missed. Individual trials are stored in `$XDG_STATE_HOME/shoo/bench/JOB/rows`, normally `~/.local/state/shoo/bench/JOB/rows`.
- **Recommendations.** All repeats must finish with measured throughput, background checks and passing quality. **Speed** chooses the highest throughput. **Efficiency** minimizes joules per unit of work. **Balanced** minimizes energy per unit among results reaching at least 95% of peak speed. The energy profiles require complete measurements. Check the source before comparing values from different sensors.
- **Stale results.** Saving a row adds a local `best` profile. Changes to the weights, device, driver or detected engine version mark the report stale and hide the recommendation.

## Temporary GPU power limits

Set `watts` to a list of integers within the driver's range. Review `power_limits`, `watts` and `refine_watts` in the preview. The initial sweep covers the requested values. A second pass tries one integer midpoint in each gap that has room for it. Set `"refine": false` to disable this pass. The approved list bounds all test values.

After explicit approval, Shoo checks permissions with `sudo -n -l` for the existing `/usr/local/libexec/shoo-power` helper. If permission checks fail, the worker measures at the current limit. Only this helper can apply changes via `sudo -n`. The benchmark never installs the helper, grants privileges or changes the persistent `power.json` preference.

Before writing, Shoo records the original and expected limits in a synced recovery log under `temporary-power` beside the `bench` directory. A per-UUID lock protects each trial. The worker checks the applied limit, temperature, hardware throttling and competing workloads. The default `max_temp` is 82 °C. Choose a threshold appropriate for your device.

After each trial, including cancellation or failure, Shoo attempts to restore the previous measured limit. An external change takes precedence and leaves a log ending in `.intervention`. Recovery runs when opening the UI, during `session-init`, on worker startup or manually with `shoo bench recover`. Keep the job's plan and status files for approval checks. Power loss, driver failure or loss of permission can delay or prevent recovery. A concurrent change to the same numerical limit cannot be distinguished from the worker's own change.

**Energy covers the selected GPU, including background activity.** It excludes CPU, RAM, power supply losses and other devices. The preferred source is the change in [NVML TotalEnergyConsumption](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) in millijoules. If the counter resets or no usable delta is available, a complete power trace allows trapezoidal integration. This estimate is sensitive to sensor averaging, especially for short requests. Exact uncertainty is unknown. The log records the source, largest sampling gap, counter resets and [clock event masks](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlClocksEventReasons.html). The measured batch covers requests, response retrieval and client checks. The `full` interval starts before service startup and includes warmup.

## Recovery and privacy

The worker runs in a separate process in your user session. Closing the UI leaves it running. After reboot or session termination, use `resume` to continue from the saved results. Completed trials, recorded errors and skips stay in the log and will not run twice. Create a new plan to retry skipped cases. A request interrupted before its result reached disk may run again. The original deadline still applies. Cleanup checks the job lock, instance owner and service ID.

The local plan contains user text, paths and system information. Keep it private. The built-in export omits these fields along with identifiers, weight hashes and error messages. Review it before writing a new local file.

```sh
shoo bench export JOB
shoo bench export JOB --write summary.json --approve PREVIEW_SHA256
```

Shoo does not upload results. Installing packages requires access to the upstream sources listed in the plan.

The HyperQwen scripts under `runtime/hyperqwen/bench` provide useful reference cases for SSE handling in `harness.py`, TTFT in `seat_ttft.py` and concurrency in `conc_ladder.py`. Shoo's standard-library client contacts only the benchmark's own loopback instance. It does not automatically invoke specialized vLLM scripts that prepare corpora, read external keys or launch their own servers.
