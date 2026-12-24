# Pascal MoE Tuner — Auto-Tune 8–16 GB GPUs for `llama.cpp` MoE & Speculative Decoding

[![CI](https://github.com/kaswani29/pascal-moe-tuner/actions/workflows/ci.yml/badge.svg)](https://github.com/kaswani29/pascal-moe-tuner/actions/workflows/ci.yml)

**Automatically find the fastest `llama-server` flags for low-VRAM GPUs (GTX 1070 / 1080 Ti & 8–16 GB cards)** running large MoE models + speculative decoding (`--moe-cache-mib`, `cpu-share`, `-ncmoe`, `dflash`/`dspark`/`mtp`), then export a ready-to-run `llama-swap.yaml`. Runs one candidate at a time, compares against a baseline, and writes raw measurements plus a Markdown report.

![pascal-moe-tuner Pareto sweep and auto-exported llama-swap.yaml on EVGA GTX 1070 8 GB](assets/pareto_hero.png)

![pascal-moe-tuner animated terminal walkthrough: detect, tune, and export-swap](assets/tuner_demo.gif)

An 8–16 GiB NVIDIA Pascal card such as a GTX 1070 or GTX 1080 Ti (`sm_61`) can still make good use of a host with plenty of RAM. Modern mixture-of-experts (MoE) models may have many more weights than will fit in VRAM. Keeping some experts on the CPU can leave room for the most useful GPU work. Dense models face a different trade-off when the main weights, draft model and KV cache compete for the same memory. The fastest combination depends on the model, driver, context and CPU memory bandwidth.

Python 3.10+ · standard library only at runtime · Apache-2.0 · Companion to [`kaswani29/gtx1070-local-ai-noca`](https://github.com/kaswani29/gtx1070-local-ai-noca)

**New in v1.0.0** — `route-export` selects an engine for each model and writes one multi-model `llama-swap.yaml` without running benchmarks.

## Quick start

From the repository root, run the module directly or install the console command. Editable installation uses setuptools 77.0.3 or newer at build time.

```bash
python3 -m pascal_moe_tuner --help
python3 -m pip install -e .
pascal-moe-tuner --version
```

Try a complete simulation without a GPU, model files, network access or server binaries.

```bash
python3 -m pascal_moe_tuner detect --mock --json
python3 -m pascal_moe_tuner tune --mock --moe --name experts \
  --model /models/experts.gguf --mmproj /models/vision.gguf \
  --draft-model /models/draft.gguf --draft-size-mib 1024 \
  --max-candidates 12 --pp-tokens 2048 --out-dir demo
python3 -m pascal_moe_tuner report --input demo/report.json
python3 -m pascal_moe_tuner export-swap --input demo/report.json --out demo/llama-swap.yaml
```

For live measurements, use a Linux host with `nvidia-smi`, `lscpu`, a working CUDA build of `llama-server` and an unused local port. Check the server's `--help` for the flags you intend to test. Expert caching and speculative modes depend on the llama.cpp revision, fork and model. Building for Pascal alone does not add those features. Unsupported flags and incompatible model heads can produce failed candidates. Inspect their notes before interpreting a win.

```bash
pascal-moe-tuner detect
pascal-moe-tuner tune --moe --model /models/experts.gguf \
  --llama-server-bin ./llama.cpp/build-sm61/bin/llama-server \
  --ctx-size 8192 --runs 5 --pp-tokens 2048 --out-dir tuning-results/moe

pascal-moe-tuner tune --dense --model /models/main.gguf \
  --draft-model /models/draft.gguf --draft-size-mib 3072 \
  --ctx-size 16384 --runs 5 --out-dir tuning-results/dense
```

## Command reference

Use `--help` after any command for the full argument list. Global `--version` prints the package version.

### `route-export --model SPEC … [--models-file models.json]`

```bash
pascal-moe-tuner route-export --mock-gpu 8gb --storage hdd \
  --model gemma4-gsq-iq2s --model loyal-6gb --model qwen4-gsq-iq3-xxs \
  --out llama-swap.yaml
pascal-moe-tuner route-export --mock-gpu 24gb --model chat=/models/chat.gguf \
  --models-file models.json --json
```

Repeat `--model` with a local GGUF, `alias=path` or a `vram-plan` preset. Presets use synthetic metadata and a relative `<preset>.gguf` path. To set deployment paths, aliases or an explicit `engine`, use a JSON array or a manifest like this one.

```json
{
  "models": [
    {"alias": "vision", "model_path": "/models/gemma4.gguf", "mmproj_path": "/models/vision.gguf"},
    {"alias": "lookup", "preset": "qwen4-gsq-iq3-xxs", "model_path": "/models/qwen4.gguf",
     "ple_path": "/models/ngram.gguf", "aliases": ["fast"]}
  ]
}
```

| Model and hardware | Automatic engine |
|---|---|
| Loyal or rotated ternary TQ1_0 | `loyal6gb` |
| Split PLE, Qwen4 N-gram or explicit `ple_path` with ≥24,576 MiB RAM | `polystrata` |
| MoE on `sm_61`, or dense on `sm_61` with ≤12,288 MiB VRAM | `pascal-turbo` |
| Other deployments, including dense models on a P40 | `llama-server` |

Below the RAM threshold, PLE models fall back to `pascal-turbo` on `sm_61` or `llama-server` elsewhere with a warning. On HDD, the YAML includes a PolyStrata prewarm comment. `--wrap-hdd-prewarm` runs it before startup only for an explicit PLE file or an inferred second shard.

Hardware defaults to local detection. Use `--ssh-host` for remote detection, or `--mock-gpu 8gb|11gb|24gb|non-pascal` for offline planning. Override resources with `--gpu-arch`, `--vram-mib`, `--ram-mib` and `--cpu-cores`. Each binary defaults to its engine name. Set the corresponding `--<engine>-bin` to your installed build. Confirm model paths and supported flags before deployment. `--json` selects a schema-v1 plan with commands, notes and warnings. `--out` writes the selected format atomically.

### `detect [--ssh-host HOST] [--json] [--mock]`

Print CPU model, cores and threads, available and total RAM, and the GPU inventory. JSON adds source, power limit when available, compute capability and architecture. The primary GPU is the lowest NVIDIA index. The planner and telemetry use this GPU, so isolate the intended GPU and keep unrelated GPU workloads idle. macOS supports CPU and RAM inventory. Live tuning requires an NVIDIA GPU.

### `doctor [--llama-server-bin PATH] [--llama-cli-bin PATH] [-t N] [--json] [--strict]`

Check the local host before benchmarking. The command looks for both executables on `PATH` unless you supply their paths. Use `--threads N` or `-t N` to check a planned server thread count.

```bash
pascal-moe-tuner doctor --llama-server-bin ./llama.cpp/build-sm61/bin/llama-server -t 3
pascal-moe-tuner doctor --json --strict
```

The report covers OpenMP linkage and wait settings, CPU oversubscription, RAM and swap pressure. Linux checks include NVIDIA VRAM and PCIe links, hugepages and swappiness. macOS reports Metal support and the wired GPU memory cap. Recommendations leave system settings unchanged.

Use `--json` for a schema version 1 report. Warnings such as missing auto-discovered binaries or an unavailable GPU exit 0 by default and 1 with `--strict`. An invalid explicit binary path or a fatal error always exits 1.

### `vram-plan [model.gguf] [options]`

Estimate a GPU budget before starting a server. Supply a local GGUF v3 file or a preset. Alongside `gemma4`, `qwen4`, `nemochonk` and `dense`, two presets model dense alternatives for 8 GiB cards.

- `muse-glimmer-8gb` uses 7,117 MiB of 29.6B `IQ2_XXS_RXS` weights. With two KV heads and a 2,048-token window on three of every four layers, `q8_0` KV takes 263 MiB at 32K and 484 MiB at 64K. Full GPU placement leaves 300 and 79 MiB respectively after compute overhead, below the default 512 MiB safety margin.
- `loyal-6gb` uses 5,878 MiB of 26.9B rotated ternary `TQ1_0` weights, leaving 2,314 MiB for KV and overhead.

```bash
pascal-moe-tuner vram-plan /models/experts-00001-of-00002.gguf --vram-mib 8192 --ctx 16384 --kv-type q8_0
pascal-moe-tuner vram-plan --mock-arch gemma4 --mmproj-mib 800 --cpu-cores 4
pascal-moe-tuner vram-plan --mock-arch qwen4 --draft-mib 512 --json
pascal-moe-tuner vram-plan --mock-arch qwen38-27b-gsq-iq3s-mtp --vram-mib 16384
```

**Verified GSQ-RCO presets.** GPU GiB counts eligible weights before fitting, KV cache and compute buffers. The planner treats `token_embd.weight`, per-layer embeddings (PLE) and N-gram tables as CPU lookups using 0 MiB VRAM.

| Preset | File GiB | GPU GiB | CPU `token_embd` | Placement notes |
|---|---:|---:|---:|---|
| `qwen4-gsq-q3k-xxs` | 13.47 | 12.07 | 970 MiB | Shard 1, optional 467 MiB MTP excluded from GPU |
| `qwen4-gsq-iq3-xxs` | 14.47 | 13.07 | 970 MiB | Shard 1, same MTP handling at 3.25 bpw |
| `inkling-gsq-iq2s` | 8.36 | 7.50 | 883 MiB | Middle 12 layers loop 3×, dspark draft uses `--draft-mib 385` |
| `gemma4-gsq-iq2s` | 8.09 | 7.43 | 672 MiB | Split PLE builds take `--ple /path/to/gemma4-ple.gguf` |
| `qwen38-27b-gsq-iq2xs` | 7.84 | 7.68 | 165 MiB | IQ1_M embedding, expect CPU spill on 8 GiB |
| `qwen38-27b-gsq-iq3s-mtp` | 11.29 | 11.03 | 265 MiB | IQ2_S embedding, 332 MiB MTP included. Try 16,384 MiB on a 24 GB M4 |
| `glimmer-gsq-iq2xs` | 10.24 | 7.73 | 2,565 MiB | BF16 embedding, optional dflash draft uses `--draft-mib 1796` |

Both Qwen4 presets need the CPU/SSD N-gram table. Symlink the BF16 or Q8_0 table as numbered shard 2 using the command in the plan, or pass `--ple /path/to/Qwen4-35B-A3B-ngram-*.gguf` to a supported `llama-server` build.

The inspector reads metadata and tensor directories, skips tensor payloads and discovers numbered siblings. Missing shards trigger a warning and proportional extrapolation. KV estimates use each layer's KV heads, head dimensions and sliding window. The plan budgets compute buffers, a 512 MiB margin, draft and projector space before recommending an expert cache in 128 MiB increments. It suggests `--no-mmproj-offload` when the projector crowds out that budget. Draft and projector sizes reserve memory only. Add their file paths to the example command for deployment. Check actual VRAM with a live run.

### `rco-profile [allocation | --arch {moe,dense}] [options]`

Turn a local ISTA-DASLab allocation into a shell-quoted `llama-quantize` example, or start with a built-in sensitivity heuristic. The command only prints a profile. Heuristic tiers from 2.5 to 3.5 bits per weight in 0.25 steps are estimates.

```bash
pascal-moe-tuner rco-profile Qwen4-35B-A3B-GSQ-RCO-IQ2_S.rco-allocation.txt --imatrix imatrix.gguf
pascal-moe-tuner rco-profile --arch moe --target-bpw 2.75 --flags-only
pascal-moe-tuner rco-profile --arch dense --target-bpw 3.5 --json
```

Files default to `--granularity compact` for lossless grouping. Use `exact` for one rule per tensor or `role` for the most frequent type per role across layers. Heuristics use `role`. Float norms, routers and biases are skipped unless you pass `--include-fixed`. The embedding keeps its declared type. Check warnings for types such as `Q2_0` that may need a patched build.

Set `--input-gguf`, `--output-gguf` and `--base-quant` to customize the example. Use `--flags-only` for shell-quoted overrides or `--json` for a schema version 1 profile.

### `tune --model PATH [options]`

| Option | Meaning and default |
|---|---|
| `--name NAME` | Alias, defaulting to the model filename stem |
| `--moe` or `--dense` | Enable expert sweeps or use the default dense plan |
| `--mmproj PATH` | Multimodal projector passed to the server |
| `--draft-model PATH`, `--draft-size-mib N` | Draft GGUF and estimated GPU footprint. A live local run rounds the file size up to MiB if omitted. Supply the size explicitly for remote runs and simulations, where the default is zero |
| `--ctx-size N` | Context capacity, 8192 tokens |
| `--runs N` | Timed short generations per prompt set per candidate, 3 |
| `--prompt-mode novel\|repeat\|both` | Distinct tasks (default `novel`), a warmed prompt, or both sets |
| `--allow-unsafe-lm-cpu-share` | Include the risky load-mode and CPU-share combination on small hosts |
| `--pp-tokens N` | Approximate long prompt length, disabled at 0. Leave room for BOS and generation |
| `--max-candidates N` | Upper bound including baseline, 48 |
| `--llama-server-bin PATH` | Server executable, default `llama-server` on PATH |
| `--host HOST`, `--port PORT` | Bind address and port, default `127.0.0.1` and `8080` |
| `--ssh-host HOST` | Run on a remote host with noninteractive OpenSSH and Python 3 |
| `--cuda-cache-path PATH` | Writable persistent cache directory, default `/var/cache/llama-cuda` |
| `--out-dir DIR` | Default `tuning-results/`, containing `report.json`, `report.md` and, with a winner, `llama-swap.yaml` |
| `--json-out PATH`, `--md-out PATH`, `--swap-out PATH` | Override individual file locations |
| `--dry-run` | Record planned commands without launching any process. No winner or YAML |
| `--mock` | Simulate throughput, memory pressure, OOMs, power and speculative acceptance |

Dry runs and mock runs use a fixed 11 GiB GTX 1080 Ti profile with 10 GiB free and 128 GiB of host RAM. Both modes skip discovery and all SSH activity. Their output is labeled. Use distinct output directories for experiments. A failed or dry run leaves an existing YAML file untouched.

Live `--ssh-host` uses SSH batch mode for detection and telemetry. It forwards the same local port to the remote server and uses a Python supervisor to stop the child on channel closure. Model, binary and cache paths must exist on the remote machine. Use absolute paths, a preconfigured SSH destination and an unused port at both ends. Leave the server bound to loopback unless you have arranged appropriate network access controls. Reports are written locally. No SSH client or remote supervisor appears in the deployed swap command.

### `report --input REPORT.json [--out REPORT.md]`

Regenerate Markdown without tuning. Omit `--out` to write to stdout. Schema version 1 stores the hardware snapshot, model, complete plan and commands, individual timed runs, telemetry summaries, failures, baseline, winner and frontier IDs.

### `export-swap --input REPORT.json [--out llama-swap.yaml]`

Export the successful winner. Override the saved settings with `--llama-server-bin PATH`, `--cuda-cache-path PATH` or `--model-alias NAME`. Output defaults to stdout. Only deploy configurations from trusted reports. Review the generated command and paths under the service account.

Exit codes are 0 for success, 1 for runtime or export failure including no successful live or mock candidate, 2 for argument parsing errors, and 130 for an interrupted run. Individual failed candidates do not stop the search.

## Search and measurement

**Prompt bias.** The default `novel` mode warms up separately, then tests Python interval merging, a PostgreSQL rolling window and an asyncio worker pool. Longer runs use deterministic task variations. `repeat` warms and times the same prompt. With `--prompt-mode both`, each set gets `--runs` measurements and only the novel median ranks candidates. The CLI and report warn when the warm median reaches **1.25×** the novel median. This comparison can reveal optimistic MoE or ngram cache results. Prompt difficulty can also affect the ratio.

**Small CPUs.** On hosts with six or fewer cores, use `-lm none` with `--moe-cache-cpu-share 0.0` for 30B–95B MoEs. The search skips shares of 0.5 or higher with `-lm none` unless you pass `--allow-unsafe-lm-cpu-share`. The CLI and report flag skips and overrides.

In four-core GTX 1070 profiling, `libgomp` spin barriers consumed 33.5–34.7% of CPU cycles even without contention at the default `GOMP_SPINCOUNT=300000`. With `-t 4`, `-lm none` and a positive CPU share, pinned RAM woke `kcompactd0`, causing 28,351 involuntary context switches and an 83–90% throughput drop. At `cpu_share=0.95`, cache hit rates fell on both models (54.7% -> 37.5% on NemoChonk, 83.6% -> 68.2% on Inkling). Benchmarks on up to six cores and all llama-swap exports set `OMP_WAIT_POLICY=PASSIVE` and `GOMP_SPINCOUNT=0` for OpenMP binaries.

1. **Start with a baseline.** The first candidate uses the same model files, context, GPU layer setting (`-ngl auto`) and necessary safety settings as the tuned candidates. A projector on a GPU with at most 12,288 MiB always gets `--no-mmproj-offload`, including the baseline. Above this threshold the planner leaves placement to the server unless explicitly overridden.
2. **Budget from free VRAM.** Start with the smaller of total and free memory. Reserve 512 MiB of safety space and a heuristic KV allowance of 128 KiB per context token, with a 256 MiB minimum. Add the draft size when present. For example, at 8192 tokens with a 3072 MiB draft, the minimum `--fit-target` is 4608 MiB. This is memory to leave free during fitting. Actual KV usage varies by architecture and precision.
3. **Explore placement.** MoE plans try `--moe-cache-mib` at 25%, 50% and 75% of the remaining budget, rounded down to 128 MiB, and try `--moe-cache-cpu-share` values 0.0, 0.5 and 0.95. With at least 32 GiB available RAM, `-ncmoe` ranges over 0, 8, 16 and 32 layers on GPUs up to 16 GiB, or 0, 4, 8 and 16 on larger GPUs. Less available RAM limits this to 0, 4 and 8. Dense plans try the base fit reserve and increases of 512 and 1024 MiB.
4. **Try speculation.** With a draft, the default `--spec-type` sweep covers `draft-dflash`, `draft-dspark`, `draft-mtp` and `draft-dflash,ngram-cache`. Without a separate draft, only the built-in MTP probe remains. It needs compatible weights. The planner deduplicates argument sets and rotates individual settings before combinations. The Python API accepts a `SearchSpaceConfig` for custom shares, cache fractions, layer counts, margins, `force_mmproj_cpu` and modes such as `draft-mtp,ngram-cache`. Set `spec_types=()` to skip speculation.
5. **Measure sequentially.** A shared mutex covers launch through reaping. Live POSIX runs also take a per-account advisory lock under `~/.cache/pascal-moe-tuner/`. The tuner polls `/health`, watches process exit, warms up with 8 tokens and requests up to 64 tokens per timed `/completion`. Generation throughput (tg) is the median server-reported rate. Optional prompt processing (pp) uses a repeated long input with prompt caching disabled. The JSON stores the server's actual prompt count when supplied. Acceptance is averaged over timed responses with usable counters. Missing metrics display as a dash.
6. **Compare successful runs.** Sampling uses device-wide `nvidia-smi` readings during startup and inference and a final sample. Peaks are sampled estimates. The tuner captures logs, classifies OOMs, errors and timeouts, and terminates, escalates and reaps the server before advancing. Highest median tg wins, then highest pp, then lowest peak VRAM. Missing secondary measurements rank behind measured values. The Pareto frontier retains every success for which no other result is at least as good on all three dimensions and better on one. The baseline can win.

## Ubuntu 24.04 build for Pascal `sm_61`

**Select CUDA Toolkit 12.8. CUDA 13 removed offline compilation for Pascal `sm_61`.** Check the compiler's version with `nvcc --version`. The CUDA version in the driver banner alone does not identify the selected compiler. The script rejects CUDA 13 and newer by default. `ALLOW_UNSUPPORTED_CUDA=1` bypasses the check without restoring compiler support. Versions below 12.0 generate a warning.

Install a compatible NVIDIA driver and the CUDA 12.8 toolkit for Ubuntu 24.04. With NVIDIA's CUDA APT repository configured, the versioned toolkit package is `cuda-toolkit-12-8`. Then run the following on the build host.

```bash
sudo apt-get update
sudo apt-get install build-essential git cmake ninja-build libcurl4-openssl-dev cuda-toolkit-12-8
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LLAMA_DIR="$PWD/llama.cpp"
export BUILD_DIR="$LLAMA_DIR/build-sm61"
export JOBS=8
export CUDA_CACHE_PATH=/var/cache/llama-cuda
export CUDA_CACHE_MAXSIZE=2147483648
sudo install -d -m 0750 -o "$(id -un)" -g "$(id -gn)" "$CUDA_CACHE_PATH"
nvcc --version
./scripts/build_llama_pascal.sh
"$BUILD_DIR/bin/llama-server" --version
"$BUILD_DIR/bin/llama-server" --help
git -C "$LLAMA_DIR" rev-parse HEAD
```

The script clones llama.cpp over HTTPS when `LLAMA_DIR` is missing. An existing checkout builds in place, including a compatible fork. Set `UPDATE_LLAMA=1` to fast-forward an existing branch. For repeat builds, record the printed commit, set `LLAMA_REF` to that full commit in a clean checkout and use the same compiler and host CPU. The script performs a detached checkout when a ref is supplied. Use a fresh build directory when changing CUDA toolkits or CMake generators.

The script defaults to `-DGGML_OPENMP=OFF` to use the native `ggml_threadpool` and avoid `libgomp` spin barriers. Run `./scripts/build_llama_pascal.sh --with-openmp` to opt in to OpenMP.

The build uses `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`. Native CPU tuning makes the build host important. Ninja is preferred with Make as fallback. The GPU query is optional. For a service, give its account ownership of the cache directory and persist the directory across restarts or container replacements. A warm CUDA JIT cache can avoid repeated PTX compilation stalls.

## Example output

This excerpt comes from the synthetic quick start. The numbers illustrate the format and do not predict physical hardware performance.

### Before vs. After

| Metric | Baseline | Best Tuned Winner | Delta / Speedup |
|:--|--:|--:|--:|
| tg tok/s (median) | 13.50 | 18.23 | +35.0% |
| pp tok/s | 179.00 | 241.65 | +35.0% |
| Draft Acceptance % | — | 61.00 | — |
| Peak VRAM MiB | 8806.00 | 8806.00 | +0.0% |
| Avg Power W | 171.00 | 189.60 | +10.9% |
| Max Power W | 171.00 | 189.60 | +10.9% |

The full report includes the hardware summary, Pareto frontier, all candidate statuses and the exact command. The generated `llama-swap.yaml` substitutes llama-swap's port variable. The Python function `generate_llama_swap_yaml` also accepts `proxy`, `ttl`, `aliases` and `health_check_timeout`.

```yaml
healthCheckTimeout: 300
models:
  "experts":
    env:
      - "CUDA_CACHE_PATH=/var/cache/llama-cuda"
      - "CUDA_CACHE_MAXSIZE=2147483648"
      - "OMP_WAIT_POLICY=PASSIVE"
      - "GOMP_SPINCOUNT=0"
    cmd: "llama-server -m /models/experts.gguf -c 8192 -ngl auto --host 127.0.0.1 --port ${PORT} --mmproj /models/vision.gguf -md /models/draft.gguf --no-mmproj-offload --spec-type draft-dflash --fit-target 2560 -lm auto"
```

## Development

```bash
python3 -m unittest discover -s tests -v
bash -n scripts/build_llama_pascal.sh
```

Tests use injected hardware, HTTP, telemetry and process doubles, a local Python child and fake build tools. They require no remote access, CUDA installation, real model or third-party test package.

See [LICENSE](LICENSE) for the complete Apache License 2.0.

---

## How `pascal-moe-tuner` Differs from Existing Tools

| Tool | Sweeps `--moe-cache-mib` | Sweeps `--moe-cache-cpu-share` | Sweeps `-ncmoe` | External Drafters (`dflash` / `dspark` / `mtp` + `ngram-cache`) | Auto `--no-mmproj-offload` & `--fit-target` Headroom | Outputs `llama-swap.yaml` + Pascal PTX Cache |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Upstream `llama.cpp` `moe-cache-tune.py` | Yes | Yes | No | No *(open VRAM bug #31911)* | No | No |
| `llamacpp-autotune` | Yes | No | Yes | `mtp` / `ngram-mod` only | Partial | No |
| **`pascal-moe-tuner`** | **Yes** | **Yes** | **Yes** | **Yes (`dflash`, `dspark`, `mtp`, stacked `ngram-cache`)** | **Yes** | **Yes (`llama-swap.yaml`)** |

Use upstream `moe-cache-tune.py` when you want trace-replay analysis on a single model; use **`pascal-moe-tuner`** to auto-tune an entire multi-model low-VRAM (8–16 GB) fleet with external speculative drafters and export a ready-to-run **`llama-swap.yaml`**.
