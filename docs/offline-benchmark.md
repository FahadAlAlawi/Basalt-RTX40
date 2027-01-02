# Offline benchmark (Windows)

The Windows release archive includes a click-to-run offline benchmark in its root:

- `Run-Basalt-RTX40-Bench.bat`
- `Basalt-RTX40-offline-bench-v1.ps1`
- `Basalt-RTX40-offline-bench-v1-lib.ps1` - the helper file the script dot-sources; keep it beside the script

Double-click the `.bat` file, pick a mode from the menu, choose a model from `models\` and a KV cache format, and the script runs the benchmark and writes four files into `benchmarks\`: the raw JSON, a GitHub Markdown table, an X post draft, and the full bench log.

## Modes (interactive menu)

| Menu entry | Workload |
|:---|:---|
| 1 Standard | prompts `8192,16384,32768`; tasks `conv,struct,prose`; 3 passes |
| 2 Quick check | prompt `8192`; task `conv`; 1 pass |
| 3 Decode only | tasks `conv,struct,prose`; 1 pass; no prompt test |
| 4 Prefill only | prompts `8192,16384,32768`; 1 pass; no reply test |
| 5 Custom | asks for prompts, tasks, passes, context, seed, concurrency, speculation window and extra engine flags |
| 6 Hardware | CPU / RAM / PCIe report of this machine (`basalt-bench --hardware`), no model needed |
| 7 Exit | |

`-Preset Standard|Quick|DecodeOnly|PrefillOnly|Custom` skips the menu. With `-NonInteractive` and no preset the runner uses `Standard`.

After every finished action (a benchmark run or the Hardware report) the runner asks `What next? [1] Run another test (back to the menu) [2] Exit`. The console stays open until you choose Exit, so one session can run several tests. The batch wrapper only waits for a key when the script stops with an error, so the error text can be read.

## Standard workload

The defaults are fixed so different machines can be compared:

| Setting | Default |
|:---|:---|
| Prefill depths | `8192,16384,32768` |
| Decode fixtures | `conv,struct,prose` |
| Passes | `3` |
| Context | `262144` |
| Seed | `1` |

The first 8K prefill pass is reported as the cold pass and excluded from the warm average when passes are greater than 1. Everything else is averaged over all passes. `-Prompts none` skips the prompt test and `-Tasks none` skips the reply tests. Override any setting with the parameters below.

## Live progress

While a run is going the console keeps one status line in place (spinner, the current step such as `Step 3/12: prose (pass 1/3)` or the load progress, and the elapsed time) and prints one line per finished step. The complete bench and engine output is saved to `<name>_bench.log` beside the results. `-VerboseLog` streams every raw log line to the console instead of the compact status line. When the output is redirected to a file or pipe, no redraw escape codes are written.

## Finding models and KV formats

- Models come from `models\*.basalt` plus any folder given with `-ModelsDir` (separate several folders with `;`). In the model menu, `M` lets you paste or drag in a model file from another folder and `F` scans another folder for `*.basalt` models.
- The script asks `basalt-bench` for the selected model's accepted KV formats. It does not keep a hardcoded per-model list, so new formats and new models work automatically.
- `-ListModels` prints the model list and exits.
- `-ListKv -ModelPath <file>` prints the model's accepted KV formats and exits.

## Parameters

| Parameter | Meaning |
|:---|:---|
| `-ModelPath` | Model file. Omit for the interactive model menu. |
| `-Kv` | KV format. Omit to choose from the detected list. |
| `-Prompts` | Comma-separated prefill depths, or `none`. |
| `-Tasks` | Comma-separated decode fixtures (`conv,struct,prose,grammar`), or `none`. |
| `-Reps` | Number of full passes. |
| `-MaxContext` | Context window passed to the engine. |
| `-Seed` | Decode sampling seed. |
| `-Gpu` | GPU index, comma list, or `all`. |
| `-NoGpuPin` | Do not pass `--gpu` to `basalt-bench`. |
| `-EngineArgs` | Extra engine flags, quoted as one string. |
| `-OutDir` | Output folder, relative to the root unless absolute. |
| `-Preset` | `Standard`, `Quick`, `DecodeOnly`, `PrefillOnly` or `Custom`. |
| `-Concurrency` | Concurrent requests per fixture (`basalt-bench --concurrency`). Default 1. |
| `-Spec` | Speculation window passed to the engine as `--spec N` (0 turns drafting off). Omitted keeps the engine default. |
| `-BenchArgs` | Extra `basalt-bench` options before the `--` engine separator, e.g. `-BenchArgs "--quality ref.safetensors --quality-role all"`. |
| `-ModelsDir` | Extra model folders to list, separated by `;`. |
| `-Hardware` | Print the machine's CPU / RAM / PCIe report and exit. |
| `-VerboseLog` | Stream every raw bench and engine log line (no live status line). |
| `-ShowReport` | Print the generated Markdown table and X post draft when the run finishes. |
| `-NoSave` | Never write the result files; only the console summary is shown. Without it an interactive run asks whether to save the files. |
| `-ShowCommand` | Print the exact command and exit without running it. |
| `-ListKv` | Show the model's accepted KV formats and exit. |
| `-ListModels` | Show the local models and exit. |
| `-NonInteractive` | Never prompt; fail if a required choice is missing. |
| `-NoClear` | Keep the console history. |

The batch wrapper also honours `BASALT_BENCH_NO_PAUSE=1` for scripted runs.

## Examples

```powershell
# Interactive
.\Run-Basalt-RTX40-Bench.bat

# Short smoke run on one model and KV format (no menu)
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -Preset Quick -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8

# Standard run on one model and KV format
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8 -MaxContext 262144

# Machine report without loading a model
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 -Hardware

# Custom workload, models from a second folder
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -Preset Custom -ModelPath E:\basalt-ada\models\MyModel.basalt -Kv nvfp4 `
  -Prompts 8192,16384 -Tasks conv,struct -Reps 2 -Spec 7 -Concurrency 1

# Machine-readable check without loading the model
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -ListKv -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt

# Optional engine flags
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8 `
  -EngineArgs "--resident-experts --ple-io direct --ram-reserve-mib 5120 --vram-reserve-mib 256 --pool-workers 23 --max-running 1"
```

## Output files

The timestamped names are based on the model, KV format, and context:

- `<model>_<kv>_<context>_<timestamp>.json` - raw `basalt-bench -o json` output.
- `<model>_<kv>_<context>_<timestamp>_github.md` - Markdown table with mean, standard deviation, passes, draft acceptance, draft length, and the cold 8K note.
- `<model>_<kv>_<context>_<timestamp>_x_post.txt` - plain-text summary for sharing, listing only the tests this run measured.
- `<model>_<kv>_<context>_<timestamp>_bench.log` - the full bench and engine log of the run.

The console shows a compact summary table (mean, SD, passes, draft acceptance, draft length). After the summary an interactive run asks whether to save the four files to `benchmarks\` (default yes); answering `n` leaves the folder untouched. `-NoSave` skips the question and never writes files, and `-NonInteractive` saves without asking. During the run the bench log goes to a temporary file and is only moved into the folder when the results are saved. `-ShowReport` prints the Markdown table and X post draft as well. If a run fails, the runner prints the last log lines and points to the log file instead of writing a partial report, then asks what next like a finished run.

## Sharing results

Benchmark results from this fork stay local. The runner works offline and writes only the four files under `benchmarks\`; the fork does not collect, publish or submit them anywhere.

- Do not open a pull request against the upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) community benchmark table with a run from Basalt-RTX40. Upstream requires a Blackwell run measured on a commit from its own `main` branch, so RTX 40 runs are rejected there.
- `basalt-bench --community` is upstream Basalt's preset for that table. In Basalt-RTX40 the flag is refused with an error and no row is written; use this runner or plain `basalt-bench` options instead.
- If you want to share a run, post the generated Markdown table in this repository's Issues; otherwise keep the files local.

## Linux

`Run-Basalt-RTX40-Bench.bat` and the PowerShell script are Windows-only; the Linux archives do not carry them. The benchmark program itself, `bin/basalt-bench`, is in every archive and takes the same options directly, for example:

```sh
bin/basalt-bench --model PACK.basalt -p 8192,16384,32768 -t conv,struct,prose \
  -r 3 --seed 1 -o json -- --kv int8 --max-context 262144
```

`bin/basalt-bench --help` lists every option; the [diagnostics](configuration/diagnostics.md) page describes them.
