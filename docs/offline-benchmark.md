# Offline benchmark (Windows)

The Windows release archive includes a click-to-run offline benchmark in its root:

- `Run-Basalt-RTX40-Bench.bat`
- `Basalt-RTX40-offline-bench-v1.ps1`

Double-click the `.bat` file, choose a model from `models\` and a KV cache format, and the script runs the standard benchmark and writes three files into `benchmarks\`: the raw JSON, a GitHub Markdown table, and an X post draft.

## Standard workload

The defaults are fixed so different machines can be compared:

| Setting | Default |
|:---|:---|
| Prefill depths | `8192,16384,32768` |
| Decode fixtures | `conv,struct,prose` |
| Passes | `3` |
| Context | `262144` |
| Seed | `1` |

The first 8K prefill pass is reported as the cold pass and excluded from the warm average when passes are greater than 1. Everything else is averaged over all passes. Override any setting with the parameters below.

## Finding models and KV formats

- Models come from `models\*.basalt`; `M` lets you paste or drag in a model from another folder.
- The script asks `basalt-bench` for the selected model's accepted KV formats. It does not keep a hardcoded per-model list, so new formats and new models work automatically.
- `-ListModels` prints the local model list and exits.
- `-ListKv -ModelPath <file>` prints the model's accepted KV formats and exits.

## Parameters

| Parameter | Meaning |
|:---|:---|
| `-ModelPath` | Model file. Omit for the interactive model menu. |
| `-Kv` | KV format. Omit to choose from the detected list. |
| `-Prompts` | Comma-separated prefill depths. |
| `-Tasks` | Comma-separated decode fixtures. |
| `-Reps` | Number of full passes. |
| `-MaxContext` | Context window passed to the engine. |
| `-Seed` | Decode sampling seed. |
| `-Gpu` | GPU index, comma list, or `all`. |
| `-NoGpuPin` | Do not pass `--gpu` to `basalt-bench`. |
| `-EngineArgs` | Extra engine flags, quoted as one string. |
| `-OutDir` | Output folder, relative to the root unless absolute. |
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

# Standard run on one model and KV format
powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1 `
  -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8 -MaxContext 262144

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
- `<model>_<kv>_<context>_<timestamp>_x_post.txt` - plain-text summary for sharing.

If a run fails, the script stops and prints the engine or bench error output instead of writing a partial report.
