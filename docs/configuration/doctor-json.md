# `basalt doctor --json`

`basalt doctor --json` runs the same checks as `basalt doctor`, with the same verdicts, and writes one JSON object to standard output instead of lines to
standard error. A script or tool can read the machine and the checks from it. The exit code is the same as without `--json`: 0
when no check failed, 1 when one did. Nothing else is written to standard output.

```sh
bin/basalt doctor --json [--config FILE | MODEL.basalt] [--models-dir DIR] [--python PY] [server args...]
```

`--models-dir DIR` names the folder the models are (or will be) kept in, so the free disk space can be reported before a model
exists. With a model file in the settings, its own folder is the one reported; `--models-dir` takes its place when both are given.

## The object

- `schema` is the version of this format. `ok` is true when no check has the status `fail`.
- A value the machine does not give is `null`: `vram_mib` of a card the driver library does not describe, `driver` and
  `gpus` when the checks skip the machine (`--mock-engine`), `disk` when no folder is known.
- `gpus` lists the cards the process sees (`CUDA_VISIBLE_DEVICES` applies); `index` is the `nvidia-smi` number and `arch` the
  compute capability.
- `ram.available_mib` is the RAM the process can get, capped by a container's limit on Linux.
- `checks` has one entry per check, in order. `status` is `ok`, `warn` or `fail`, and `message` is the line `basalt doctor`
  prints (a `warn` as a `warning:` line), with its fix when the status is `fail`.

## Checks

Only `fail` stops `basalt serve`. A check that cannot run because an earlier one failed (the settings, when Python is not set up)
is left out.
