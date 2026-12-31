<#
.SYNOPSIS
    Basalt-RTX40 Offline Benchmark Runner (Windows)

.DESCRIPTION
    Runs the standard Basalt benchmark against one local model and writes raw JSON,
    a GitHub-flavoured Markdown table, and an X post draft. The script lives in the
    root of the Basalt-RTX40 folder next to bin\, models\, and benchmarks\.

    Defaults are fixed so different people measure the same workload:
      8K / 16K / 32K prefill, conv / struct / prose decode, 3 passes, seed 1.
    The first 8K pass is reported separately as the cold pass and excluded from
    the warm average when Reps > 1. Override the defaults with parameters, or pick
    a mode in the interactive menu: Standard, Quick check, Decode only, Prefill
    only, Custom, or the Hardware report (no model needed).

    While a run is going the console keeps one live status line (current step,
    load progress, elapsed time) and prints one line per finished step. The full
    engine and bench log is saved beside the results as <name>_bench.log;
    -VerboseLog streams every raw log line instead of the compact status line.

    KV formats are discovered from the selected model by asking the engine for its
    accepted list; nothing is hardcoded per model.

.PARAMETER BenchRoot
    Basalt-RTX40 folder. Defaults to the folder containing this script.

.PARAMETER ModelPath
    Full path to a .basalt model. If omitted, interactive selection lists
    models\*.basalt plus any folder given with -ModelsDir.

.PARAMETER Kv
    KV cache format. If omitted, the script probes the model and selects the
    first accepted format (or lets you choose interactively).

.PARAMETER Prompts
    Comma-separated prefill depths; "none" skips the prompt test.
    Default: 8192,16384,32768.

.PARAMETER Tasks
    Comma-separated decode fixtures (conv, struct, prose, grammar); "none" skips
    the reply tests. Default: conv,struct,prose.

.PARAMETER Reps
    Full test passes. Default: 3.

.PARAMETER MaxContext
    Context window passed to the engine. Default: 262144.

.PARAMETER Seed
    Sampling seed sent to decode fixtures. Default: 1.

.PARAMETER Gpu
    GPU selector passed to basalt-bench: an index, comma list, or "all".
    Default: first detected GPU; omitted with -NoGpuPin.

.PARAMETER EngineArgs
    Optional extra engine flags after --. Example:
    -EngineArgs "--resident-experts --ple-io direct --ram-reserve-mib 5120"

.PARAMETER OutDir
    Output folder. Default: benchmarks\ in the Basalt-RTX40 root.

.PARAMETER Preset
    Workload preset: Standard, Quick, DecodeOnly, PrefillOnly or Custom.
    Omit it to get the interactive menu (Standard in -NonInteractive runs).

.PARAMETER Concurrency
    Requests run at the same time per fixture (basalt-bench --concurrency).
    Default 1 (one at a time).

.PARAMETER Spec
    Speculation window given to the engine as --spec N (0 turns drafting off).
    Leave it out to keep the engine's default.

.PARAMETER BenchArgs
    Extra basalt-bench options placed before the -- engine separator, for example
    -BenchArgs "--quality ref.safetensors --quality-role all".

.PARAMETER ModelsDir
    Extra folders to list models from, separated by ';'.

.PARAMETER Hardware
    Print this machine's CPU / RAM / PCIe report (basalt-bench --hardware) and exit.

.PARAMETER VerboseLog
    Show every raw bench and engine log line while running (no live status line).

.PARAMETER ShowReport
    Print the generated Markdown table and X post draft when the run finishes.

.PARAMETER NoSave
    Never write the result files (JSON, Markdown table, X post draft, bench log);
    the run only shows the console summary. Without it, an interactive run asks
    whether to save the files after the summary and nothing is written when the
    answer is no.

.PARAMETER ListModels
    List models found in every model folder and exit.

.PARAMETER ListKv
    Probe the chosen model's accepted KV formats and exit.

.PARAMETER ShowCommand
    Print the exact basalt-bench command and exit without running it.

.PARAMETER NonInteractive
    Never prompt. Missing required choices fail with a message.

.PARAMETER NoClear
    Keep the console history.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -Preset Quick -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8 -MaxContext 262144

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -ListKv -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -Hardware
#>

[CmdletBinding()]
param(
    [string]$BenchRoot = "",
    [string]$ModelPath = "",
    [string]$Kv = "",
    [string]$Prompts = "8192,16384,32768",
    [string]$Tasks = "conv,struct,prose",
    [int]$Reps = 3,
    [int]$MaxContext = 262144,
    [int]$Seed = 1,
    [string]$Gpu = "",
    [string]$EngineArgs = "",
    [string]$OutDir = "",
    [string]$Preset = "",
    [int]$Concurrency = 1,
    [int]$Spec = -1,
    [string]$BenchArgs = "",
    [string]$ModelsDir = "",
    [switch]$Hardware,
    [switch]$VerboseLog,
    [switch]$ShowReport,
    [switch]$NoSave,
    [switch]$NoGpuPin,
    [switch]$ListModels,
    [switch]$ListKv,
    [switch]$ShowCommand,
    [switch]$NonInteractive,
    [switch]$NoClear,
    [switch]$ForceTty
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

# --- live status line ---------------------------------------------------------
# On a console the runner keeps one line at the bottom and redraws it in place;
# the full log still goes to the log file. When the output is redirected (a pipe
# or a file) no redraw escape codes are written: only the finished-step lines.
$script:TtyOut = $true
try { $script:TtyOut = -not [Console]::IsOutputRedirected } catch { $script:TtyOut = $true }
if ($ForceTty) { $script:TtyOut = $true }
$script:TtyForced = [bool]$ForceTty
$script:StatusActive = $false
$script:StatusCols = 100


# --- helpers -------------------------------------------------------------------
# Status line, KV probe, list parsing and the menu prompts live in the library file
# beside this script (dot-sourced, so both stay under the 1000-line gate).
$libFile = Join-Path $PSScriptRoot "Basalt-RTX40-offline-bench-v1-lib.ps1"
if (-not (Test-Path -LiteralPath $libFile)) {
    Write-Host "[ERROR] Missing helper file: $libFile (keep it beside this script)." -ForegroundColor Red
    exit 1
}
. $libFile

# --- argument checks ------------------------------------------------------------
if ($Reps -lt 1) { Write-Fail "Reps must be at least 1."; exit 2 }
if ($MaxContext -lt 1) { Write-Fail "MaxContext must be at least 1."; exit 2 }
if ($Seed -lt 1) { Write-Fail "Seed must be at least 1."; exit 2 }
if ($Concurrency -lt 1) { Write-Fail "Concurrency must be at least 1."; exit 2 }

if (-not $NoClear -and -not $NonInteractive) { Clear-Host }
Write-Host "=========================================================" -ForegroundColor Cyan
Write-Host "   Basalt-RTX40 Offline Benchmark Runner (Windows)       " -ForegroundColor Cyan
Write-Host "=========================================================" -ForegroundColor Cyan

# --- 1. Root folder and executable ---
$RootDir = if (-not [string]::IsNullOrWhiteSpace($BenchRoot)) {
    if (Test-Path -LiteralPath $BenchRoot) { (Resolve-Path -LiteralPath $BenchRoot).Path }
    else { Write-Fail "BenchRoot not found: $BenchRoot"; exit 1 }
} elseif ($PSScriptRoot) {
    $PSScriptRoot
} else {
    (Get-Location).Path
}

$BenchExe = Resolve-BenchExe -RootDir $RootDir
if (-not $BenchExe) {
    if ($NonInteractive) {
        Write-Fail "basalt-bench.exe not found under $RootDir or in PATH."
        exit 1
    }
    $customExe = Read-Host "basalt-bench.exe not found under $RootDir or in PATH. Paste its full path"
    $customExe = $customExe.Trim('"').Trim("'").Trim()
    if ($customExe -and (Test-Path -LiteralPath $customExe)) {
        $BenchExe = (Resolve-Path -LiteralPath $customExe).Path
    } else {
        Write-Fail "Could not locate basalt-bench.exe."
        exit 1
    }
}

$OutDirPath = ""
$ModelsDirDefault = Join-Path $RootDir "models"
if (Test-Path -LiteralPath $ModelsDirDefault) { [void](Add-ModelFolder $ModelsDirDefault) }
if (-not [string]::IsNullOrWhiteSpace($ModelsDir)) {
    foreach ($d in ($ModelsDir -split ';')) {
        if (-not [string]::IsNullOrWhiteSpace($d)) { [void](Add-ModelFolder $d) }
    }
}

Write-Host "Root folder   : $RootDir" -ForegroundColor Green
Write-Host "Engine binary : $BenchExe" -ForegroundColor Green

# --- 2. List models fast path ---
if ($ListModels) {
    $all = @(Get-ModelFiles)
    if ($all.Count -eq 0) {
        Write-Host "No *.basalt models found in: $($script:ModelFolders -join '; ')" -ForegroundColor Yellow
    } else {
        Write-Host "Models found:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $all.Count; $i++) {
            $sizeGiB = [Math]::Round($all[$i].Length / 1GB, 1)
            Write-Host ("  [{0}] {1} ({2} GiB)  {3}" -f ($i + 1), $all[$i].Name, $sizeGiB, $all[$i].DirectoryName)
        }
    }
    exit 0
}

# --- 3. Hardware report ---
if ($Hardware) {
    Write-Host ""
    Write-Host "Measuring hardware (basalt-bench --hardware)..." -ForegroundColor Cyan
    & $BenchExe --hardware
    exit $LASTEXITCODE
}

# --- 4. Benchmark mode ---
# The menu loop: after every finished action (a benchmark run or the hardware
# report) the runner asks whether to go back to the menu for another test or to
# exit, so the window only closes when the user chooses Exit there.
$cliPrompts = $Prompts
$cliTasks = $Tasks
$cliReps = $Reps
$cliMaxContext = $MaxContext
$cliSeed = $Seed
$cliConcurrency = $Concurrency
$cliSpec = $Spec
$cliEngineArgs = $EngineArgs
$cliBenchArgs = $BenchArgs
$cliModelPath = $ModelPath
$cliKv = $Kv
$cliGpuSelection = $Gpu.Trim()

while ($true) {
    # every pass starts from the command-line values (choices of the last pass are not kept)
    $Prompts = $cliPrompts
    $Tasks = $cliTasks
    $Reps = $cliReps
    $MaxContext = $cliMaxContext
    $Seed = $cliSeed
    $Concurrency = $cliConcurrency
    $Spec = $cliSpec
    $EngineArgs = $cliEngineArgs
    $BenchArgs = $cliBenchArgs
    $ModelPath = $cliModelPath
    $Kv = $cliKv
    $gpuSelection = $cliGpuSelection

    $modeName = ""
    if (-not [string]::IsNullOrWhiteSpace($Preset)) {
        $modeName = Resolve-PresetName $Preset
    } elseif ($NonInteractive -or $ListKv) {
        $modeName = "Standard"
    } else {
        $modeChoice = Select-ModeInteractive
        if ($modeChoice -eq "Exit") { exit 0 }
        if ($modeChoice -eq "Hardware") {
            Write-Host ""
            Write-Host "Measuring hardware (basalt-bench --hardware)..." -ForegroundColor Cyan
            & $BenchExe --hardware
            $hwRc = $LASTEXITCODE
            if (Read-WhatNext) { $Preset = ""; continue }
            exit $hwRc
        }
        $modeName = $modeChoice
    }

    if ($modeName -ne "Custom") {
        $presetPrompts = "8192,16384,32768"
        $presetTasks = "conv,struct,prose"
        $presetReps = 3
        switch ($modeName) {
            "Quick"       { $presetPrompts = "8192"; $presetTasks = "conv"; $presetReps = 1 }
            "DecodeOnly"  { $presetPrompts = "none"; $presetTasks = "conv,struct,prose"; $presetReps = 1 }
            "PrefillOnly" { $presetPrompts = "8192,16384,32768"; $presetTasks = "none"; $presetReps = 1 }
            "Standard"    { $presetPrompts = "8192,16384,32768"; $presetTasks = "conv,struct,prose"; $presetReps = 3 }
        }
        if (-not $PSBoundParameters.ContainsKey("Prompts")) { $Prompts = $presetPrompts }
        if (-not $PSBoundParameters.ContainsKey("Tasks")) { $Tasks = $presetTasks }
        if (-not $PSBoundParameters.ContainsKey("Reps")) { $Reps = $presetReps }
    }

    # --- 5. GPU selection ---
    $gpuSelection = $Gpu.Trim()
    if (-not $ListKv -and -not $NoGpuPin -and [string]::IsNullOrWhiteSpace($gpuSelection)) {
        try {
            $gpuList = @()
            $smi = Get-Command "nvidia-smi.exe" -ErrorAction SilentlyContinue
            if ($smi) {
                $gpuList = @(& $smi.Source --query-gpu=index,name,memory.total --format=csv,noheader 2>$null | Where-Object { $_.Trim() })
            }
            if ($gpuList.Count -gt 0) {
                Write-Host ""
                Write-Host "Detected GPUs:" -ForegroundColor Yellow
                for ($i = 0; $i -lt $gpuList.Count; $i++) {
                    Write-Host ("  {0}" -f $gpuList[$i].Trim())
                }
                if ($NonInteractive) {
                    $gpuSelection = ($gpuList[0] -split ",")[0].Trim()
                } else {
                    $gpuChoice = Read-Host "Choose GPU index to test (default: first GPU, or A for all)"
                    if ($gpuChoice -match '^(a|all)$') {
                        $gpuSelection = "all"
                    } elseif ([string]::IsNullOrWhiteSpace($gpuChoice)) {
                        $gpuSelection = ($gpuList[0] -split ",")[0].Trim()
                    } else {
                        $gpuSelection = $gpuChoice.Trim()
                    }
                }
            }
        } catch { }
    }
    if (-not [string]::IsNullOrWhiteSpace($gpuSelection) -and $gpuSelection -notmatch '^(all|\d+(,\d+)*)$') {
        Write-Fail "Gpu must be an index, comma-separated list, or 'all': $gpuSelection"
        exit 2
    }
    if (-not [string]::IsNullOrWhiteSpace($gpuSelection)) {
        Write-Host "GPU selection : $gpuSelection" -ForegroundColor Green
    }
    Write-Host ""

    # --- 6. Select model ---
    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        $models = @(Get-ModelFiles)
        while ([string]::IsNullOrWhiteSpace($ModelPath)) {
            if ($models.Count -gt 0) {
                Write-Host "Found models:" -ForegroundColor Yellow
                for ($i = 0; $i -lt $models.Count; $i++) {
                    $sizeGiB = [Math]::Round($models[$i].Length / 1GB, 1)
                    Write-Host ("  [{0}] {1} ({2} GiB)" -f ($i + 1), $models[$i].Name, $sizeGiB)
                }
                Write-Host "  [M] Paste or drag-and-drop a model file from another folder"
                Write-Host "  [F] Scan another folder for *.basalt models"
                Write-Host ""
            } else {
                Write-Host "No *.basalt models found in: $($script:ModelFolders -join '; ')" -ForegroundColor Yellow
            }
            if ($NonInteractive) { break }
            $choice = Read-Host ("Select model [1-{0}], M or F" -f $models.Count)
            if ($null -eq $choice) { $choice = "" }
            $choice = $choice.Trim()
            if ($choice -match '^\d+$' -and [int]$choice -ge 1 -and [int]$choice -le $models.Count) {
                $ModelPath = $models[[int]$choice - 1].FullName
            } elseif ($choice -match '^m$') {
                $rawPath = Read-Host "Drag & drop or paste full path to model file"
                $ModelPath = $rawPath.Trim('"').Trim("'").Trim()
            } elseif ($choice -match '^f$') {
                $folder = Read-Host "Folder to scan for *.basalt models"
                if (Add-ModelFolder $folder) { $models = @(Get-ModelFiles) }
            }
        }
        if ([string]::IsNullOrWhiteSpace($ModelPath)) {
            Write-Fail "No model selected. Pass -ModelPath or place .basalt files in $ModelsDirDefault."
            exit 1
        }
    }

    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
        Write-Fail "Model file not found: $ModelPath"
        exit 1
    }

    $ModelPath = (Resolve-Path -LiteralPath $ModelPath).Path
    $modelName = [System.IO.Path]::GetFileNameWithoutExtension($ModelPath)
    Write-Host "Selected model: $modelName" -ForegroundColor Green
    Write-Host ""

    # --- 7. Dynamic KV cache discovery ---
    Write-Host "Checking KV cache formats supported by this model..." -ForegroundColor Cyan
    $kvProbe = Get-KvOptionsDynamically -ExePath $BenchExe -Model $ModelPath
    $kvCandidates = @($kvProbe.Options)

    if ($ListKv) {
        if ($kvCandidates.Count -gt 0) {
            Write-Host "Accepted KV formats for ${modelName}:" -ForegroundColor Yellow
            foreach ($c in $kvCandidates) { Write-Host "  $c" }
        } else {
            Write-Fail "Could not detect KV formats for ${modelName}. Engine output:"
            Write-Host $kvProbe.Text
            exit 1
        }
        exit 0
    }

    if ([string]::IsNullOrWhiteSpace($Kv)) {
        if ($kvCandidates.Count -gt 0) {
            if ($NonInteractive) {
                $Kv = $kvCandidates[0]
                Write-Host "Using default KV format: $Kv" -ForegroundColor Green
            } else {
                Write-Host ("Compatible KV formats ({0}):" -f $modelName) -ForegroundColor Yellow
                for ($i = 0; $i -lt $kvCandidates.Count; $i++) {
                    Write-Host ("  [{0}] {1}" -f ($i + 1), $kvCandidates[$i])
                }
                Write-Host ""
                $kvChoice = Read-Host "Select KV format [1-$($kvCandidates.Count)] (default: 1)"
                if ([string]::IsNullOrWhiteSpace($kvChoice)) {
                    $Kv = $kvCandidates[0]
                } elseif ($kvChoice -match '^\d+$' -and [int]$kvChoice -ge 1 -and [int]$kvChoice -le $kvCandidates.Count) {
                    $Kv = $kvCandidates[[int]$kvChoice - 1]
                } else {
                    $Kv = $kvChoice.Trim()
                }
            }
        } else {
            if ($NonInteractive) {
                Write-Fail "Could not detect KV formats for ${modelName}. Pass -Kv."
                Write-Host $kvProbe.Text
                exit 1
            }
            $Kv = (Read-Host "Could not auto-detect KV formats. Enter KV format name").Trim()
        }
    } else {
        $Kv = $Kv.Trim()
    }

    if ($kvCandidates.Count -gt 0 -and ($kvCandidates -notcontains $Kv.ToLowerInvariant())) {
        Write-Fail ("KV format '{0}' is not accepted by {1}. Accepted: {2}" -f $Kv, $modelName, ($kvCandidates -join ", "))
        exit 2
    }
    if ([string]::IsNullOrWhiteSpace($Kv)) {
        Write-Fail "KV format is empty."
        exit 2
    }

    # --- 8. Custom run settings (interactive Custom mode only) ---
    if ($modeName -eq "Custom" -and -not $NonInteractive) {
        Write-Host ""
        Write-Host "Custom run settings (press Enter to keep the value in brackets):" -ForegroundColor Yellow
        $Prompts = Read-Answer "  Prompt depths in tokens, comma list, or 'none'" "$Prompts"
        $Tasks = Read-Answer "  Reply tasks: conv,struct,prose,grammar, or 'none'" "$Tasks"
        $Reps = [int](Read-Answer "  Passes" "$Reps")
        $MaxContext = [int](Read-Answer "  Context window" "$MaxContext")
        $Seed = [int](Read-Answer "  Sampling seed" "$Seed")
        $Concurrency = [int](Read-Answer "  Concurrent requests (1 = serial)" "$Concurrency")
        $specDefault = ""
        if ($Spec -ge 0) { $specDefault = "$Spec" }
        $specText = Read-Answer "  Speculation window (0 = drafting off, empty = engine default)" $specDefault
        if ([string]::IsNullOrWhiteSpace($specText)) { $Spec = -1 } else { $Spec = [int]$specText }
        $EngineArgs = Read-Answer "  Extra engine flags" "$EngineArgs"
    }

    # --- 9. Normalize and validate the workload ---
    if ($Reps -lt 1) { Write-Fail "Reps must be at least 1."; exit 2 }
    if ($MaxContext -lt 1) { Write-Fail "MaxContext must be at least 1."; exit 2 }
    if ($Seed -lt 1) { Write-Fail "Seed must be at least 1."; exit 2 }
    if ($Concurrency -lt 1) { Write-Fail "Concurrency must be at least 1."; exit 2 }
    if ($Spec -lt -1) { Write-Fail "Spec must be 0 or more (leave it out for the engine default)."; exit 2 }

    $promptList = @(Resolve-PromptList -Text $Prompts)
    $taskList = @(Resolve-TaskList -Text $Tasks)
    if ($promptList.Count -eq 0 -and $taskList.Count -eq 0) {
        Write-Fail "Nothing to run: give at least one prompt depth or one task."
        exit 2
    }
    foreach ($d in $promptList) {
        if ([long]$d -gt $MaxContext) {
            Write-Fail "Prompt depth $d is larger than the context window $MaxContext."
            exit 2
        }
    }

    # --- 10. Build the basalt-bench command ---
    $benchCmdArgs = @("--model", $ModelPath)
    if ($promptList.Count -gt 0) { $benchCmdArgs += @("-p", ($promptList -join ",")) }
    if ($taskList.Count -gt 0) { $benchCmdArgs += @("-t", ($taskList -join ",")) }
    $benchCmdArgs += @("-r", "$Reps", "--seed", "$Seed", "-o", "json")
    if ($Concurrency -gt 1) { $benchCmdArgs += @("--concurrency", "$Concurrency") }
    if ($Spec -ge 0) { $benchCmdArgs += @("--spec", "$Spec") }
    if (-not $NoGpuPin -and -not [string]::IsNullOrWhiteSpace($gpuSelection)) {
        $benchCmdArgs += @("--gpu", $gpuSelection)
    }
    $benchExtra = @(Split-EngineArgs -Text $BenchArgs)
    if ($benchExtra.Count -gt 0) { $benchCmdArgs += $benchExtra }
    $engineParts = @("--kv", $Kv, "--max-context", "$MaxContext")
    $extraArgs = @(Split-EngineArgs -Text $EngineArgs)
    if ($extraArgs.Count -gt 0) { $engineParts += $extraArgs }
    $benchCmdArgs += @("--") + $engineParts

    $promptText = if ($promptList.Count -gt 0) { $promptList -join ", " } else { "none" }
    $taskText = if ($taskList.Count -gt 0) { $taskList -join ", " } else { "none" }

    Write-Host "Run settings:" -ForegroundColor Yellow
    Write-Host "  Mode        : $modeName"
    Write-Host "  KV format   : $Kv"
    Write-Host "  Context     : $MaxContext"
    Write-Host "  Prompts     : $promptText tokens"
    Write-Host "  Tasks       : $taskText"
    Write-Host "  Passes      : $Reps"
    Write-Host "  Seed        : $Seed"
    if ($Concurrency -gt 1) { Write-Host "  Concurrency : $Concurrency" }
    if ($Spec -ge 0) { Write-Host "  Spec window : $Spec" }
    if (-not [string]::IsNullOrWhiteSpace($EngineArgs)) { Write-Host "  Engine flags: $EngineArgs" }
    if (-not [string]::IsNullOrWhiteSpace($BenchArgs)) { Write-Host "  Bench flags : $BenchArgs" }

    if ($ShowCommand) {
        Write-Host ""
        Write-Host ("Command: `"$BenchExe`" " + (ConvertTo-ArgString -ArgList $benchCmdArgs))
        exit 0
    }

    $DefaultOutDir = Join-Path $RootDir "benchmarks"
    $OutDirPath = if ([string]::IsNullOrWhiteSpace($OutDir)) {
        $DefaultOutDir
    } elseif ([System.IO.Path]::IsPathRooted($OutDir)) {
        $OutDir
    } else {
        Join-Path $RootDir $OutDir
    }

    $timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $safeModel = ConvertTo-SafeFileName $modelName
    $safeKv = ConvertTo-SafeFileName $Kv
    $baseName = "${safeModel}_${safeKv}_${MaxContext}_${timestamp}"
    $jsonFile = Join-Path $OutDirPath "${baseName}.json"
    $mdFile = Join-Path $OutDirPath "${baseName}_github.md"
    $xFile = Join-Path $OutDirPath "${baseName}_x_post.txt"
    $logFile = Join-Path $OutDirPath "${baseName}_bench.log"
    $logTempFile = Join-Path ([System.IO.Path]::GetTempPath()) "${baseName}_bench.log"

    # --- 11. Run with the live status line ---
    $planLabels = New-Object System.Collections.Generic.List[string]
    for ($r = 1; $r -le $Reps; $r++) {
        foreach ($t in $taskList) {
            if ($Reps -gt 1) { $planLabels.Add(("{0}  (pass {1}/{2})" -f $t, $r, $Reps)) } else { $planLabels.Add($t) }
        }
        foreach ($d in $promptList) {
            if ($Reps -gt 1) { $planLabels.Add(("prefill {0}  (pass {1}/{2})" -f $d, $r, $Reps)) } else { $planLabels.Add(("prefill {0}" -f $d)) }
        }
    }
    $script:BenchTotal = $planLabels.Count
    $script:BenchStep = 0
    $script:BenchReady = $false
    $script:BenchLoad = ""
    $script:BenchRaw = [bool]$VerboseLog
    $script:BenchReps = $Reps

    Write-Host ""
    Write-Host "Running benchmark..." -ForegroundColor Cyan

    $runStart = Get-Date
    $exitCode = 1
    $argString = ConvertTo-ArgString -ArgList $benchCmdArgs
    $jsonText = ""
    $logText = ""
    $proc = $null
    $logWriter = $null
    $runError = ""
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $BenchExe
        $psi.Arguments = $argString
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.WorkingDirectory = $RootDir
        $proc = New-Object System.Diagnostics.Process
        $proc.StartInfo = $psi
        [void]$proc.Start()
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errStream = $proc.StandardError
        $logWriter = New-Object System.IO.StreamWriter($logTempFile, $false, (New-Object System.Text.UTF8Encoding($false)))
        $logWriter.AutoFlush = $true

        $spins = @('|', '/', '-', '\')
        $spinIdx = 0
        $readTask = $errStream.ReadLineAsync()
        $finished = $false
        while (-not $finished) {
            $gotLine = $false
            try { $gotLine = $readTask.Wait(150) } catch { $gotLine = $true }
            if ($gotLine) {
                $line = $null
                try { $line = $readTask.Result } catch { $line = $null }
                if ($null -eq $line) {
                    $finished = $true
                } else {
                    $logWriter.WriteLine($line)
                    Update-BenchState -Line $line
                    $readTask = $errStream.ReadLineAsync()
                }
            }
            $spinIdx++
            if ($script:TtyOut -and -not $VerboseLog) {
                $elapsed = ((Get-Date) - $runStart).TotalSeconds
                $tstr = "{0:d2}:{1:d2}" -f [int]($elapsed / 60), [int]($elapsed % 60)
                $st = "Running"
                if (-not $script:BenchReady) {
                    $st = "Loading model"
                    if ($script:BenchLoad) { $st = "$st  $($script:BenchLoad)" }
                } elseif ($script:BenchTotal -gt 0 -and $script:BenchStep -lt $script:BenchTotal) {
                    $st = "Step {0}/{1}: {2}" -f ($script:BenchStep + 1), $script:BenchTotal, $planLabels[$script:BenchStep]
                } elseif ($script:BenchTotal -gt 0) {
                    $st = "Finishing"
                }
                Show-StatusLine ("  {0}  {1}   elapsed {2}" -f $spins[$spinIdx % 4], $st, $tstr)
            }
        }
        $proc.WaitForExit()
        $exitCode = $proc.ExitCode
        try { $jsonText = $outTask.Result } catch { $jsonText = "" }
    } catch {
        $runError = $_.Exception.Message
    } finally {
        Clear-StatusLine
        if ($logWriter) { try { $logWriter.Close() } catch { } }
        if ($proc) { try { $proc.Dispose() } catch { } }
    }

    $logText = Read-TextFile $logTempFile
    $runSeconds = [int]((Get-Date) - $runStart).TotalSeconds

    if (-not [string]::IsNullOrEmpty($runError)) {
        Write-Fail "Could not run basalt-bench: $runError"
        if (Read-WhatNext) { $Preset = ""; continue }
        exit 1
    }

    if ($exitCode -ne 0) {
        Write-Fail ("Benchmark failed (exit {0}) after {1:d2}:{2:d2}." -f $exitCode, [int]($runSeconds / 60), ($runSeconds % 60))
        if (-not [string]::IsNullOrWhiteSpace($logText)) {
            $logLines = @($logText -split "`r?`n" | Where-Object { $_.Trim() })
            $tail = @($logLines | Select-Object -Last 25)
            if ($tail.Count -gt 0) {
                Write-Host "--- last log lines ($logTempFile) ---" -ForegroundColor Yellow
                foreach ($l in $tail) { Write-Host $l }
            }
        }
        if (Read-WhatNext) { $Preset = ""; continue }
        exit $exitCode
    }

    if ([string]::IsNullOrWhiteSpace($jsonText) -or $jsonText.Length -lt 50) {
        Write-Fail "Benchmark produced empty or invalid output. Log: $logTempFile"
        if (Read-WhatNext) { $Preset = ""; continue }
        exit 1
    }

    # --- 12. Parse JSON and export reports ---
    try {
        $data = $jsonText | ConvertFrom-Json
    } catch {
        Write-Fail "Could not parse benchmark JSON: $($_.Exception.Message)"
        exit 1
    }
    if ($null -eq $data.results -or @($data.results).Count -eq 0) {
        Write-Fail "Benchmark JSON has no results."
        exit 1
    }

    $engineVer = if ($data.engine_version) { $data.engine_version } else { "Basalt" }
    $commit    = if ($data.commit) { $data.commit } else { "unknown" }
    $cudaVer   = if ($data.cuda_toolkit) { $data.cuda_toolkit } else { "unknown" }
    $driverVer = if ($data.driver) { $data.driver } else { "unknown" }
    $pwrLimit  = if ($data.power_limit) { $data.power_limit } else { "unknown" }
    $gpuName   = if ($data.gpus -and @($data.gpus).Count -gt 0) { $data.gpus[0].name } else { "GPU" }

    $stats = @{}
    foreach ($group in ($data.results | Group-Object test)) {
        $tName = $group.Name
        $rows = @($group.Group)
        if ($tName -eq "pp8192" -and $Reps -gt 1) {
            $rows = @($rows | Where-Object { [int]$_.repetition -ge 2 })
        }
        if ($rows.Count -eq 0) { continue }

        $vals = @($rows | ForEach-Object {
            if ($null -ne $_.engine_tok_s) { [double]$_.engine_tok_s } else { [double]$_.tok_s }
        })
        $avg = ($vals | Measure-Object -Average).Average
        $sumSq = 0.0
        foreach ($v in $vals) { $sumSq += [Math]::Pow($v - $avg, 2) }
        $popSd = [Math]::Sqrt($sumSq / $vals.Count)

        $accVals = @($rows | Where-Object { $null -ne $_.acceptance_pct } | ForEach-Object { [double]$_.acceptance_pct })
        $acc = if ($accVals.Count -gt 0) { ($accVals | Measure-Object -Average).Average } else { $null }

        $dlVals = @($rows | Where-Object { $null -ne $_.mean_draft_len } | ForEach-Object { [double]$_.mean_draft_len })
        $dl = if ($dlVals.Count -gt 0) { ($dlVals | Measure-Object -Average).Average } else { $null }

        $coldVal = $null
        if ($tName -eq "pp8192" -and $Reps -gt 1) {
            $coldRow = @($group.Group | Where-Object { [int]$_.repetition -eq 1 }) | Select-Object -First 1
            if ($coldRow) {
                $coldVal = if ($null -ne $coldRow.engine_tok_s) { [double]$coldRow.engine_tok_s } else { [double]$coldRow.tok_s }
            }
        }

        $stats[$tName] = [PSCustomObject]@{
            Test     = $tName
            Label    = Get-FriendlyTestLabel -RawTest $tName
            N        = $vals.Count
            Mean     = [Math]::Round($avg, 1)
            SD       = [Math]::Round($popSd, 1)
            Accept   = if ($null -ne $acc) { [Math]::Round($acc, 1) } else { "-" }
            DraftLen = if ($null -ne $dl) { [Math]::Round($dl, 2) } else { "-" }
            ColdRun1 = if ($null -ne $coldVal) { [Math]::Round($coldVal, 1) } else { $null }
        }
    }

    $testOrder = @()
    foreach ($known in @("pp8192", "pp16384", "pp32768")) {
        if ($stats.ContainsKey($known)) { $testOrder += $known }
    }
    $allTests = @($stats.Keys)
    $extraPp = @($allTests | Where-Object { $_ -match '^pp\d+$' -and $testOrder -notcontains $_ } | Sort-Object { [int]($_ -replace '^pp', '') })
    $testOrder += $extraPp
    foreach ($known in @("tg conv", "tg struct", "tg prose", "tg grammar")) {
        if ($stats.ContainsKey($known)) { $testOrder += $known }
    }
    $extraOther = @($allTests | Where-Object { $testOrder -notcontains $_ } | Sort-Object)
    $testOrder += $extraOther

    $passWord = if ($Reps -eq 1) { "pass" } else { "passes" }
    $mdLines = @(
        "### $modelName ($Kv KV) - $engineVer",
        "",
        "Measured on **$gpuName** ($pwrLimit), ``$MaxContext`` context, $Reps $passWord.",
        "Build: ``$commit`` | CUDA ``$cudaVer`` | Driver ``$driverVer``",
        "",
        "| Metric | Mean (tok/s) | +/- SD | Passes | Draft Accept % | Draft Len | Notes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |"
    )

    foreach ($t in $testOrder) {
        $s = $stats[$t]
        $note = if ($null -ne $s.ColdRun1) {
            "Warm passes 2-$Reps (cold pass 1: $($s.ColdRun1))"
        } elseif ($Reps -eq 1) {
            "Single pass"
        } else {
            "All $Reps passes"
        }
        $mdLines += "| $($s.Label) | $($s.Mean) | $($s.SD) | $($s.N) | $($s.Accept) | $($s.DraftLen) | $note |"
    }
    $mdText = ($mdLines -join "`r`n") + "`r`n"

    # the X post lists only the tests this run measured
    $xLines = New-Object System.Collections.Generic.List[string]
    $xLines.Add("Local benchmark on $gpuName ($pwrLimit): $modelName ($Kv KV, $MaxContext ctx)")
    $xLines.Add("Engine: $engineVer ($commit) | CUDA $cudaVer")
    $ppTests = @($testOrder | Where-Object { $_ -match '^pp\d+$' })
    if ($ppTests.Count -gt 0) {
        $xLines.Add("")
        $xLines.Add("Reading speed (warm):")
        foreach ($t in $ppTests) {
            $depth = [int]($t -replace '^pp', '')
            $ppName = "pp$depth"
            if ($depth -ge 1024 -and ($depth % 1024) -eq 0) { $ppName = "{0}K prompt" -f ($depth / 1024) }
            $xLines.Add("- ${ppName}: $($stats[$t].Mean) tok/s")
        }
    }
    $decodeTests = @($testOrder | Where-Object { $_ -like 'tg *' })
    if ($decodeTests.Count -gt 0) {
        $xLines.Add("")
        $xLines.Add("Writing speed:")
        foreach ($t in $decodeTests) {
            switch ($t) {
                "tg conv"    { $decodeName = "Chat" }
                "tg struct"  { $decodeName = "Structured/JSON" }
                "tg prose"   { $decodeName = "Long-form prose" }
                "tg grammar" { $decodeName = "Grammar-constrained" }
                default      { $decodeName = $t }
            }
            $xLines.Add("- ${decodeName}: $($stats[$t].Mean) tok/s")
        }
    }
    $xLines.Add("")
    $xText = ($xLines -join "`r`n") + "`r`n"

    # --- 13. Compact result summary ---
    Write-Host ""
    Write-Host "=========================================================" -ForegroundColor Green
    Write-Host (" Benchmark complete in {0:d2}:{1:d2}  ({2} {3})" -f [int]($runSeconds / 60), ($runSeconds % 60), $Reps, $passWord) -ForegroundColor Green
    Write-Host "=========================================================" -ForegroundColor Green
    Write-Host " Model  : $modelName  ($Kv KV, $MaxContext context)"
    Write-Host " Engine : $engineVer ($commit)  |  CUDA $cudaVer  |  Driver $driverVer"
    Write-Host " GPU    : $gpuName ($pwrLimit)"
    Write-Host ""
    Write-Host (" {0,-40} {1,10} {2,8} {3,6} {4,8} {5,8}" -f "Metric", "tok/s", "+/- SD", "Passes", "Accept%", "DraftLen")
    Write-Host (" {0,-40} {1,10} {2,8} {3,6} {4,8} {5,8}" -f ("-" * 40), ("-" * 10), ("-" * 8), ("-" * 6), ("-" * 8), ("-" * 8))
    foreach ($t in $testOrder) {
        $s = $stats[$t]
        Write-Host (" {0,-40} {1,10} {2,8} {3,6} {4,8} {5,8}" -f $s.Label, $s.Mean, $s.SD, $s.N, $s.Accept, $s.DraftLen)
    }
    foreach ($t in $testOrder) {
        $s = $stats[$t]
        if ($null -ne $s.ColdRun1) {
            Write-Host (" note: the first pp8192 pass was the cold pass ($($s.ColdRun1) tok/s) and is not in the mean.") -ForegroundColor DarkGray
        }
    }
    $saveFiles = $true
    if ($NoSave) {
        $saveFiles = $false
    } elseif (-not $NonInteractive) {
        $saveAnswer = Read-Answer ("Save the result files to $OutDirPath ? (Y/n)") "y"
        if ($saveAnswer -match '^(n|no)$') { $saveFiles = $false }
    }

    if ($saveFiles) {
        New-Item -ItemType Directory -Path $OutDirPath -Force | Out-Null
        Write-Utf8NoBom -Path $jsonFile -Text $jsonText
        Write-Utf8NoBom -Path $mdFile -Text $mdText
        Write-Utf8NoBom -Path $xFile -Text $xText
        if (Test-Path -LiteralPath $logTempFile) {
            try {
                Copy-Item -LiteralPath $logTempFile -Destination $logFile -Force
                Remove-Item -LiteralPath $logTempFile -Force -ErrorAction SilentlyContinue
            } catch { }
        }
        Write-Host ""
        Write-Host "Files saved in ${OutDirPath}:" -ForegroundColor Yellow
        Write-Host "  JSON    : $jsonFile"
        Write-Host "  Table   : $mdFile"
        Write-Host "  X post  : $xFile"
        Write-Host "  Log     : $logFile"
        Write-Host ""
    } else {
        Remove-Item -LiteralPath $logTempFile -Force -ErrorAction SilentlyContinue
        Write-Host ""
        Write-Host "Results not saved (nothing written to $OutDirPath)." -ForegroundColor DarkGray
        Write-Host ""
    }

    if ($ShowReport) {
        Write-Host "--- GitHub Markdown ---" -ForegroundColor Cyan
        Write-Host $mdText
        Write-Host "--- X Post Draft ---" -ForegroundColor Cyan
        Write-Host $xText
    }
    if (Read-WhatNext) {
        $Preset = ""
        continue
    }
    exit 0

}