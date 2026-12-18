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
    the warm average when Reps > 1. Override the defaults with parameters.

    KV formats are discovered from the selected model by asking the engine for its
    accepted list; nothing is hardcoded per model.

.PARAMETER BenchRoot
    Basalt-RTX40 folder. Defaults to the folder containing this script.

.PARAMETER ModelPath
    Full path to a .basalt model. If omitted, interactive selection lists
    models\*.basalt.

.PARAMETER Kv
    KV cache format. If omitted, the script probes the model and selects the
    first accepted format (or lets you choose interactively).

.PARAMETER Prompts
    Comma-separated prefill depths. Default: 8192,16384,32768.

.PARAMETER Tasks
    Comma-separated decode fixtures. Default: conv,struct,prose.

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

.PARAMETER ListModels
    List models found under models\ and exit.

.PARAMETER ListKv
    Probe the chosen model's accepted KV formats and exit.

.PARAMETER ShowCommand
    Print the exact basalt-bench command and exit without running it.

.PARAMETER NonInteractive
    Never prompt. Missing required choices fail with a message.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\Basalt-RTX40-offline-bench-v1.ps1

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt -Kv int8 -MaxContext 262144

.EXAMPLE
    .\Basalt-RTX40-offline-bench-v1.ps1 -ListKv -ModelPath .\models\Qwen4-35B-A3B-NVFP4.basalt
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
    [switch]$NoGpuPin,
    [switch]$ListModels,
    [switch]$ListKv,
    [switch]$ShowCommand,
    [switch]$NonInteractive,
    [switch]$NoClear
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Fail {
    param([string]$Message)
    Write-Host ""
    Write-Host "[ERROR] $Message" -ForegroundColor Red
}

function Read-TextFile {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return "" }
    try { return (Get-Content -LiteralPath $Path -Raw -ErrorAction Stop) }
    catch { return "" }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Text)
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $enc)
}

function Resolve-BenchExe {
    param([string]$RootDir)

    $candidates = @(
        (Join-Path $RootDir "bin\basalt-bench.exe"),
        (Join-Path $RootDir "basalt-bench.exe")
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            return (Resolve-Path -LiteralPath $c).Path
        }
    }
    $cmd = Get-Command "basalt-bench.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Split-EngineArgs {
    param([string]$Text)
    $out = New-Object System.Collections.Generic.List[string]
    if ([string]::IsNullOrWhiteSpace($Text)) { return @() }
    foreach ($m in [regex]::Matches($Text, '"([^"]*)"|(\S+)')) {
        if ($m.Groups[1].Success) {
            $out.Add($m.Groups[1].Value)
        } elseif ($m.Groups[2].Success) {
            $out.Add($m.Groups[2].Value)
        }
    }
    return @($out)
}

function Add-UniqueToken {
    param(
        [System.Collections.Generic.List[string]]$List,
        [string]$Value
    )
    if ([string]::IsNullOrWhiteSpace($Value)) { return }
    $clean = $Value.Trim().Trim(",.;:()[]{}""'").ToLowerInvariant()
    if ($clean -and -not $List.Contains($clean)) {
        $List.Add($clean)
    }
}

function Parse-AcceptedKvList {
    param([string]$Text)
    $found = New-Object System.Collections.Generic.List[string]
    if ([string]::IsNullOrWhiteSpace($Text)) { return @() }

    # Example: "accepted: fp16 (default: FP8 window), int8, k8v4"
    # Strip parenthetical notes first so commas inside them cannot split a format.
    $matches = [regex]::Matches($Text, "(?im)\baccepted\s*:\s*([^\r\n]+)")
    foreach ($m in $matches) {
        $line = [regex]::Replace($m.Groups[1].Value, "\([^)]*\)", "")
        foreach ($part in ($line -split ",")) {
            $token = ([regex]::Match($part, "[A-Za-z0-9_.-]+")).Value
            if ($token -and $token -notmatch "^(default|experimental|or|and|accepted)$") {
                Add-UniqueToken -List $found -Value $token
            }
        }
    }
    return @($found)
}

function Get-KvOptionsDynamically {
    param(
        [string]$ExePath,
        [string]$Model
    )

    $sentinel = "__basalt_kv_probe__"
    $tmpOut = [System.IO.Path]::GetTempFileName()
    $tmpErr = [System.IO.Path]::GetTempFileName()
    $combined = ""
    try {
        # An invalid --kv value is rejected while flags are checked, before weights load.
        $probeArgs = @(
            "--model", $Model,
            "-p", "64", "-t", "conv", "-r", "1", "-o", "json",
            "--", "--kv", $sentinel, "--max-context", "4096"
        )
        $ErrorActionPreference = "Continue"
        & $ExePath @probeArgs > $tmpOut 2> $tmpErr | Out-Null
        $combined = (Read-TextFile $tmpErr) + "`n" + (Read-TextFile $tmpOut)

        # The bench also prints the engine log path; its error line repeats the accepted list.
        $seenLogs = @{}
        foreach ($lm in [regex]::Matches($combined, "(?im)(?:engine\s+log|log)\s*:\s*([^\r\n]+)")) {
            $lp = ($lm.Groups[1].Value -split "\)")[0].Trim().Trim('"').Trim("'")
            if ($lp -and -not $seenLogs.ContainsKey($lp) -and (Test-Path -LiteralPath $lp)) {
                $seenLogs[$lp] = $true
                $combined += "`n" + (Read-TextFile $lp)
            }
        }
    } catch {
        $combined += "`n" + $_.Exception.Message
    } finally {
        Remove-Item -LiteralPath $tmpOut, $tmpErr -Force -ErrorAction SilentlyContinue
    }

    $accepted = @(Parse-AcceptedKvList -Text $combined)
    return [PSCustomObject]@{
        Options = $accepted
        Text    = $combined
    }
}

function Get-FriendlyTestLabel {
    param([string]$RawTest)
    if ($RawTest -match '^pp(\d+)$') {
        $n = [int] $Matches[1]
        if ($n -ge 1024 -and ($n % 1024) -eq 0) {
            return ("Prompt processing {0}K (pp{1})" -f ($n / 1024), $n)
        }
        return ("Prompt processing {0} tokens ({1})" -f $n, $RawTest)
    }
    switch ($RawTest) {
        "tg conv"    { return "Chat reply speed (tg conv)" }
        "tg struct"  { return "Structured/JSON speed (tg struct)" }
        "tg prose"   { return "Long-form writing speed (tg prose)" }
        "tg grammar" { return "Grammar-constrained speed (tg grammar)" }
        default      { return $RawTest }
    }
}

function ConvertTo-SafeFileName {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value)) { return "model" }
    return ([regex]::Replace($Value, '[\\/:*?"<>|]+', '_')).Trim()
}

if ($Reps -lt 1) { Write-Fail "Reps must be at least 1."; exit 2 }
if ($MaxContext -lt 1) { Write-Fail "MaxContext must be at least 1."; exit 2 }
if ($Seed -lt 1) { Write-Fail "Seed must be at least 1."; exit 2 }
if ([string]::IsNullOrWhiteSpace($Prompts)) { Write-Fail "Prompts must not be empty."; exit 2 }
if ([string]::IsNullOrWhiteSpace($Tasks)) { Write-Fail "Tasks must not be empty."; exit 2 }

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

$ModelsDir = Join-Path $RootDir "models"
$DefaultOutDir = Join-Path $RootDir "benchmarks"
$OutDirPath = if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $DefaultOutDir
} elseif ([System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir
} else {
    Join-Path $RootDir $OutDir
}

Write-Host "Root folder   : $RootDir" -ForegroundColor Green
Write-Host "Engine binary : $BenchExe" -ForegroundColor Green

# --- 2. List models fast path ---
if ($ListModels) {
    $all = @()
    if (Test-Path -LiteralPath $ModelsDir) {
        $all = @(Get-ChildItem -LiteralPath $ModelsDir -Filter "*.basalt" -File -ErrorAction SilentlyContinue | Sort-Object Name)
    }
    if ($all.Count -eq 0) {
        Write-Host "No *.basalt models found in $ModelsDir" -ForegroundColor Yellow
    } else {
        Write-Host "Models in ${ModelsDir}:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $all.Count; $i++) {
            $sizeGiB = [Math]::Round($all[$i].Length / 1GB, 1)
            Write-Host ("  [{0}] {1} ({2} GiB)" -f ($i + 1), $all[$i].Name, $sizeGiB)
        }
    }
    exit 0
}

# --- 3. GPU selection ---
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

# --- 4. Select model ---
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $models = @()
    if (Test-Path -LiteralPath $ModelsDir) {
        $models = @(Get-ChildItem -LiteralPath $ModelsDir -Filter "*.basalt" -File -ErrorAction SilentlyContinue | Sort-Object Name)
    }

    if ($models.Count -gt 0) {
        Write-Host "Found models in ${ModelsDir}:" -ForegroundColor Yellow
        for ($i = 0; $i -lt $models.Count; $i++) {
            $sizeGiB = [Math]::Round($models[$i].Length / 1GB, 1)
            Write-Host ("  [{0}] {1} ({2} GiB)" -f ($i + 1), $models[$i].Name, $sizeGiB)
        }
        Write-Host "  [M] Paste or drag-and-drop a model file from another folder"
        Write-Host ""
        if (-not $NonInteractive) {
            $choice = Read-Host "Select model [1-$($models.Count)] or M"
            if ($choice -match '^\d+$' -and [int]$choice -ge 1 -and [int]$choice -le $models.Count) {
                $ModelPath = $models[[int]$choice - 1].FullName
            }
        }
    }

    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        if ($NonInteractive) {
            Write-Fail "No model selected. Pass -ModelPath or place .basalt files in $ModelsDir."
            exit 1
        }
        $rawPath = Read-Host "Drag & drop or paste full path to model file"
        $ModelPath = $rawPath.Trim('"').Trim("'").Trim()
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

# --- 5. Dynamic KV cache discovery ---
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

# --- 6. Standard benchmark settings ---
$extraArgs = @(Split-EngineArgs -Text $EngineArgs)
$benchArgs = @(
    "--model", $ModelPath,
    "-p", $Prompts,
    "-t", $Tasks,
    "-r", "$Reps",
    "--seed", "$Seed",
    "-o", "json"
)
if (-not $NoGpuPin -and -not [string]::IsNullOrWhiteSpace($gpuSelection)) {
    $benchArgs += @("--gpu", $gpuSelection)
}
$engineParts = @("--kv", $Kv, "--max-context", "$MaxContext")
if ($extraArgs.Count -gt 0) { $engineParts += $extraArgs }
$benchArgs += @("--") + $engineParts

Write-Host "Standard benchmark settings:" -ForegroundColor Yellow
Write-Host "  KV format   : $Kv"
Write-Host "  Context     : $MaxContext"
Write-Host "  Prompts     : $Prompts"
Write-Host "  Tasks       : $Tasks"
Write-Host "  Passes      : $Reps (first 8K pass reported separately as cold)"
Write-Host "  Seed        : $Seed"

if ($ShowCommand) {
    $quoted = @()
    foreach ($a in $benchArgs) {
        if ($a -match '\s') { $quoted += '"' + ($a -replace '"', '\"') + '"' } else { $quoted += $a }
    }
    Write-Host ""
    Write-Host ("Command: `"$BenchExe`" " + ($quoted -join " "))
    exit 0
}

New-Item -ItemType Directory -Path $OutDirPath -Force | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$safeModel = ConvertTo-SafeFileName $modelName
$safeKv = ConvertTo-SafeFileName $Kv
$baseName = "${safeModel}_${safeKv}_${MaxContext}_${timestamp}"
$jsonFile = Join-Path $OutDirPath "${baseName}.json"
$mdFile = Join-Path $OutDirPath "${baseName}_github.md"
$xFile = Join-Path $OutDirPath "${baseName}_x_post.txt"

Write-Host ""
Write-Host "Running benchmark..." -ForegroundColor Cyan

$tmpOut = [System.IO.Path]::GetTempFileName()
$tmpErr = [System.IO.Path]::GetTempFileName()
$exitCode = 1
$jsonText = ""
$errText = ""
try {
    & $BenchExe @benchArgs > $tmpOut 2> $tmpErr
    $exitCode = $LASTEXITCODE
    $jsonText = Read-TextFile $tmpOut
    $errText = Read-TextFile $tmpErr
} catch {
    $errText = $_.Exception.Message
} finally {
    Remove-Item -LiteralPath $tmpOut, $tmpErr -Force -ErrorAction SilentlyContinue
}

if ($exitCode -ne 0) {
    Write-Fail "Benchmark failed (exit $exitCode)."
    if (-not [string]::IsNullOrWhiteSpace($errText)) {
        Write-Host "--- engine/bench error output ---" -ForegroundColor Yellow
        Write-Host $errText
    }
    exit $exitCode
}

if ([string]::IsNullOrWhiteSpace($jsonText) -or $jsonText.Length -lt 50) {
    Write-Fail "Benchmark produced empty or invalid output."
    if (-not [string]::IsNullOrWhiteSpace($errText)) { Write-Host $errText }
    exit 1
}

Write-Utf8NoBom -Path $jsonFile -Text $jsonText

# --- 7. Parse JSON and export reports ---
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
Write-Utf8NoBom -Path $mdFile -Text (($mdLines -join "`r`n") + "`r`n")

$getMean = {
    param([string]$Name)
    if ($stats.ContainsKey($Name)) { return "$($stats[$Name].Mean) tok/s" }
    return "N/A"
}
$pp8  = & $getMean "pp8192"
$pp16 = & $getMean "pp16384"
$pp32 = & $getMean "pp32768"
$tgc  = & $getMean "tg conv"
$tgs  = & $getMean "tg struct"
$tgp  = & $getMean "tg prose"

$xPostLines = @(
    "Local benchmark on $gpuName ($pwrLimit): $modelName ($Kv KV, $MaxContext ctx)",
    "Engine: $engineVer ($commit) | CUDA $cudaVer",
    "",
    "Reading speed (warm):",
    "- 8K prompt: $pp8",
    "- 16K prompt: $pp16",
    "- 32K prompt: $pp32",
    "",
    "Writing speed:",
    "- Chat: $tgc",
    "- Structured/JSON: $tgs",
    "- Long-form prose: $tgp",
    ""
)
Write-Utf8NoBom -Path $xFile -Text (($xPostLines -join "`r`n") + "`r`n")

Write-Host "=========================================================" -ForegroundColor Green
Write-Host " Benchmark complete! Files saved in ${OutDirPath}:" -ForegroundColor Green
Write-Host "  - Raw JSON      : $jsonFile"
Write-Host "  - GitHub Table  : $mdFile"
Write-Host "  - X Post Draft  : $xFile"
Write-Host "=========================================================" -ForegroundColor Green
Write-Host ""
Write-Host "--- GitHub Markdown Preview ---" -ForegroundColor Cyan
Get-Content -LiteralPath $mdFile -Raw | Write-Host
Write-Host "--- X Post Preview ---" -ForegroundColor Cyan
Get-Content -LiteralPath $xFile -Raw | Write-Host
exit 0
