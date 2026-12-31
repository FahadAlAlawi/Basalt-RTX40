# Basalt-RTX40-offline-bench-v1-lib.ps1 - helper functions for Basalt-RTX40-offline-bench-v1.ps1.
#
# Dot-sourced by the runner (it has no entry point of its own): the live status line, the
# bench log line parser, the KV format probe, argument and list parsing, and the menu prompts.
# Kept as a second file so each file stays under the repository's 1000-line limit.

function Get-ConsoleColumns {
    if ($script:TtyOut -and -not $script:TtyForced) {
        try {
            $w = [Console]::WindowWidth
            if ($w -gt 20) { return ($w - 1) }
        } catch { }
    }
    return 100
}

function Clear-StatusLine {
    if (-not $script:StatusActive) { return }
    if ($script:TtyOut) {
        $n = [Math]::Min([Math]::Max($script:StatusCols, 20), 300)
        [Console]::Write("`r" + (' ' * $n) + "`r")
    }
    $script:StatusActive = $false
}

function Show-StatusLine {
    param([string]$Text)
    if (-not $script:TtyOut -or [string]::IsNullOrEmpty($Text)) { return }
    $cols = Get-ConsoleColumns
    $script:StatusCols = $cols
    if ($Text.Length -ge $cols) { $Text = $Text.Substring(0, $cols - 1) }
    [Console]::Write("`r" + $Text + (' ' * ($cols - $Text.Length)))
    $script:StatusActive = $true
}

function Write-EventLine {
    param([string]$Text, [string]$Color = "")
    Clear-StatusLine
    if ([string]::IsNullOrEmpty($Color)) { Write-Host $Text }
    else { Write-Host $Text -ForegroundColor $Color }
}

function Write-Fail {
    param([string]$Message)
    Clear-StatusLine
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

function Read-Answer {
    param([string]$Question, [string]$Default = "")
    $q = $Question
    if (-not [string]::IsNullOrEmpty($Default)) { $q = "$Question [$Default]" }
    $v = Read-Host $q
    if ([string]::IsNullOrWhiteSpace($v)) { return $Default }
    return $v.Trim()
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

function ConvertTo-ArgString {
    param([string[]]$ArgList)
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($a in $ArgList) {
        if ($null -eq $a) { continue }
        $s = [string]$a
        if ($s.Length -eq 0) { $parts.Add('""'); continue }
        if ($s -notmatch '[\s"]') { $parts.Add($s); continue }
        $q = [regex]::Replace($s, '(\\*)"', '$1$1\"')
        $q = [regex]::Replace($q, '(\\+)$', '$1$1')
        $parts.Add('"' + $q + '"')
    }
    return ($parts -join " ")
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

function Get-ListFromText {
    param([string]$Text)
    $out = New-Object System.Collections.Generic.List[string]
    if ($null -eq $Text) { return @() }
    $t = $Text.Trim()
    if ($t -eq "" -or $t -match '^(none|-)$') { return @() }
    foreach ($p in ($t -split '[,;]+')) {
        $x = $p.Trim()
        if ($x -and $x -notmatch '^(none|-)$') { $out.Add($x.ToLowerInvariant()) }
    }
    return @($out)
}

function Resolve-PromptList {
    param([string]$Text)
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($v in (Get-ListFromText -Text $Text)) {
        $n = $v
        if ($v -match '^(\d+)k$') { $n = [string]([int]$Matches[1] * 1024) }
        if ($n -notmatch '^\d+$' -or [long]$n -lt 1) {
            Write-Fail "Prompt depth '$v' is not a token count (examples: 8192, 16384, 32k)."
            exit 2
        }
        if (-not $out.Contains($n)) { $out.Add($n) }
    }
    return @($out)
}

function Resolve-TaskList {
    param([string]$Text)
    $order = @("conv", "struct", "prose", "grammar")
    $wanted = @(Get-ListFromText -Text $Text)
    foreach ($w in $wanted) {
        if ($order -notcontains $w) {
            Write-Fail ("Unknown task '{0}'. Use conv, struct, prose, grammar (or none)." -f $w)
            exit 2
        }
    }
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($t in $order) { if ($wanted -contains $t) { $out.Add($t) } }
    return @($out)
}

function Resolve-PresetName {
    param([string]$Name)
    $key = $Name.Trim().ToLowerInvariant() -replace '[-_\s]', ''
    switch ($key) {
        "standard"    { return "Standard" }
        "quick"       { return "Quick" }
        "quickcheck"  { return "Quick" }
        "decodeonly"  { return "DecodeOnly" }
        "decode"      { return "DecodeOnly" }
        "prefillonly" { return "PrefillOnly" }
        "prefill"     { return "PrefillOnly" }
        "custom"      { return "Custom" }
        default {
            Write-Fail ("Unknown preset '{0}'. Use Standard, Quick, DecodeOnly, PrefillOnly or Custom." -f $Name)
            exit 2
        }
    }
}

function Select-ModeInteractive {
    Write-Host ""
    Write-Host "Choose the benchmark mode:" -ForegroundColor Yellow
    Write-Host "  [1] Standard     - 8K/16K/32K prompts + chat, JSON and prose replies, 3 passes"
    Write-Host "  [2] Quick check  - 8K prompt + chat reply, 1 pass (a short smoke test)"
    Write-Host "  [3] Decode only  - chat, JSON and prose replies, 1 pass (no prompt reading)"
    Write-Host "  [4] Prefill only - 8K/16K/32K prompts, 1 pass (no reply test)"
    Write-Host "  [5] Custom       - choose prompts, tasks, passes, concurrency and more"
    Write-Host "  [6] Hardware     - CPU / RAM / PCIe report of this machine (no model needed)"
    Write-Host "  [7] Exit"
    while ($true) {
        $c = Read-Host "Select [1-7] (default 1)"
        if ($null -eq $c) { $c = "" }
        switch ($c.Trim().ToLowerInvariant()) {
            ""  { return "Standard" }
            "1" { return "Standard" }
            "2" { return "Quick" }
            "3" { return "DecodeOnly" }
            "4" { return "PrefillOnly" }
            "5" { return "Custom" }
            "6" { return "Hardware" }
            "7" { return "Exit" }
            default { Write-Host "Please enter a number from 1 to 7." -ForegroundColor Yellow }
        }
    }
}

function Read-WhatNext {
    # After a finished action: True = go back to the menu for another test, False = exit.
    # -NonInteractive always exits (one action per call).
    if ($NonInteractive) { return $false }
    Write-Host ""
    Write-Host "What next?" -ForegroundColor Yellow
    Write-Host "  [1] Run another test (back to the menu)"
    Write-Host "  [2] Exit"
    while ($true) {
        $c = Read-Host "Select [1-2] (default 2)"
        if ($null -eq $c) { $c = "" }
        switch ($c.Trim()) {
            "1" { return $true }
            ""  { return $false }
            "2" { return $false }
            default { Write-Host "Please enter 1 or 2." -ForegroundColor Yellow }
        }
    }
}

# --- model folders ------------------------------------------------------------
$script:ModelFolders = New-Object System.Collections.Generic.List[string]

function Add-ModelFolder {
    param([string]$Folder)
    $t = $Folder.Trim().Trim('"').Trim("'")
    if (-not $t) { return $false }
    if (-not (Test-Path -LiteralPath $t -PathType Container)) {
        Write-Host "Folder not found: $t" -ForegroundColor Yellow
        return $false
    }
    $full = (Resolve-Path -LiteralPath $t).Path
    if (-not $script:ModelFolders.Contains($full)) { $script:ModelFolders.Add($full) }
    return $true
}

function Get-ModelFiles {
    $seen = @{}
    $all = New-Object System.Collections.Generic.List[object]
    foreach ($dir in $script:ModelFolders) {
        if (-not (Test-Path -LiteralPath $dir)) { continue }
        foreach ($f in (Get-ChildItem -LiteralPath $dir -Filter "*.basalt" -File -ErrorAction SilentlyContinue)) {
            if ($seen.ContainsKey($f.FullName)) { continue }
            $seen[$f.FullName] = $true
            $all.Add($f)
        }
    }
    if ($all.Count -eq 0) { return @() }
    return @($all | Sort-Object Name)
}

# --- live run state (fed by Update-BenchState) ---------------------------------
$script:BenchTotal = 0
$script:BenchStep = 0
$script:BenchReady = $false
$script:BenchLoad = ""
$script:BenchRaw = $false
$script:BenchReps = 1
function Update-BenchState {
    param([string]$Line)
    if ([string]::IsNullOrEmpty($Line)) { return }

    if ($script:BenchRaw) { Write-EventLine $Line }

    if ($Line -match '^basalt-bench: starting ') { return }

    if ($Line -match '^basalt-bench: loading ([\d.]+) GiB\s*$') {
        $script:BenchLoad = "of $($Matches[1]) GiB"
        if (-not $script:BenchRaw) { Write-EventLine ("  loading $($Matches[1]) GiB of model weights") -Color DarkGray }
        return
    }
    if ($Line -match '^basalt-bench: loading weights ([\d.]+) / ([\d.]+) GiB \(([\d.]+)%\)') {
        $script:BenchLoad = "$($Matches[1]) / $($Matches[2]) GiB ($($Matches[3])%)"
        if (-not $script:BenchRaw) { Write-EventLine ("  loading weights $($script:BenchLoad)") -Color DarkGray }
        return
    }
    if ($Line -match '^basalt-bench: loading weights [\d.]+ / [\d.]+ GiB done') { return }
    if ($Line -match '^basalt-bench: engine ready in (.+)$') {
        $script:BenchReady = $true
        if (-not $script:BenchRaw) { Write-EventLine ("  engine ready in " + $Matches[1]) -Color DarkGray }
        return
    }
    if ($Line -match '^\s+run (\d+) (conv|struct|prose|grammar)\s+([\d.]+) tok/s, (\d+) tokens') {
        $script:BenchStep++
        $pass = ""
        if ($script:BenchReps -gt 1) { $pass = "  (pass $($Matches[1]))" }
        if (-not $script:BenchRaw) {
            Write-EventLine ("  [{0}/{1}] {2}: {3} tok/s, {4} tokens{5}" -f $script:BenchStep, $script:BenchTotal, $Matches[2], $Matches[3], $Matches[4], $pass)
        }
        return
    }
    if ($Line -match '^\s+run (\d+) pp(\d+) (\d+) tokens, ([\d.]+) t/s engine, ([\d.]+) t/s wall') {
        $script:BenchStep++
        $pass = ""
        if ($script:BenchReps -gt 1) { $pass = "  (pass $($Matches[1]))" }
        if (-not $script:BenchRaw) {
            Write-EventLine ("  [{0}/{1}] prefill {2}: {3} t/s engine, {4} t/s wall{5}" -f $script:BenchStep, $script:BenchTotal, $Matches[2], $Matches[4], $Matches[5], $pass)
        }
        return
    }
    if ($Line -match '^\s+run (\d+) (conv|struct|prose|grammar)\s+(\d+) concurrent requests') {
        $script:BenchStep++
        $pass = ""
        if ($script:BenchReps -gt 1) { $pass = "  (pass $($Matches[1]))" }
        if (-not $script:BenchRaw) {
            Write-EventLine ("  [{0}/{1}] {2}: {3} concurrent requests{4}" -f $script:BenchStep, $script:BenchTotal, $Matches[2], $Matches[3], $pass)
        }
        return
    }
    if ($Line -match '^\s+run (\d+) pp(\d+) (\d+) concurrent requests') {
        $script:BenchStep++
        $pass = ""
        if ($script:BenchReps -gt 1) { $pass = "  (pass $($Matches[1]))" }
        if (-not $script:BenchRaw) {
            Write-EventLine ("  [{0}/{1}] prefill {2}: {3} concurrent requests{4}" -f $script:BenchStep, $script:BenchTotal, $Matches[2], $Matches[3], $pass)
        }
        return
    }
    if ($Line -match ': error:' -or $Line -match '^error:' -or $Line -match '^basalt-bench: error: ') {
        Write-EventLine $Line -Color Red
        return
    }
    if ($Line -match ': warning:' -or $Line -match '^warning:' -or $Line -match '^basalt-bench: warning: ') {
        Write-EventLine $Line -Color Yellow
        return
    }
    if ($Line -match '^basalt-bench: note: ') {
        if (-not $script:BenchRaw) { Write-EventLine $Line -Color DarkGray }
        return
    }
    # any other line stays in the log file only
}
