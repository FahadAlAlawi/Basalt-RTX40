@echo off
setlocal
title Basalt-RTX40 Offline Benchmark
if not exist "%~dp0Basalt-RTX40-offline-bench-v1.ps1" (
  echo [ERROR] Basalt-RTX40-offline-bench-v1.ps1 is missing next to this file.
  if not defined BASALT_BENCH_NO_PAUSE pause
  exit /b 1
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0Basalt-RTX40-offline-bench-v1.ps1" %*
set "RC=%errorlevel%"
echo.
if not "%RC%"=="0" if not defined BASALT_BENCH_NO_PAUSE pause
exit /b %RC%
