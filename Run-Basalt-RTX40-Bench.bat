@echo off
setlocal
title Basalt-RTX40 Offline Benchmark
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Basalt-RTX40-offline-bench-v1.ps1" %*
set "RC=%errorlevel%"
echo.
if not defined BASALT_BENCH_NO_PAUSE pause
exit /b %RC%
