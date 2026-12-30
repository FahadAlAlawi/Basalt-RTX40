@echo off
rem Builds the v0.12.0 merged Ada tree WITH tests (-DBUILD_TESTING=ON) for sm_89, in this worktree.
setlocal
cd /d "%~dp0"
set "LOG=%~dp0\build_sync.log"
echo ==== sync build %date% %time% ==== > "%LOG%"
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >> "%LOG%" 2>&1
set "CUDA_VISIBLE_DEVICES=0"
set "CCACHE_DIR=%LOCALAPPDATA%\ccache"
set "CCACHE_BASEDIR=%~dp0"
set "CCACHE_NOHASHDIR=1"
set "CCACHE_MAXSIZE=30G"
set "CCACHE_COMPILERCHECK=content"
cmake -S . -B build-sync -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 "-DBASALT_MODELS=all" -DBUILD_TESTING=ON -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_CXX_COMPILER_LAUNCHER=C:/ProgramData/ccache/ccache.exe -DCMAKE_CUDA_COMPILER_LAUNCHER=C:/ProgramData/ccache/ccache.exe >> "%LOG%" 2>&1
if errorlevel 1 goto cfgfail
cmake --build build-sync -j 16 -- -k 0 >> "%LOG%" 2>&1
if errorlevel 1 goto bldfail
findstr /C:"FAILED:" "%LOG%" >nul && goto bldfail
echo BUILD OK >> "%LOG%"
goto done
:cfgfail
echo CONFIGURE FAILED >> "%LOG%"
goto done
:bldfail
echo BUILD FAILED >> "%LOG%"
:done
echo ==== finished %date% %time% ==== >> "%LOG%"
findstr /C:"BUILD OK" /C:"BUILD FAILED" /C:"CONFIGURE FAILED" "%LOG%"
