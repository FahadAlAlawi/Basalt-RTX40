#!/usr/bin/env bash
# tools/ci_linux_docker.sh - run the CI's Linux build-test job locally, in the same image and with the same steps.
#
#   tools/ci_linux_docker.sh [lint|build|tests|all]      (default: all)
#
# The hosted CI builds on ubuntu-24.04 with GCC, CUDA 13.0.2 and -DWERROR=ON; this box builds with MSVC and CUDA
# 13.4 at WERROR=OFF. Diagnostics that only that pair emits (an uninitialised local, a dead static function, a
# platform macro in a header, a test pinning an old output) have cost four CI cycles, so this runs the identical
# job before a push. Docker Desktop must be running; the first run pulls a ~7 GB image.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${CI_IMAGE:-nvidia/cuda:13.0.2-devel-ubuntu24.04}"
STEPS="${1:-all}"
JOBS="${CI_JOBS:-8}"

command -v docker >/dev/null || { echo "docker not found" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker Desktop is not running" >&2; exit 1; }

echo "== image $IMAGE, steps=$STEPS, jobs=$JOBS"
# The tree goes in over stdin as a tar (tracked files plus the workflows), not as a bind mount: an NTFS mount makes a
# 1,200-target CUDA build several times slower, and build-* / models / .venv must not travel anyway.
tar --exclude='./build*' --exclude='./.git' --exclude='./.venv' --exclude='./models' --exclude='./bin' \
    --exclude='./gate' --exclude='./local_bench' -cf - . \
| docker run --rm -i -e STEPS="$STEPS" -e JOBS="$JOBS" -w / "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive LC_ALL=C
apt-get update -qq
apt-get install -y -qq --no-install-recommends build-essential cmake ninja-build python3 python3-pip ccache git >/dev/null
mkdir -p /work && tar -xf - -C /work --no-same-owner && cd /work
git config --global --add safe.directory /work
# This tree'"'"'s working copies carry CRLF (core.autocrlf on Windows); a GitHub checkout is LF, so normalise the
# scripts here or every "#!/usr/bin/env bash" line fails with "bash\r: No such file or directory".
find /work -type f \( -name "*.sh" -o -name "*.py" -o -name "*.cjs" -o -name "*.allow" -o -name "*.txt" \) -print0 \
  | xargs -0 -r sed -i "s/\r$//"
# The lint gates are "git grep" based, so the snapshot must be a repository: .git is not shipped in (it is large and
# untracked state would confuse the counts), a single commit of the working tree is what they read.
git init -q && git add -A && git -c user.name=ci -c user.email=ci@localhost commit -qm "ci snapshot"
python3 -m pip install --break-system-packages -q uv==0.12.19
UV_PROJECT_ENVIRONMENT=/work/.venv uv sync --locked --inexact --group test
PY=/work/.venv/bin/python

step_lint() {
  echo "== lint: the gates the CI runs before building"
  tools/check_platform_boundary.sh
  tools/check_stderr_logging.sh
  tools/check_cu_includes.sh
  python3 tools/check_file_lines.py
  python3 tools/flags/gen.py --check
}
step_build() {
  echo "== configure (WERROR=ON, CUDA 89, all models) + build"
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWERROR=ON -DBASALT_MODELS=all -DBUILD_TESTING=ON \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DPython3_EXECUTABLE="$PY"
  cmake --build build -j "$JOBS" -- -k 0
}
step_tests() {
  echo "== cpu tests"
  mkdir -p build/tmp && export TEMP=/work/build/tmp TMP=/work/build/tmp TMPDIR=/work/build/tmp
  ctest --test-dir build -L cpu -LE avx512 -j 4 --output-on-failure --timeout 300
}
case "$STEPS" in
  lint)  step_lint ;;
  build) step_build ;;
  tests) step_tests ;;
  all)   step_lint; step_build; step_tests ;;
  *)     echo "usage: $0 [lint|build|tests|all]" >&2; exit 2 ;;
esac
'
