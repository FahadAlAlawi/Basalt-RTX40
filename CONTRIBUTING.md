# Contributing to Basalt-RTX40

Thank you for your interest in contributing to Basalt-RTX40!

Basalt-RTX40 is an independent adaptation of [Basalt](https://github.com/jesdga95/basalt), dedicated to NVIDIA Ada Lovelace architecture (`sm_89`) on the NVIDIA RTX 40-Series GPU lineup.

The goal is to make high-performance local LLM inference accessible to RTX 40-Series users through continued development, testing, optimization, and community collaboration.

Contributions of all kinds are welcome, whether you are a developer, hardware enthusiast, or local AI user.

## Ways to Contribute

There are several ways to help improve Basalt-RTX40:

### 1. Bug Reports

Found a problem? Please report it through [GitHub Issues](../../issues).

Include the following information whenever possible:

- Basalt-RTX40 version.
- GPU model and VRAM capacity.
- Operating system.
- NVIDIA driver and CUDA version.
- Model name and quantization.
- Relevant error messages or logs.
- Steps to reproduce the issue.

### 2. Hardware Testing

Testing on different RTX 40-Series GPUs is extremely valuable.

If you own an RTX 4090, 4080, 4070, or 4060, your feedback can help verify compatibility, identify hardware-specific issues, and improve performance across the entire lineup.

The fastest contribution that needs no code: a benchmark row from your card.

1. Run `basalt-bench --community --model PACK --submitter YourName`. It writes the row to its own file under `docs/community/runs/`.
2. Review the file. After a hand edit, format and check it with `python3 tools/check_benchmarks.py --fix docs/community`.
3. Commit the new or changed file and open a pull request; the `community` workflow runs the same check.

Useful contributions include:

- GPU compatibility testing.
- Model loading and inference testing.
- Performance benchmarks.
- VRAM and memory utilization measurements.
- Stability and long-context testing.

### 3. Performance Improvements

Contributions that improve inference speed, GPU utilization, memory efficiency, and overall reliability are welcome.

Performance-related contributions should include reproducible benchmarks and hardware details to support the proposed changes.

A PR making a performance claim includes verifiable ABBA evidence: the exact candidate and baseline revisions, command and configuration, the four measurements in run order, and the GPU power limit and expert placement. Include the raw output or a durable artifact link so reviewers can check the comparison without requesting it later.

### 4. Model Compatibility

Testing additional LLM architectures and model variants is encouraged.

Please provide the model name, architecture, quantization, configuration, and testing results when reporting compatibility findings.

### 5. Documentation

Improvements to documentation, installation instructions, configuration examples, and troubleshooting guides are always appreciated.

Clear documentation helps more users get started with local AI.

## Development Guidelines

To maintain the project's direction and compatibility:

- All GPU-specific implementations must target NVIDIA Ada architecture (`sm_89`).
- NVIDIA RTX 40-Series GPUs are the exclusive hardware target.
- Keep changes focused, clean, and consistent with the existing codebase.
- Avoid unnecessary dependencies and unrelated modifications.
- Preserve existing functionality unless a change is intentional and justified.
- Include appropriate testing for new features and fixes.
- Provide benchmark results when proposing performance improvements.
- Respect existing third-party licenses and attribution requirements.

## Pull Requests

Before submitting a pull request:

1. Check existing issues and pull requests to avoid duplication.
2. Keep each contribution focused on a specific improvement or fix.
3. Test your changes before submitting.
4. Clearly describe what was changed and why.
5. Include relevant test results and benchmarks where applicable.

Submit your contribution through [GitHub Pull Requests](../../pulls).

All contributions are subject to review before merging.

## Important Scope

Basalt-RTX40 is specifically maintained for NVIDIA Ada Lovelace architecture (`sm_89`).

- Supported target: NVIDIA Ada Lovelace (`sm_89`), NVIDIA RTX 40-Series.
- Architecture scope: `sm_89` only.
- Upstream reference: [jesdga95/basalt](https://github.com/jesdga95/basalt).

Please keep proposed changes aligned with the project's Ada-only direction.

## Community Support

You do not need to be a developer to contribute.

Testing models, sharing benchmark results, reporting issues, and providing feedback from real-world usage all help make Basalt-RTX40 better.

Every contribution is appreciated.

---

**Thank you for helping bring high-performance local AI inference to NVIDIA RTX 40-Series GPUs!**
