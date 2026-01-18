# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2026-01-18

### Added
- Initial release of unified model runtime library
- `runtime` package: Supervisor, Detector, Config for vLLM/llama.cpp management
- `openai` package: OpenAI-compatible HTTP client layer
- `provider` package: EmbeddedProvider with tool calling support
- `adapters/merlin` package: Adapter for merlin's llm.Provider pattern
- `adapters/excalibur` package: Adapter for excalibur's model.Provider pattern
- Automatic backend selection (GPU-first vLLM, CPU fallback llama.cpp)
- Platform detection for CUDA, ROCm, and Apple Silicon Metal
- Process lifecycle management with health monitoring
- Idle shutdown support
- Container support for vLLM (Docker/Podman)
- Diagnostic output for troubleshooting

### Notes
- Consolidated implementations from merlin and excalibur projects
- Process supervision based on excalibur's complete implementation
- Tool calling support from excalibur
- Diagnostic helpers from merlin
