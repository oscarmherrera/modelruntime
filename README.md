# modelruntime

A unified Go library for managing local LLM runtimes (vLLM/llama.cpp) with an OpenAI-compatible interface.

## Overview

`modelruntime` provides:

- **Automatic backend selection** - GPU-first (vLLM) with CPU fallback (llama.cpp)
- **Process supervision** - Lifecycle management, health monitoring, idle shutdown
- **OpenAI-compatible client** - Standard `/v1/chat/completions` interface
- **Tool calling support** - Full function calling for agent workflows
- **Project adapters** - Ready-to-use adapters for merlin and excalibur

## Architecture

```
modelruntime/
├── runtime/          # Supervisor, detector, config
│   ├── types.go      # Config, Endpoint, RunnerState
│   ├── detector.go   # CUDA/ROCm/Metal detection
│   └── supervisor.go # Process lifecycle management
├── openai/           # OpenAI-compatible HTTP layer
│   ├── types.go      # Request/response structs
│   └── client.go     # HTTP client
├── provider/         # High-level provider interface
│   ├── types.go      # Provider interface, ChatRequest/Response
│   └── embedded.go   # EmbeddedProvider implementation
└── adapters/         # Project-specific adapters
    ├── merlin/       # merlin/internal/llm.Provider adapter
    └── excalibur/    # excalibur/internal/model.Provider adapter
```

## Usage

### Direct Usage

```go
import (
    "github.com/oscarmherrera/modelruntime/provider"
    "github.com/oscarmherrera/modelruntime/runtime"
)

cfg := runtime.DefaultConfig()
cfg.LlamaCpp.GGUFPath = "/path/to/model.gguf"

p, err := provider.NewEmbeddedProvider(cfg)
if err != nil {
    log.Fatal(err)
}
defer p.Close()

resp, err := p.Chat(ctx, provider.ChatRequest{
    Messages: []provider.Message{
        {Role: "user", Content: "Hello!"},
    },
})
```

### With Tool Calling

```go
resp, err := p.ChatWithTools(ctx, provider.ChatRequest{
    Messages: []provider.Message{
        {Role: "user", Content: "What's the weather?"},
    },
}, []provider.ToolDef{
    {
        Name:        "get_weather",
        Description: "Get current weather",
        Parameters:  json.RawMessage(`{"type":"object","properties":{"location":{"type":"string"}}}`),
    },
})
```

### Merlin Adapter

```go
import "github.com/oscarmherrera/modelruntime/adapters/merlin"

adapter, _ := merlin.NewAdapter(runtime.DefaultConfig())
resp, _ := adapter.Complete(ctx, merlin.CompletionRequest{
    SystemPrompt: "You are helpful",
    UserPrompt:   "Explain Go interfaces",
})
fmt.Println(resp.Text)
```

### Excalibur Adapter

```go
import "github.com/oscarmherrera/modelruntime/adapters/excalibur"

adapter, _ := excalibur.NewAdapter(runtime.DefaultConfig())
resp, _ := adapter.CompleteWithTools(ctx, &excalibur.Request{
    System:   "You are helpful",
    Messages: []excalibur.Message{{Role: "user", Content: "Hello"}},
}, []excalibur.ToolDef{...})
```

## Configuration

```go
cfg := runtime.Config{
    Prefer:       runtime.BackendAuto,  // auto|vllm|llamacpp
    BindHost:     "127.0.0.1",
    BindPort:     0,                    // 0 = auto-select free port
    IdleShutdown: 30 * time.Minute,
    
    VLLM: runtime.VLLMConfig{
        Enabled: true,
        ModelID: "deepseek-ai/deepseek-coder-6.7b-instruct",
        RunMode: "auto",  // auto|native|container
    },
    
    LlamaCpp: runtime.LlamaCppConfig{
        Enabled:     true,
        GGUFPath:    "/path/to/model.gguf",
        ContextSize: 4096,
        GPULayers:   -1,  // -1 = auto
    },
}
```

## Platform Detection

```go
platform := runtime.DetectPlatform()
for _, line := range platform.Diagnose() {
    fmt.Println(line)
}
// Output:
// Platform: darwin/arm64
// GPU: Apple Silicon Metal available
// vLLM: Not found
// llama.cpp: Available
// Preferred backend: llamacpp
```

## Backend Selection

| Platform | GPU | Backend |
|----------|-----|---------|
| Linux    | CUDA | vLLM |
| Linux    | ROCm | vLLM |
| Linux    | None | llama.cpp |
| macOS    | Metal | llama.cpp |
| Windows  | CUDA | vLLM (container) |

## License

MIT
