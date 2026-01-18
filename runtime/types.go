package runtime

import (
	"context"
	"time"
)

type Backend string

const (
	BackendAuto     Backend = "auto"
	BackendVLLM     Backend = "vllm"
	BackendLlamaCpp Backend = "llamacpp"
)

type RunnerState string

const (
	StateStopped   RunnerState = "STOPPED"
	StateStarting  RunnerState = "STARTING"
	StateHealthy   RunnerState = "HEALTHY"
	StateUnhealthy RunnerState = "UNHEALTHY"
	StateStopping  RunnerState = "STOPPING"
)

type Endpoint struct {
	BaseURL string
	APIKey  string
	Model   string
}

type Config struct {
	Prefer           Backend
	APIKey           string
	BindHost         string
	BindPort         int
	IdleShutdown     time.Duration
	Model            string
	LogDir           string
	ModelDir         string

	VLLM     VLLMConfig
	LlamaCpp LlamaCppConfig
}

type VLLMConfig struct {
	Enabled            bool
	ModelID            string
	DType              string
	RunMode            string
	TensorParallelSize int
	GPUMemoryFraction  float64
	MaxModelLen        int
	Quantization       string
	Container          ContainerConfig
}

type ContainerConfig struct {
	Image      string
	Runtime    string
	GPUDevices string
	ExtraArgs  []string
}

type LlamaCppConfig struct {
	Enabled     bool
	GGUFPath    string
	ContextSize int
	GPULayers   int
	Threads     int
	ExtraArgs   []string
}

func DefaultConfig() Config {
	return Config{
		Prefer:       BackendAuto,
		BindHost:     "127.0.0.1",
		BindPort:     0,
		IdleShutdown: 30 * time.Minute,
		VLLM: VLLMConfig{
			Enabled: true,
			ModelID: "deepseek-ai/deepseek-coder-6.7b-instruct",
			DType:   "auto",
			RunMode: "auto",
			Container: ContainerConfig{
				Image:      "vllm/vllm-openai:latest",
				GPUDevices: "all",
			},
		},
		LlamaCpp: LlamaCppConfig{
			Enabled:     true,
			ContextSize: 4096,
			GPULayers:   -1,
		},
	}
}

type SupervisorInterface interface {
	EnsureRunning(ctx context.Context) (*Endpoint, error)
	Health(ctx context.Context) error
	Stop(ctx context.Context) error
	State() RunnerState
	Backend() Backend
	RecordUsage()
}
